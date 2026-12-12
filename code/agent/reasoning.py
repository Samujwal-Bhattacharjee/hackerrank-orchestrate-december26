"""LLM provider client, telemetry tracker, and bounded 8-tool retrieval runtime."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

from config import ModelConfig, PROMPTS_DIR, estimate_cost_usd
from data.cutoff_engine import (
    CutoffEngine,
    resolve_ad_limits_at_cutoff,
    resolve_latest_outcome_snapshots,
    resolve_latest_secondary_snapshots,
)
from data.metrics import compute_video_segment_metrics
from data.repository import DatasetRepository, MarketingRequest
from multimodal.media_inspector import MediaInspector

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class ModelCallRecord:
    """Single observed LLM API call with real token counts and cost."""

    case_id: str
    purpose: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    thoughts_tokens: int
    cached_tokens: int
    cost_usd: float
    latency_s: float


@dataclass
class UsageTracker:
    """Thread-safe aggregator for real model calls, token counts, and estimated costs."""

    calls: list[ModelCallRecord] = field(default_factory=list)
    retry_events: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record_retry(
        self,
        *,
        case_id: str,
        model: str,
        error: str,
        is_rate_limit: bool,
        is_quota_exhausted: bool,
    ) -> None:
        with self._lock:
            self.retry_events.append(
                {
                    "case_id": case_id,
                    "model": model,
                    "is_rate_limit": is_rate_limit,
                    "is_quota_exhausted": is_quota_exhausted,
                    "error": error[:200],
                }
            )

    def record(
        self,
        case_id: str,
        purpose: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        latency_s: float = 0.0,
        thoughts_tokens: int = 0,
    ) -> None:
        billed_output = int(output_tokens) + int(thoughts_tokens)
        cost = estimate_cost_usd(model, input_tokens, billed_output)
        with self._lock:
            self.calls.append(
                ModelCallRecord(
                    case_id=case_id,
                    purpose=purpose,
                    provider=provider,
                    model=model,
                    input_tokens=int(input_tokens),
                    output_tokens=billed_output,
                    thoughts_tokens=int(thoughts_tokens),
                    cached_tokens=int(cached_tokens),
                    cost_usd=cost,
                    latency_s=round(latency_s, 3),
                )
            )

    def summarize(self, num_requests: int) -> dict[str, Any]:
        by_model: dict[str, dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_cached = 0
        total_cost = 0.0
        for c in self.calls:
            total_in += c.input_tokens
            total_out += c.output_tokens
            total_cached += c.cached_tokens
            total_cost += c.cost_usd
            entry = by_model.setdefault(
                f"{c.provider}:{c.model}",
                {
                    "provider": c.provider,
                    "model": c.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            entry["calls"] += 1
            entry["input_tokens"] += c.input_tokens
            entry["output_tokens"] += c.output_tokens
            entry["cached_tokens"] += c.cached_tokens
            entry["total_tokens"] += c.input_tokens + c.output_tokens
            entry["estimated_cost_usd"] += c.cost_usd

        total_tokens = total_in + total_out
        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": len(self.calls),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cached_tokens": total_cached,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": round(total_tokens / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "transient_retry_count": len(self.retry_events),
            "rate_limit_error_count": sum(1 for e in self.retry_events if e.get("is_rate_limit")),
            "by_model": list(by_model.values()),
        }

    def to_json(self) -> list[dict[str, Any]]:
        return [asdict(c) for c in self.calls]


def load_system_prompt() -> str:
    path = PROMPTS_DIR / "system_prompt.md"
    return path.read_text(encoding="utf-8")


class _SlidingWindowRateLimiter:
    """Thread-safe per-model sliding-window RPM limiter to avoid free-tier 429 bursts."""

    def __init__(self, max_rpm: int, window_s: float = 62.0) -> None:
        self.max_rpm = max_rpm
        self.window_s = window_s
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def acquire(self, model: str) -> None:
        if self.max_rpm <= 0:
            return
        while True:
            wait_s = 0.0
            with self._lock:
                now = time.monotonic()
                q = self._buckets.setdefault(model, deque())
                while q and (now - q[0]) >= self.window_s:
                    q.popleft()
                if len(q) < self.max_rpm:
                    q.append(now)
                    return
                wait_s = max(0.2, self.window_s - (now - q[0]) + 0.1)
            time.sleep(wait_s)


class LLMClient:
    """Configurable multi-provider LLM client with structured outputs, vision, and tool calling."""

    def __init__(self, config: ModelConfig, tracker: UsageTracker | None = None) -> None:
        self.config = config
        self.tracker = tracker or UsageTracker()
        self._rate_limiter = _SlidingWindowRateLimiter(config.rpm_limit_per_model)
        self._exhausted_models: set[str] = set()
        self._exhausted_lock = threading.Lock()
        self.api_key = os.environ.get(config.api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(
                f"API credentials missing: environment variable '{config.api_key_env}' is not set."
            )

    def _select_model(self, tier: str) -> str:
        if tier == "strong":
            return self.config.strong_model
        if tier == "vision":
            return self.config.vision_model
        return self.config.fast_model

    def generate_structured(
        self,
        *,
        case_id: str,
        purpose: str,
        system_prompt: str,
        user_prompt: str,
        schema: Type[TModel],
        tier: str = "fast",
    ) -> TModel:
        """Invoke the configured LLM and parse a strict Pydantic structured output."""
        model = self._select_model(tier)
        last_err: Exception | None = None
        for attempt in range(2):
            cur_model = model if attempt == 0 else self.config.fast_model
            t0 = time.perf_counter()
            if self.config.provider == "gemini":
                raw_text, in_tok, out_tok, thoughts_tok, cached_tok, actual_model = self._call_gemini_structured(
                    model=cur_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema=schema,
                    case_id=case_id,
                )
            elif self.config.provider in ("openai", "openrouter"):
                raw_text, in_tok, out_tok, cached_tok = self._call_openai_structured(
                    model=cur_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema=schema,
                )
                thoughts_tok = 0
                actual_model = cur_model
            elif self.config.provider == "anthropic":
                raw_text, in_tok, out_tok, cached_tok = self._call_anthropic_structured(
                    model=cur_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema=schema,
                )
                thoughts_tok = 0
                actual_model = cur_model
            else:
                raise ValueError(f"Unsupported LLM provider: {self.config.provider}")

            self.tracker.record(
                case_id=case_id,
                purpose=purpose if attempt == 0 else f"{purpose}_json_retry",
                provider=self.config.provider,
                model=actual_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
                latency_s=time.perf_counter() - t0,
                thoughts_tokens=thoughts_tok,
            )
            try:
                data = json.loads(_extract_json_object(raw_text), strict=False)
                return schema.model_validate(data)
            except Exception as exc:
                last_err = exc
                continue
        assert last_err is not None
        raise last_err

    def run_tool_loop(
        self,
        *,
        case_id: str,
        purpose: str,
        system_prompt: str,
        user_prompt: str,
        tool_schemas: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], Any],
        final_schema: Type[TModel],
        tier: str = "fast",
        max_steps: int | None = None,
    ) -> tuple[TModel, list[dict[str, Any]]]:
        """
        Execute a bounded agent tool-use loop where the LLM calls retrieval tools
        to gather evidence before producing a validated final_schema response.
        """
        steps_limit = max_steps or self.config.max_agent_steps
        model = self._select_model(tier)
        trace: list[dict[str, Any]] = []

        if self.config.provider == "gemini":
            return self._gemini_tool_loop(
                case_id=case_id,
                purpose=purpose,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tool_schemas=tool_schemas,
                tool_executor=tool_executor,
                final_schema=final_schema,
                steps_limit=steps_limit,
                trace=trace,
            )
        if self.config.provider in ("openai", "openrouter"):
            return self._openai_tool_loop(
                case_id=case_id,
                purpose=purpose,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tool_schemas=tool_schemas,
                tool_executor=tool_executor,
                final_schema=final_schema,
                steps_limit=steps_limit,
                trace=trace,
            )
        if self.config.provider == "anthropic":
            return self._anthropic_tool_loop(
                case_id=case_id,
                purpose=purpose,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tool_schemas=tool_schemas,
                tool_executor=tool_executor,
                final_schema=final_schema,
                steps_limit=steps_limit,
                trace=trace,
            )
        raise ValueError(f"Unsupported provider: {self.config.provider}")

    def inspect_visual_media(
        self,
        *,
        ad_copy: str,
        cta: str,
        media_type: str,
        technical_metadata: list[dict[str, Any]],
        attachments: list[dict[str, Any]],
        crop_top_pct: Optional[float],
        video_segments: list[dict[str, Any]],
        case_id: str = "media_cache",
    ) -> dict[str, Any]:
        """Inspect actual image bytes / video keyframes using multimodal vision model."""
        model = self._select_model("vision")
        prompt_parts = [
            f"Inspect this {media_type} creative objectively from the visual frames/images provided.",
            f"Ad copy: {ad_copy!r}",
            f"CTA: {cta!r}",
            f"Technical metadata: {json.dumps(technical_metadata)}",
        ]
        if crop_top_pct is not None:
            prompt_parts.append(
                f"IMPORTANT: These images have been cropped to the top {crop_top_pct:.1f}% of height per placement rules. Describe ONLY what is visible in the cropped render and explain what was cropped out in crop_impact_notes."
            )
        else:
            prompt_parts.append(
                "No crop was applied (full image/video): set crop_impact_notes to null (do NOT mention cropping of external CTA buttons)."
            )
        if video_segments:
            prompt_parts.append(
                f"Video segment metrics available: {json.dumps(video_segments)}"
            )
        prompt_parts.append(
            "Return JSON with keys: visual_summary (str), on_screen_text (list[str]), "
            "timestamp_scenes (list[{timestamp_range, scene_summary, cta_visible}]), "
            "detected_language (str|null), detected_market_signals (list[str]), "
            "detected_incentives_or_offers (list[str]), crop_impact_notes (str|null)."
        )
        prompt_text = "\n".join(prompt_parts)
        t0 = time.perf_counter()

        if self.config.provider == "gemini":
            from google import genai
            from google.genai import types

            client = self._new_gemini_client()
            contents: list[Any] = [prompt_text]
            for att in attachments:
                contents.append(att["label"])
                contents.append(
                    types.Part.from_bytes(
                        data=__import__("base64").b64decode(att["base64_data"]),
                        mime_type=att["mime_type"],
                    )
                )
            resp = self._gemini_generate_with_fallback(
                client=client,
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
                case_id=case_id,
            )
            usage = resp.usage_metadata
            actual_model = getattr(resp, "model_version", None) or model
            self.tracker.record(
                case_id=case_id,
                purpose="inspect_creative",
                provider="gemini",
                model=actual_model,
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                cached_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
                latency_s=time.perf_counter() - t0,
                thoughts_tokens=getattr(usage, "thoughts_token_count", 0) or 0,
            )
            return json.loads(_extract_json_object(resp.text))

        if self.config.provider in ("openai", "openrouter"):
            content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            for att in attachments:
                content_blocks.append({"type": "text", "text": att["label"]})
                content_blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{att['mime_type']};base64,{att['base64_data']}"
                        },
                    }
                )
            payload = {
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": content_blocks}],
            }
            data = self._http_post(
                f"{self.config.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                payload=payload,
            )
            usage = data.get("usage", {})
            self.tracker.record(
                case_id=case_id,
                purpose="inspect_creative",
                provider=self.config.provider,
                model=model,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                latency_s=time.perf_counter() - t0,
            )
            return json.loads(data["choices"][0]["message"]["content"])

        if self.config.provider == "anthropic":
            content_blocks = [{"type": "text", "text": prompt_text}]
            for att in attachments:
                content_blocks.append({"type": "text", "text": att["label"]})
                content_blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": att["mime_type"],
                            "data": att["base64_data"],
                        },
                    }
                )
            payload = {
                "model": model,
                "max_tokens": 1500,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": content_blocks}],
            }
            data = self._http_post(
                f"{self.config.base_url}/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                payload=payload,
            )
            usage = data.get("usage", {})
            self.tracker.record(
                case_id=case_id,
                purpose="inspect_creative",
                provider="anthropic",
                model=model,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                latency_s=time.perf_counter() - t0,
            )
            text = "".join(b["text"] for b in data["content"] if b.get("type") == "text")
            return json.loads(_extract_json_object(text))

        raise ValueError(f"Unsupported provider: {self.config.provider}")

    def _http_post(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        with httpx.Client(timeout=self.config.request_timeout_s) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    def _new_gemini_client(self) -> Any:
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=90_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def _gemini_generate_with_fallback(
        self, client: Any, model: str, contents: Any, config: Any, case_id: str = ""
    ) -> Any:
        with self._exhausted_lock:
            exhausted = set(self._exhausted_models)
        candidates: list[str] = []
        ordered = [model, self.config.fast_model, *getattr(self.config, "fallback_models", ())]
        for cand in ordered:
            if cand and cand not in exhausted and cand not in candidates:
                candidates.append(cand)
        if not candidates:
            candidates = [model]

        last_exc: Exception | None = None
        for m in candidates:
            max_tries = 1 if m != candidates[-1] else 4
            for attempt in range(max_tries):
                self._rate_limiter.acquire(m)
                try:
                    return client.models.generate_content(model=m, contents=contents, config=config)
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    is_quota = "PerDay" in msg or "GenerateRequestsPerDay" in msg or "limit: 0" in msg
                    is_rate = is_quota or "429" in msg or "RESOURCE_EXHAUSTED" in msg
                    if is_quota or "404" in msg or "NOT_FOUND" in msg:
                        self.tracker.record_retry(
                            case_id=case_id,
                            model=m,
                            error=msg,
                            is_rate_limit=is_rate,
                            is_quota_exhausted=is_quota,
                        )
                        with self._exhausted_lock:
                            self._exhausted_models.add(m)
                        break  # Immediately move to next non-exhausted model
                    if any(
                        code in msg
                        for code in (
                            "503",
                            "504",
                            "502",
                            "500",
                            "429",
                            "UNAVAILABLE",
                            "DEADLINE_EXCEEDED",
                            "RESOURCE_EXHAUSTED",
                            "INTERNAL",
                            "timed out",
                            "ReadTimeout",
                        )
                    ):
                        self.tracker.record_retry(
                            case_id=case_id,
                            model=m,
                            error=msg,
                            is_rate_limit=is_rate,
                            is_quota_exhausted=False,
                        )
                        if m != candidates[-1] and "429" not in msg:
                            break  # Quick failover on transient server stall
                        m_delay = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.I)
                        if m_delay:
                            sleep_s = min(65.0, float(m_delay.group(1)) + 2.0)
                        else:
                            sleep_s = min(45.0, 5.0 * (attempt + 1))
                        time.sleep(sleep_s)
                        continue
                    raise
        assert last_exc is not None
        raise last_exc

    def _call_gemini_structured(
        self, model: str, system_prompt: str, user_prompt: str, schema: Type[TModel], case_id: str = ""
    ) -> tuple[str, int, int, int, int, str]:
        from google.genai import types

        client = self._new_gemini_client()
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.config.temperature,
            "max_output_tokens": 3072,
            "response_mime_type": "application/json",
            "response_schema": schema,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if model != self.config.fast_model:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=512)
        resp = self._gemini_generate_with_fallback(
            client=client,
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
            case_id=case_id,
        )
        usage = resp.usage_metadata
        actual_model = getattr(resp, "model_version", None) or model
        return (
            resp.text,
            getattr(usage, "prompt_token_count", 0) or 0,
            getattr(usage, "candidates_token_count", 0) or 0,
            getattr(usage, "thoughts_token_count", 0) or 0,
            getattr(usage, "cached_content_token_count", 0) or 0,
            actual_model,
        )

    def _call_openai_structured(
        self, model: str, system_prompt: str, user_prompt: str, schema: Type[TModel]
    ) -> tuple[str, int, int, int]:
        json_schema = schema.model_json_schema()
        payload = {
            "model": model,
            "temperature": self.config.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": json_schema,
                },
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._http_post(
            f"{self.config.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
        )
        usage = data.get("usage", {})
        return (
            data["choices"][0]["message"]["content"],
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        )

    def _call_anthropic_structured(
        self, model: str, system_prompt: str, user_prompt: str, schema: Type[TModel]
    ) -> tuple[str, int, int, int]:
        tool_name = f"emit_{schema.__name__}"
        payload = {
            "model": model,
            "max_tokens": 4096,
            "temperature": self.config.temperature,
            "system": system_prompt,
            "tools": [
                {
                    "name": tool_name,
                    "description": f"Emit structured output for {schema.__name__}",
                    "input_schema": schema.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": tool_name},
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = self._http_post(
            f"{self.config.base_url}/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            payload=payload,
        )
        usage = data.get("usage", {})
        tool_input = next(
            b["input"] for b in data["content"] if b.get("type") == "tool_use"
        )
        return (
            json.dumps(tool_input),
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            0,
        )

    def _gemini_tool_loop(
        self,
        *,
        case_id: str,
        purpose: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        tool_schemas: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], Any],
        final_schema: Type[TModel],
        steps_limit: int,
        trace: list[dict[str, Any]],
    ) -> tuple[TModel, list[dict[str, Any]]]:
        from google.genai import types

        client = self._new_gemini_client()
        func_decls = []
        for t in tool_schemas:
            params = t.get("parameters") or {}
            if params.get("properties"):
                func_decls.append(
                    types.FunctionDeclaration(
                        name=t["name"],
                        description=t["description"],
                        parameters=params,
                    )
                )
            else:
                func_decls.append(
                    types.FunctionDeclaration(
                        name=t["name"],
                        description=t["description"],
                    )
                )
        gemini_tools = [types.Tool(function_declarations=func_decls)]
        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]

        # Use fast_model for lightweight tool-dispatch steps; route final synthesis to requested tier
        step_model = self.config.fast_model
        for step in range(steps_limit):
            t0 = time.perf_counter()
            resp = self._gemini_generate_with_fallback(
                client=client,
                model=step_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.config.temperature,
                    max_output_tokens=2048,
                    tools=gemini_tools,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
                case_id=case_id,
            )
            usage = resp.usage_metadata
            actual_model = getattr(resp, "model_version", None) or model
            self.tracker.record(
                case_id=case_id,
                purpose=f"{purpose}_step_{step}",
                provider="gemini",
                model=actual_model,
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                cached_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
                latency_s=time.perf_counter() - t0,
                thoughts_tokens=getattr(usage, "thoughts_token_count", 0) or 0,
            )
            candidate_content = resp.candidates[0].content
            contents.append(candidate_content)

            fn_calls = [p.function_call for p in candidate_content.parts if p.function_call]
            if not fn_calls:
                break

            fn_parts = []
            for fc in fn_calls:
                args = dict(fc.args or {})
                result = tool_executor(fc.name, args)
                trace.append({"step": step, "tool": fc.name, "args": args})
                fn_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            contents.append(types.Content(role="user", parts=fn_parts))

        # Final structured extraction pass grounded in the full tool-populated conversation
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text="Now produce the final validated JSON output strictly matching the required schema. Ensure all strings are properly JSON-escaped."
                    )
                ],
            )
        )
        final_cfg: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.config.temperature,
            "max_output_tokens": 3072,
            "response_mime_type": "application/json",
            "response_schema": final_schema,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        last_exc: Exception | None = None
        for attempt in range(3):
            cur_model = model if attempt == 0 else (self.config.strong_model if attempt == 1 else self.config.fast_model)
            cur_cfg = dict(final_cfg)
            if cur_model == self.config.fast_model:
                cur_cfg.pop("thinking_config", None)
            else:
                cur_cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=512)
            t0 = time.perf_counter()
            final_resp = self._gemini_generate_with_fallback(
                client=client,
                model=cur_model,
                contents=contents,
                config=types.GenerateContentConfig(**cur_cfg),
                case_id=case_id,
            )
            usage = final_resp.usage_metadata
            actual_model = getattr(final_resp, "model_version", None) or cur_model
            self.tracker.record(
                case_id=case_id,
                purpose=f"{purpose}_final" if attempt == 0 else f"{purpose}_final_retry_{attempt}",
                provider="gemini",
                model=actual_model,
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                cached_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
                latency_s=time.perf_counter() - t0,
                thoughts_tokens=getattr(usage, "thoughts_token_count", 0) or 0,
            )
            try:
                parsed = json.loads(_extract_json_object(final_resp.text), strict=False)
                return final_schema.model_validate(parsed), trace
            except Exception as exc:
                last_exc = exc
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=f"Previous JSON output failed to parse ({exc}). Output strictly valid RFC-8259 JSON matching the schema."
                            )
                        ],
                    )
                )
        assert last_exc is not None
        raise last_exc

    def _openai_tool_loop(
        self,
        *,
        case_id: str,
        purpose: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        tool_schemas: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], Any],
        final_schema: Type[TModel],
        steps_limit: int,
        trace: list[dict[str, Any]],
    ) -> tuple[TModel, list[dict[str, Any]]]:
        tools_payload = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tool_schemas
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for step in range(steps_limit):
            t0 = time.perf_counter()
            data = self._http_post(
                f"{self.config.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                payload={
                    "model": model,
                    "temperature": self.config.temperature,
                    "tools": tools_payload,
                    "messages": messages,
                },
            )
            usage = data.get("usage", {})
            self.tracker.record(
                case_id=case_id,
                purpose=f"{purpose}_step_{step}",
                provider=self.config.provider,
                model=model,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                latency_s=time.perf_counter() - t0,
            )
            msg = data["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                args = json.loads(tc["function"].get("arguments") or "{}")
                result = tool_executor(fn_name, args)
                trace.append({"step": step, "tool": fn_name, "args": args})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, default=str),
                    }
                )

        messages.append(
            {
                "role": "user",
                "content": "Emit the final structured JSON strictly matching the schema.",
            }
        )
        t0 = time.perf_counter()
        final_data = self._http_post(
            f"{self.config.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload={
                "model": model,
                "temperature": self.config.temperature,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": final_schema.__name__,
                        "schema": final_schema.model_json_schema(),
                    },
                },
                "messages": messages,
            },
        )
        usage = final_data.get("usage", {})
        self.tracker.record(
            case_id=case_id,
            purpose=f"{purpose}_final",
            provider=self.config.provider,
            model=model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_s=time.perf_counter() - t0,
        )
        parsed = json.loads(final_data["choices"][0]["message"]["content"])
        return final_schema.model_validate(parsed), trace

    def _anthropic_tool_loop(
        self,
        *,
        case_id: str,
        purpose: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        tool_schemas: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], Any],
        final_schema: Type[TModel],
        steps_limit: int,
        trace: list[dict[str, Any]],
    ) -> tuple[TModel, list[dict[str, Any]]]:
        tools_payload = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in tool_schemas
        ]
        emit_name = f"emit_{final_schema.__name__}"
        tools_payload.append(
            {
                "name": emit_name,
                "description": "Submit the final structured output once all required evidence has been retrieved.",
                "input_schema": final_schema.model_json_schema(),
            }
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        for step in range(steps_limit):
            t0 = time.perf_counter()
            data = self._http_post(
                f"{self.config.base_url}/messages",
                headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                payload={
                    "model": model,
                    "max_tokens": 4096,
                    "temperature": self.config.temperature,
                    "system": system_prompt,
                    "tools": tools_payload,
                    "messages": messages,
                },
            )
            usage = data.get("usage", {})
            self.tracker.record(
                case_id=case_id,
                purpose=f"{purpose}_step_{step}",
                provider="anthropic",
                model=model,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                latency_s=time.perf_counter() - t0,
            )
            blocks = data["content"]
            messages.append({"role": "assistant", "content": blocks})
            tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
            for tu in tool_uses:
                if tu["name"] == emit_name:
                    return final_schema.model_validate(tu["input"]), trace
            if not tool_uses:
                break
            tool_results = []
            for tu in tool_uses:
                result = tool_executor(tu["name"], tu.get("input") or {})
                trace.append({"step": step, "tool": tu["name"], "args": tu.get("input") or {}})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": json.dumps(result, default=str),
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        raw, in_tok, out_tok, _ = self._call_anthropic_structured(
            model=model,
            system_prompt=system_prompt,
            user_prompt=f"{user_prompt}\nTool trace gathered: {json.dumps(trace)}",
            schema=final_schema,
        )
        self.tracker.record(
            case_id=case_id,
            purpose=f"{purpose}_final",
            provider="anthropic",
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
        return final_schema.model_validate(json.loads(raw)), trace


def _extract_json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_campaign_brief",
        "description": "Retrieve the campaign brief (goal, qualifying outcome, budget, testing allowance, deadline) for this case's campaign.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_case_scopes",
        "description": "Retrieve all client scopes for this case (and optionally peer scopes if include_peer=true), including eligibility, market, language, audience, platform, channel, and spend caps.",
        "parameters": {
            "type": "object",
            "properties": {"include_peer": {"type": "boolean"}},
            "required": [],
        },
    },
    {
        "name": "get_ad_performance",
        "description": "Retrieve deliveries and ad metadata (ad_copy, cta, media_paths, ad_source, brand) visible at or before as_of, plus video_segment_metrics if any.",
        "parameters": {
            "type": "object",
            "properties": {"include_peer": {"type": "boolean"}},
            "required": [],
        },
    },
    {
        "name": "get_outcome_reports",
        "description": "Retrieve cutoff-safe latest outcome_reports snapshots (reported_on <= as_of) for deliveries in scope (or peer deliveries if include_peer=true).",
        "parameters": {
            "type": "object",
            "properties": {"include_peer": {"type": "boolean"}},
            "required": [],
        },
    },
    {
        "name": "get_secondary_reports",
        "description": "Retrieve cutoff-safe latest secondary_reports snapshots (reported_on <= as_of) filtered to the request's secondary_metric.",
        "parameters": {
            "type": "object",
            "properties": {"include_all_metrics": {"type": "boolean"}},
            "required": [],
        },
    },
    {
        "name": "get_ad_limits",
        "description": "Retrieve cutoff-safe ad_limits (reported_on <= as_of), separating active clearances (effective_on <= as_of) from future-scheduled clearances (effective_on > as_of).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_ab_tests",
        "description": "Retrieve completed A/B comparisons (ab_tests) visible at as_of, along with pooled arm metrics across multi-delivery arms.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "inspect_creative",
        "description": "Inspect the actual image, carousel, or video creative for a given ad_id using multimodal vision and technical/segment metadata.",
        "parameters": {
            "type": "object",
            "properties": {
                "ad_id": {"type": "string"},
                "crop_top_pct": {"type": "number"},
            },
            "required": ["ad_id"],
        },
    },
]


class CaseToolbelt:
    """Implements the 8 strict cutoff-enforced retrieval tools for a single MarketingRequest."""

    def __init__(
        self,
        request: MarketingRequest,
        repo: DatasetRepository,
        media_inspector: MediaInspector,
    ) -> None:
        self.request = request
        self.repo = repo
        self.cutoff = CutoffEngine(repo)
        self.media_inspector = media_inspector
        self.retrieved_source_ids: set[str] = {request.case_id}
        self.excluded_source_ids: set[str] = set()
        self.tool_call_log: list[dict[str, Any]] = []

        self._scopes = self.repo.get_case_scopes(request.case_id)
        self._scope_ids = [s["scope_id"] for s in self._scopes]
        self._peer_scopes = self.repo.get_peer_scopes_for_campaign(request.campaign_id)
        self._deliveries, ex_d = self.cutoff.get_visible_deliveries(self._scope_ids, request.as_of)
        self._peer_deliveries, _ = self.cutoff.get_visible_deliveries(
            [s["scope_id"] for s in self._peer_scopes], request.as_of
        )
        for row in ex_d:
            self.excluded_source_ids.add(row["delivery_id"])

    def execute(self, tool_name: str, args: dict[str, Any]) -> Any:
        dispatch = {
            "get_campaign_brief": lambda a: self.get_campaign_brief(),
            "get_case_scopes": lambda a: self.get_case_scopes(bool(a.get("include_peer", False))),
            "get_ad_performance": lambda a: self.get_ad_performance(bool(a.get("include_peer", False))),
            "get_outcome_reports": lambda a: self.get_outcome_reports(bool(a.get("include_peer", False))),
            "get_secondary_reports": lambda a: self.get_secondary_reports(
                bool(a.get("include_all_metrics", False))
            ),
            "get_ad_limits": lambda a: self.get_ad_limits(),
            "get_ab_tests": lambda a: self.get_ab_tests(),
            "inspect_creative": lambda a: self.inspect_creative(
                str(a["ad_id"]), a.get("crop_top_pct")
            ),
        }
        if tool_name not in dispatch:
            raise ValueError(f"Unknown retrieval tool: {tool_name}")
        result = dispatch[tool_name](args)
        self.tool_call_log.append({"tool": tool_name, "args": args})
        return result

    def get_campaign_brief(self) -> dict[str, Any]:
        brief = self.repo.get_campaign_brief(self.request.campaign_id)
        self.retrieved_source_ids.add(brief.campaign_id)
        return {
            "campaign_id": brief.campaign_id,
            "title": brief.title,
            "about": brief.about,
            "primary_metric": brief.primary_metric,
            "qualifying_outcome": brief.qualifying_outcome,
            "total_budget_text": brief.total_budget_text,
            "testing_allowance_text": brief.testing_allowance_text,
            "decision_deadline_text": brief.decision_deadline_text,
        }

    def get_case_scopes(self, include_peer: bool = False) -> dict[str, Any]:
        for s in self._scopes:
            self.retrieved_source_ids.add(s["scope_id"])
        out: dict[str, Any] = {"client_scopes": self._scopes}
        if include_peer:
            for s in self._peer_scopes:
                self.retrieved_source_ids.add(s["scope_id"])
            out["peer_scopes"] = self._peer_scopes
        return out

    def get_ad_performance(self, include_peer: bool = False) -> dict[str, Any]:
        ads = self.repo.get_ads_for_campaign(self.request.campaign_id)
        ad_by_id = {a["ad_id"]: a for a in ads}
        for a in ads:
            self.retrieved_source_ids.add(a["ad_id"])
        for d in self._deliveries:
            self.retrieved_source_ids.add(d["delivery_id"])

        deliv_ids = [d["delivery_id"] for d in self._deliveries]
        vis_segs, ex_segs = self.cutoff.get_visible_video_segments(deliv_ids, self.request.as_of)
        for row in ex_segs:
            self.excluded_source_ids.add(row["segment_report_id"])
        for row in vis_segs:
            self.retrieved_source_ids.add(row["segment_report_id"])

        out: dict[str, Any] = {
            "deliveries": self._deliveries,
            "ads": [a for a in ads if a["ad_source"] == "campaign"],
            "video_segment_metrics": compute_video_segment_metrics(vis_segs),
        }
        if include_peer:
            for d in self._peer_deliveries:
                self.retrieved_source_ids.add(d["delivery_id"])
            out["peer_deliveries"] = self._peer_deliveries
            out["peer_ads"] = [a for a in ads if a["ad_source"] == "peer"]
            peer_ids = [d["delivery_id"] for d in self._peer_deliveries]
            peer_segs, _ = self.cutoff.get_visible_video_segments(peer_ids, self.request.as_of)
            for row in peer_segs:
                self.retrieved_source_ids.add(row["segment_report_id"])
            out["peer_video_segment_metrics"] = compute_video_segment_metrics(peer_segs)
        out["all_ads_by_id"] = ad_by_id
        return out

    def get_outcome_reports(self, include_peer: bool = False) -> dict[str, Any]:
        deliv_ids = [d["delivery_id"] for d in self._deliveries]
        if include_peer:
            deliv_ids.extend(d["delivery_id"] for d in self._peer_deliveries)
        raw = self.repo.get_raw_outcome_reports(deliv_ids)
        snaps, excluded = resolve_latest_outcome_snapshots(raw, self.request.as_of)
        for ex in excluded:
            self.excluded_source_ids.add(ex["report_id"])
        for snap in snaps.values():
            self.retrieved_source_ids.add(snap["report_id"])
            for p in snap.get("prior_snapshots", []):
                self.retrieved_source_ids.add(p["report_id"])
        return {
            "latest_snapshots": list(snaps.values()),
            "excluded_after_cutoff_count": len(excluded),
        }

    def get_secondary_reports(self, include_all_metrics: bool = False) -> dict[str, Any]:
        deliv_ids = [d["delivery_id"] for d in self._deliveries]
        raw = self.repo.get_raw_secondary_reports(deliv_ids)
        metric_filter = None if include_all_metrics else self.request.secondary_metric
        snaps, excluded = resolve_latest_secondary_snapshots(
            raw, self.request.as_of, metric_name=metric_filter
        )
        for ex in excluded:
            self.excluded_source_ids.add(ex["report_id"])
        for snap in snaps.values():
            self.retrieved_source_ids.add(snap["report_id"])
            for p in snap.get("prior_snapshots", []):
                self.retrieved_source_ids.add(p["report_id"])
        return {
            "latest_snapshots": list(snaps.values()),
            "excluded_after_cutoff_count": len(excluded),
        }

    def get_ad_limits(self) -> dict[str, Any]:
        raw = self.repo.get_raw_ad_limits(self._scope_ids)
        resolved, excluded = resolve_ad_limits_at_cutoff(
            raw, self.request.as_of, self.request.decision_deadline
        )
        for ex in excluded:
            self.excluded_source_ids.add(ex["limit_id"])
        serialized = []
        for lim in resolved.values():
            for row in lim.all_visible_limits:
                self.retrieved_source_ids.add(row["limit_id"])
            serialized.append(
                {
                    "scope_id": lim.scope_id,
                    "ad_id": lim.ad_id,
                    "active_limit": lim.active_limit,
                    "future_limits": lim.future_limits,
                }
            )
        return {
            "limits": serialized,
            "excluded_after_cutoff_count": len(excluded),
        }

    def get_ab_tests(self) -> dict[str, Any]:
        deliv_ids = [d["delivery_id"] for d in self._deliveries]
        vis_rows, ex_rows = self.cutoff.get_visible_ab_tests(deliv_ids, self.request.as_of)
        for ex in ex_rows:
            self.excluded_source_ids.add(ex["comparison_id"])
        for row in vis_rows:
            self.retrieved_source_ids.add(row["comparison_id"])
            self.retrieved_source_ids.add(row["arm_id"])
            self.retrieved_source_ids.add(row["delivery_id"])
        return {"ab_test_rows": vis_rows, "excluded_after_cutoff_count": len(ex_rows)}

    def inspect_creative(
        self, ad_id: str, crop_top_pct: Optional[float] = None
    ) -> dict[str, Any]:
        ad = self.repo.get_ad_by_id(ad_id)
        if ad is None:
            return {"error": f"Ad '{ad_id}' not found"}
        if ad["campaign_id"] != self.request.campaign_id:
            return {"error": f"Ad '{ad_id}' does not belong to {self.request.campaign_id}"}
        self.retrieved_source_ids.add(ad_id)
        rel_deliv_ids = [
            d["delivery_id"] for d in (self._deliveries + self._peer_deliveries) if d["ad_id"] == ad_id
        ]
        segs, _ = self.cutoff.get_visible_video_segments(rel_deliv_ids, self.request.as_of)
        for s in segs:
            self.retrieved_source_ids.add(s["segment_report_id"])
        return self.media_inspector.inspect_ad_media(
            ad,
            crop_top_pct=crop_top_pct,
            video_segments=compute_video_segment_metrics(segs),
        )
