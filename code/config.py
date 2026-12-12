"""Runtime configuration, paths, provider detection, and model pricing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
PROMPTS_DIR = CODE_DIR / "prompts"
EVALUATION_DIR = CODE_DIR / "evaluation"
MULTIMODAL_DIR = CODE_DIR / "multimodal"
CREATIVE_CACHE_PATH = MULTIMODAL_DIR / "creative_cache.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "output.csv"

SQLITE_FILES = {
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

CSV_FILES = {
    "scored": DATASET_DIR / "marketing_requests.csv",
    "sample": DATASET_DIR / "sample_marketing_requests.csv",
    "sample_output": DATASET_DIR / "sample_output.csv",
    "template": DATASET_DIR / "output.csv",
}

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

# USD per 1M tokens (input, output) for usage_report.md cost estimation.
# Values can be overridden via environment variables if using custom pricing.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3-flash-preview": (0.30, 2.50),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
}


@dataclass(frozen=True)
class ModelConfig:
    """Resolved LLM provider and model tier configuration."""

    provider: str
    api_key_env: str
    fast_model: str
    strong_model: str
    vision_model: str
    base_url: Optional[str] = None
    temperature: float = 0.0
    max_agent_steps: int = 3
    max_repair_attempts: int = 2
    request_timeout_s: float = 90.0
    rpm_limit_per_model: int = 12
    fallback_models: tuple[str, ...] = (
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "gemini-3-flash-preview",
        "gemini-3.5-flash-lite",
    )


def load_env_if_present() -> None:
    """Load .env from code/ or repo root if python-dotenv is installed."""
    if load_dotenv is None:
        return
    for candidate in (CODE_DIR / ".env", REPO_ROOT / ".env"):
        if candidate.exists():
            load_dotenv(dotenv_path=candidate, override=False)


def detect_provider() -> tuple[Optional[str], Optional[str]]:
    """Return (provider, api_key_env_name) from environment variables, or (None, None)."""
    load_env_if_present()
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    candidates = [
        ("gemini", "GEMINI_API_KEY"),
        ("gemini", "GOOGLE_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ]
    if explicit:
        for prov, env_name in candidates:
            if prov == explicit and os.environ.get(env_name, "").strip():
                return prov, env_name
        return explicit, ""
    for prov, env_name in candidates:
        if os.environ.get(env_name, "").strip():
            return prov, env_name
    return None, None


def get_model_config() -> Optional[ModelConfig]:
    """Build ModelConfig if credentials are configured; return None if unconfigured."""
    provider, env_name = detect_provider()
    if not provider or not env_name or not os.environ.get(env_name, "").strip():
        return None

    defaults = {
        "gemini": ("gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-3.1-flash-lite", None),
        "openai": ("gpt-4.1-mini", "gpt-4.1", "gpt-4.1-mini", "https://api.openai.com/v1"),
        "openrouter": (
            "google/gemini-2.5-flash",
            "google/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            "https://openrouter.ai/api/v1",
        ),
        "anthropic": (
            "claude-3-5-haiku-latest",
            "claude-sonnet-4-20250514",
            "claude-sonnet-4-20250514",
            "https://api.anthropic.com/v1",
        ),
    }
    fast_def, strong_def, vis_def, url_def = defaults.get(
        provider, ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash", None)
    )
    return ModelConfig(
        provider=provider,
        api_key_env=env_name,
        fast_model=os.environ.get("LLM_FAST_MODEL", fast_def).strip() or fast_def,
        strong_model=os.environ.get("LLM_STRONG_MODEL", strong_def).strip() or strong_def,
        vision_model=os.environ.get("LLM_VISION_MODEL", vis_def).strip() or vis_def,
        base_url=os.environ.get("LLM_BASE_URL", url_def or "").strip() or url_def,
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0.0")),
        max_agent_steps=int(os.environ.get("LLM_MAX_STEPS", "3")),
        max_repair_attempts=int(os.environ.get("LLM_MAX_REPAIRS", "2")),
        rpm_limit_per_model=int(os.environ.get("LLM_RPM_LIMIT", "12")),
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from MODEL_PRICING_PER_1M_USD."""
    normalized = model.split("/")[-1]
    in_rate, out_rate = MODEL_PRICING_PER_1M_USD.get(normalized, (0.0, 0.0))
    return (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate

