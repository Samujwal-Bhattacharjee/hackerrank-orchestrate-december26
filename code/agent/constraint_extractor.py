"""LLM-powered extraction of unusual natural-language constraints and test economics."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any, Optional

from pydantic import BaseModel, Field

from agent.reasoning import LLMClient
from data.repository import MarketingRequest


class VariantEconomicsOverride(BaseModel):
    """Per-variant or per-(variant, scope) contribution / incentive / reservation rule."""

    ad_id: str
    scope_id: Optional[str] = None
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    reservation_price_usd: Optional[float] = None
    is_full_budget_alternative: bool = False
    floor_projected_outcomes: bool = False


class CropRestriction(BaseModel):
    """Placement crop restriction (e.g., top 76% of image height)."""

    ad_id: str
    scope_id: Optional[str] = None
    crop_top_pct: float
    note: str


class ProposedTestSpec(BaseModel):
    """Test pricing, sizing, and timing specification extracted from question or ad_limits.reason."""

    test_requested: bool = False
    arm_media_cost_usd: Optional[float] = None
    num_arms: int = 2
    setup_fee_usd: float = 0.0
    target_sample_per_arm: Optional[int] = None
    available_per_arm: Optional[int] = None
    daily_cap_per_arm: Optional[int] = None
    start_date: Optional[str] = None  # YYYY-MM-DD
    review_days: Optional[int] = None
    result_deadline: Optional[str] = None  # YYYY-MM-DD
    notes: str = ""


class ExtractedConstraints(BaseModel):
    """Structured rules extracted by the LLM from natural language instructions and limits."""

    complexity_tier: str = Field(
        default="routine",
        description="'routine' for standard cost_per_outcome/max_confirmed_outcomes; 'complex' when net_value projections, variant-specific pricing, test proposals/timing, >= boundary checks, hypothetical sensitivity math, partial exports, creative generation/edits, or peer/A/B confounding apply.",
    )
    needs_creative_inspection: bool = False
    creative_edit_or_brief_requested: bool = False
    creative_ad_ids_to_inspect: list[str] = Field(default_factory=list)
    needs_peer_benchmark_check: bool = False
    mutually_exclusive_reservations: bool = False
    variant_economics: list[VariantEconomicsOverride] = Field(default_factory=list)
    crop_restrictions: list[CropRestriction] = Field(default_factory=list)
    proposed_test_spec: ProposedTestSpec = Field(default_factory=ProposedTestSpec)
    market_or_language_exclusions: list[str] = Field(default_factory=list)
    special_calculations_requested: list[str] = Field(default_factory=list)


def compute_test_feasibility(
    spec: ProposedTestSpec,
    available_for_test_usd: float,
) -> dict[str, Any]:
    """
    Deterministically compute test cost, budget fit, delivery/review duration,
    expected result date, and deadline fit from extracted test parameters.
    """
    out: dict[str, Any] = {}
    if spec.arm_media_cost_usd is not None:
        est_cost = round(spec.arm_media_cost_usd * spec.num_arms + (spec.setup_fee_usd or 0.0), 2)
        out["estimated_cost_usd"] = est_cost
        out["available_for_test_usd"] = round(available_for_test_usd, 2)
        out["fits_budget"] = available_for_test_usd + 1e-9 >= est_cost

    if (
        spec.target_sample_per_arm is not None
        and spec.daily_cap_per_arm is not None
        and spec.daily_cap_per_arm > 0
        and spec.start_date
        and spec.review_days is not None
    ):
        delivery_days = int(math.ceil(spec.target_sample_per_arm / spec.daily_cap_per_arm))
        start_dt = date.fromisoformat(spec.start_date)
        settle_dt = start_dt + timedelta(days=delivery_days + int(spec.review_days))
        out["delivery_days"] = delivery_days
        out["review_days"] = int(spec.review_days)
        out["expected_result_date"] = settle_dt.isoformat()
        sample_feasible = (
            spec.available_per_arm is None or spec.available_per_arm >= spec.target_sample_per_arm
        )
        out["sample_capacity_ok"] = sample_feasible
        if spec.result_deadline:
            deadline_dt = date.fromisoformat(spec.result_deadline)
            out["fits_deadline"] = bool(sample_feasible and settle_dt <= deadline_dt)
    return out


class ConstraintExtractor:
    """Uses the LLM to interpret unusual request rules, ad_limits.reason notes, and test specs."""

    SYSTEM_PROMPT = (
        "You extract exact structured business rules from a marketing request, its campaign brief, "
        "ad_limits.reason texts, and outcome measurement definitions. "
        "Read carefully for: (1) variant-specific signed contribution values or reservation prices; "
        "(2) mutually_exclusive_reservations and is_full_budget_alternative: ONLY set true when request.objective == 'net_value' "
        "AND the request explicitly states that candidate bookings are mutually exclusive full-budget alternatives (e.g. 'use at most one'); "
        "NEVER set true for cost_per_outcome or standard multi-market cap/spending-order allocations; "
        "(3) A/B test pricing & proposals: set proposed_test_spec.test_requested=true ONLY when the request asks to propose, sketch, draft, design, or write a testable creative/copy sentence/edit, experiment, or follow-up test, OR asks what result would justify switching/testing a creative/audience/variant (set test_requested=false for pure budget allocation, secondary threshold checks, or hypothetical sensitivity math like 'calculate the rate if one project failed'); "
        "put per-arm media cost (e.g. '$25 per arm', '$25 for each arm') in arm_media_cost_usd (NOT setup_fee_usd), "
        "put ONLY explicit one-time readout/setup charges in setup_fee_usd (0.0 if none), leave arm_media_cost_usd null if unstated; "
        "extract sample size per arm, available pool per arm, daily cap per arm, test slot start date (YYYY-MM-DD), review days, and result deadline (YYYY-MM-DD, ONLY if explicitly stated for the test result); "
        "(4) image crop restrictions (e.g. top 76% of height); "
        "(5) creative_edit_or_brief_requested: set true whenever the request asks to write/propose/draft/sketch/recommend a creative edit, testable copy sentence, opening shot change, or new creative brief; "
        "needs_creative_inspection: set true ONLY when the question asks about visuals/images/videos/timestamps/opening shots/copy edits/new creative briefs, "
        "peer creatives, image crops, or creative-market/language mismatches (false for pure numeric/allocation queries); "
        "(6) complexity_tier ('complex' if net_value projections, variant-specific pricing, test proposals/timing, >= floor boundary checks, hypothetical sensitivity calculations, creative inspection/edits, peer benchmarks, partial exports, or A/B confounding apply, else 'routine'). "
        "Do NOT invent or guess prices, dates, or values absent from the provided text."
    )

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client

    def extract(
        self,
        request: MarketingRequest,
        brief_dict: dict[str, Any],
        scopes: list[dict[str, Any]],
        ads: list[dict[str, Any]],
        limits_data: dict[str, Any],
        outcome_snaps: list[dict[str, Any]],
        ab_test_rows: list[dict[str, Any]],
        video_segments: list[dict[str, Any]],
    ) -> ExtractedConstraints:
        compact_limits = []
        for entry in limits_data.get("limits", []):
            active = entry.get("active_limit")
            if active:
                compact_limits.append(
                    {
                        "scope_id": entry["scope_id"],
                        "ad_id": entry["ad_id"],
                        "max_spend_usd": active.get("max_spend_usd"),
                        "remaining_capacity": active.get("remaining_capacity"),
                        "effective_on": active.get("effective_on"),
                        "reason": active.get("reason"),
                    }
                )
            for fut in entry.get("future_limits", []):
                compact_limits.append(
                    {
                        "scope_id": entry["scope_id"],
                        "ad_id": entry["ad_id"],
                        "future_effective_on": fut.get("effective_on"),
                        "max_spend_usd": fut.get("max_spend_usd"),
                        "reason": fut.get("reason"),
                    }
                )

        payload = {
            "request": {
                "case_id": request.case_id,
                "campaign_id": request.campaign_id,
                "question": request.question,
                "as_of": request.as_of,
                "decision_deadline": request.decision_deadline,
                "budget_usd": request.budget_usd,
                "objective": request.objective,
                "success_event": request.success_event,
                "outcome_value_usd": request.outcome_value_usd,
                "incentive_cost_usd": request.incentive_cost_usd,
                "secondary_metric": request.secondary_metric,
                "secondary_operator": request.secondary_operator,
                "secondary_limit_pct": request.secondary_limit_pct,
            },
            "brief": brief_dict,
            "scopes": [
                {
                    "scope_id": s["scope_id"],
                    "country": s["country"],
                    "region": s["region"],
                    "language": s["language"],
                    "eligible": s["eligible"],
                    "max_spend_usd": s["max_spend_usd"],
                }
                for s in scopes
            ],
            "ads": [
                {
                    "ad_id": a["ad_id"],
                    "ad_source": a["ad_source"],
                    "brand": a["brand"],
                    "cta": a["cta"],
                    "ad_copy": a["ad_copy"],
                    "media_paths": a["media_paths"],
                }
                for a in ads
            ],
            "limits": compact_limits,
            "measurement_definitions": [
                {
                    "report_id": o["report_id"],
                    "delivery_id": o["delivery_id"],
                    "measurement_definition": o.get("measurement_definition"),
                }
                for o in outcome_snaps
                if o.get("measurement_definition")
            ],
            "has_ab_tests": len(ab_test_rows) > 0,
            "has_video_segments": len(video_segments) > 0,
        }
        user_prompt = (
            "Extract all structured business rules and test parameters from this case:\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        extracted = self.llm.generate_structured(
            case_id=request.case_id,
            purpose="extract_constraints",
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=ExtractedConstraints,
            tier="fast",
        )
        # Ensure >= boundary checks or genuine analytical/sensitivity calculations escalate to strong tier
        sensitivity_kw = ("what if", "one fewer", "one additional", "tolerate", "shortfall", "gap", "exactly at", "confound", "partial")
        if (
            request.secondary_operator == ">="
            or request.objective == "net_value"
            or extracted.proposed_test_spec.test_requested
            or extracted.creative_edit_or_brief_requested
            or any(kw in request.question.lower() for kw in sensitivity_kw)
        ):
            extracted.complexity_tier = "complex"
        return extracted

