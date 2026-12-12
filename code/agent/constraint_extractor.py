"""LLM-powered extraction of unusual natural-language constraints and test economics."""

from __future__ import annotations

import json
import math
import re
from datetime import date, timedelta
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from agent.reasoning import LLMClient
from data.cutoff_engine import ResolvedAdLimit
from data.metrics import evaluate_pending_worst_case
from data.repository import MarketingRequest
from multimodal.media_inspector import normalize_crop_top_pct


class VariantEconomicsOverride(BaseModel):
    """Per-variant or per-(variant, scope) contribution / incentive / reservation rule."""

    ad_id: str
    scope_id: Optional[str] = None
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    reservation_price_usd: Optional[float] = None
    is_full_budget_alternative: bool = False
    is_indivisible_block: bool = False
    floor_projected_outcomes: bool = False


class CropRestriction(BaseModel):
    """Placement crop restriction (e.g., top 76% of image height)."""

    ad_id: str
    scope_id: Optional[str] = None
    crop_top_pct: float
    note: str

    @field_validator("crop_top_pct")
    @classmethod
    def _validate_crop_pct(cls, v: float) -> float:
        norm = normalize_crop_top_pct(v)
        assert norm is not None
        return norm


class PendingWorstCaseOverride(BaseModel):
    """Explicitly authorized conservative worst-case bound evaluation for a pending secondary metric."""

    ad_id: str
    scope_id: Optional[str] = None
    authorized_by_request: bool = False
    cohort_denominator: int
    adjudicated_count: int
    adjudicated_positive_count: int
    unresolved_count: int
    source_evidence_ids: list[str] = Field(default_factory=list)
    notes: str = ""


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
    pending_worst_case_overrides: list[PendingWorstCaseOverride] = Field(default_factory=list)
    crop_restrictions: list[CropRestriction] = Field(default_factory=list)
    proposed_test_spec: ProposedTestSpec = Field(default_factory=ProposedTestSpec)
    market_or_language_exclusions: list[str] = Field(default_factory=list)
    special_calculations_requested: list[str] = Field(default_factory=list)


_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_INDIVISIBLE_LIMIT_PAT = re.compile(
    r"(?:indivisible|full block price|no partial placement|no partial block|"
    r"signed booking for the next flight|full \$\d+(?:\.\d+)? booking|"
    r"use these terms for this reservation only|fixed media booking)",
    re.I,
)
_EXCLUSIVITY_QUESTION_PAT = re.compile(
    r"\b(?:use at most one|book at most one|reserve at most one|fund at most one|"
    r"reserve only one|book only one|choose only one|pick only one|can take one\b.*\bbooking\b|"
    r"at most one\s+(?:complete\s+|full[- ]budget\s+|fixed\s+|signed\s+)?(?:block|booking|reservation|placement|alternative|ad|option|variant)\b|"
    r"choose one of the two|pick one of the two|one complete block|"
    r"which signed booking|which of the two (?:fixed|signed)|full[- ]budget alternatives|"
    r"only one of the offered|which product should lead)\b"
    r"|\bone more \$\d+(?:\.\d+)? block\b",
    re.I,
)
_INDIVISIBLE_QUESTION_PAT = re.compile(
    r"\b(?:no partial blocks?|no partial placements?|indivisible|complete block at its signed|"
    r"full[- ]budget alternatives|fixed media bookings?|fixed reservations?)\b",
    re.I,
)
_FLOOR_QUESTION_PAT = re.compile(
    r"\b(?:round(?:ing|ed)? (?:the projected count )?down|round down|floor)\b",
    re.I,
)
_WORST_CASE_AUTH_PAT = re.compile(
    r"\bworst[- ]case\b.*\b(?:limit|threshold|at or below|at least|before spending|spend)\b"
    r"|\brequire\b.*\bworst[- ]case\b",
    re.I,
)


def _parse_int_token(tok: str) -> Optional[int]:
    cleaned = tok.strip().lower()
    if cleaned.isdigit():
        return int(cleaned)
    return _NUMBER_WORDS.get(cleaned)


def parse_indivisible_reservations(
    request: MarketingRequest,
    resolved_limits: dict[tuple[str, str], ResolvedAdLimit],
) -> dict[str, Any]:
    """
    Independently inspect request.question and signed active ad_limits.reason
    for indivisible fixed-price block bookings, exclusivity, and floor rounding.
    """
    q = request.question or ""
    mutually_exclusive = bool(_EXCLUSIVITY_QUESTION_PAT.search(q))
    question_indivisible = bool(_INDIVISIBLE_QUESTION_PAT.search(q))
    floor_outcomes = bool(_FLOOR_QUESTION_PAT.search(q))

    blocks: dict[tuple[str, str], float] = {}
    for (scope_id, ad_id), rl in sorted(resolved_limits.items()):
        act = rl.active_limit
        if not act:
            continue
        reason = str(act.get("reason") or "")
        max_sp = act.get("max_spend_usd")
        if max_sp is None or float(max_sp) <= 0:
            continue
        if _INDIVISIBLE_LIMIT_PAT.search(reason) or (
            mutually_exclusive and question_indivisible and "provisional" not in reason.lower()
        ):
            blocks[(ad_id, scope_id)] = round(float(max_sp), 2)

    return {
        "has_indivisible_blocks": bool(blocks) or question_indivisible,
        "mutually_exclusive": mutually_exclusive,
        "floor_outcomes": floor_outcomes,
        "blocks": blocks,
    }


def _match_pending_target_pair(
    request: MarketingRequest,
    deliveries: list[dict[str, Any]],
    secondary_snaps: dict[tuple[str, str], dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    scopes_by_id: dict[str, dict[str, Any]],
) -> Optional[tuple[str, str, Optional[int]]]:
    """Find the single grounded pending (ad_id, scope_id) targeted by a worst-case rule."""
    pending_pairs: list[tuple[str, str, Optional[int], str]] = []
    for d in deliveries:
        did = d["delivery_id"]
        ss = secondary_snaps.get((did, request.secondary_metric))
        if ss is None or ss.get("numerator") is not None:
            continue
        aid = d["ad_id"]
        sid = d["scope_id"]
        sc = scopes_by_id.get(sid) or {}
        if sc.get("eligible") != 1:
            continue
        ad_txt = f"{(ads_by_id.get(aid) or {}).get('ad_copy', '')} {sc.get('language', '')} {sc.get('region', '')} {sc.get('audience', '')}".lower()
        pending_pairs.append((aid, sid, ss.get("denominator"), ad_txt))

    if not pending_pairs:
        return None
    if len(pending_pairs) == 1:
        aid, sid, den, _ = pending_pairs[0]
        return aid, sid, den

    ql = (request.question or "").lower()
    for aid, sid, den, _ in pending_pairs:
        if re.search(rf"\b{re.escape(aid.lower())}\b", ql):
            exact_aid = [p for p in pending_pairs if p[0] == aid]
            if len(exact_aid) == 1:
                return exact_aid[0][0], exact_aid[0][1], exact_aid[0][2]
    for lang_hint in ("spanish", "english", "hindi", "french", "telugu", "marathi"):
        if lang_hint in ql:
            matched = [p for p in pending_pairs if lang_hint in p[3] or (lang_hint == "spanish" and "es-" in p[3])]
            if len(matched) == 1:
                return matched[0][0], matched[0][1], matched[0][2]
    return None


def parse_worst_case_pending_authorization(
    *,
    request: MarketingRequest,
    deliveries: list[dict[str, Any]],
    secondary_snaps: dict[tuple[str, str], dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    scopes_by_id: dict[str, dict[str, Any]],
) -> Optional[PendingWorstCaseOverride]:
    """
    Independently check whether request.question explicitly authorizes worst-case
    bounds for a pending secondary cohort and validate count consistency.
    Returns None if not explicitly authorized or mathematically inconsistent.
    """
    q = request.question or ""
    ql = q.lower()
    if not _WORST_CASE_AUTH_PAT.search(q):
        return None
    if re.search(r"\b(?:defer|wait until settled|do not spend while pending)\b", ql):
        return None

    target = _match_pending_target_pair(request, deliveries, secondary_snaps, ads_by_id, scopes_by_id)
    if target is None:
        return None
    ad_id, scope_id, db_denom = target

    # Extract fixed cohort denominator
    denom_val: Optional[int] = None
    for pat in (
        r"\b(?:fixed\s+)?(\d+)[-\s]+\w+\s+cohort\b",
        r"\bdenominator\s+(?:stays|is|=)\s*(\d+)\b",
        r"\bcohort\s+of\s+(\d+)\b",
    ):
        m = re.search(pat, q, re.I)
        if m:
            denom_val = int(m.group(1))
            break
    if denom_val is None and db_denom is not None:
        denom_val = int(db_denom)

    adj_val: Optional[int] = None
    m_adj = re.search(r"\b(\d+|[a-z]+)\s+(?:have been|has been|are|were)?\s*adjudicated\b", q, re.I)
    if m_adj:
        adj_val = _parse_int_token(m_adj.group(1))

    unres_val: Optional[int] = None
    m_unr = re.search(r"\b(\d+|[a-z]+)\s+(?:are|is|remain|remaining)?\s*unresolved\b", q, re.I)
    if m_unr:
        unres_val = _parse_int_token(m_unr.group(1))

    pos_val: Optional[int] = None
    for pat in (
        r"\brecords?\s+(\d+|[a-z]+)\s+(?:\w+\s+){0,2}(?:among|out of|in)\s+the\s+(?:\d+|[a-z]+)\s+adjudicated\b",
        r"\b(\d+|[a-z]+)\s+(?:misroutes?|failures?|rejections?|cancellations?|returns?|successes?|compliant|eligible)\s+(?:among|out of|in)\s+(?:the\s+)?(?:\d+|[a-z]+)\s+adjudicated\b",
    ):
        m_pos = re.search(pat, q, re.I)
        if m_pos:
            pos_val = _parse_int_token(m_pos.group(1))
            if pos_val is not None:
                break

    if denom_val is None or adj_val is None or unres_val is None or pos_val is None:
        return None

    check = evaluate_pending_worst_case(
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
        cohort_denominator=denom_val,
        adjudicated_count=adj_val,
        adjudicated_positive_count=pos_val,
        unresolved_count=unres_val,
        db_denominator=db_denom,
        authorized_by_request=True,
    )
    if not check["consistent"]:
        return None

    return PendingWorstCaseOverride(
        ad_id=ad_id,
        scope_id=scope_id,
        authorized_by_request=True,
        cohort_denominator=denom_val,
        adjudicated_count=adj_val,
        adjudicated_positive_count=pos_val,
        unresolved_count=unres_val,
        source_evidence_ids=[request.case_id, scope_id, ad_id],
        notes=f"best={check['best_case_pct']}%, worst={check['worst_case_pct']}%, {request.secondary_operator} {request.secondary_limit_pct}%",
    )


def reconcile_extracted_constraints(
    extracted: ExtractedConstraints,
    *,
    request: MarketingRequest,
    resolved_limits: dict[tuple[str, str], ResolvedAdLimit],
    deliveries: Optional[list[dict[str, Any]]] = None,
    secondary_snaps: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    ads_by_id: Optional[dict[str, dict[str, Any]]] = None,
    scopes_by_id: Optional[dict[str, dict[str, Any]]] = None,
) -> ExtractedConstraints:
    """
    Merge LLM-extracted constraints with independent deterministic rules from
    request.question and signed ad_limits so neither missed nor hallucinated overrides apply.
    """
    booking = parse_indivisible_reservations(request, resolved_limits)
    if booking["mutually_exclusive"]:
        extracted.mutually_exclusive_reservations = True
    elif not booking["has_indivisible_blocks"]:
        # Strip spurious mutually_exclusive hallucinations on ordinary cap/multi-market cases
        extracted.mutually_exclusive_reservations = False

    ov_by_pair: dict[tuple[str, Optional[str]], VariantEconomicsOverride] = {
        (o.ad_id, o.scope_id): o for o in extracted.variant_economics
    }
    for (aid, sid), quote_usd in booking["blocks"].items():
        ov = ov_by_pair.get((aid, sid)) or ov_by_pair.get((aid, None))
        if ov is None:
            ov = VariantEconomicsOverride(
                ad_id=aid,
                scope_id=sid,
                reservation_price_usd=quote_usd,
                is_full_budget_alternative=booking["mutually_exclusive"],
                is_indivisible_block=True,
                floor_projected_outcomes=booking["floor_outcomes"],
            )
            extracted.variant_economics.append(ov)
            ov_by_pair[(aid, sid)] = ov
        else:
            if ov.reservation_price_usd is None:
                ov.reservation_price_usd = quote_usd
            ov.is_indivisible_block = True
            if booking["mutually_exclusive"]:
                ov.is_full_budget_alternative = True
            if booking["floor_outcomes"]:
                ov.floor_projected_outcomes = True

    valid_block_ads = {aid for (aid, _) in booking["blocks"]}
    for ov in extracted.variant_economics:
        if booking["blocks"]:
            has_block_quote = (ov.ad_id, ov.scope_id) in booking["blocks"] or ov.ad_id in valid_block_ads
            if not has_block_quote:
                ov.is_indivisible_block = False
                ov.is_full_budget_alternative = False
        elif not booking["has_indivisible_blocks"]:
            ov.is_indivisible_block = False
            ov.is_full_budget_alternative = False
        if ov.is_full_budget_alternative:
            ov.is_indivisible_block = True

    # Independently verify or construct pending worst-case overrides (never trust unauthorized LLM exceptions)
    if deliveries is not None and secondary_snaps is not None:
        indep_pw = parse_worst_case_pending_authorization(
            request=request,
            deliveries=deliveries,
            secondary_snaps=secondary_snaps,
            ads_by_id=ads_by_id or {},
            scopes_by_id=scopes_by_id or {},
        )
        if indep_pw is None:
            # Strip any hallucinated / unauthorized pending worst-case exception from LLM output
            extracted.pending_worst_case_overrides = []
        else:
            db_den_map = {
                (d["ad_id"], d["scope_id"]): (secondary_snaps.get((d["delivery_id"], request.secondary_metric)) or {}).get("denominator")
                for d in deliveries
            }
            valid_llm_pw: list[PendingWorstCaseOverride] = []
            for pw in extracted.pending_worst_case_overrides:
                chk = evaluate_pending_worst_case(
                    operator=request.secondary_operator,
                    limit_pct=request.secondary_limit_pct,
                    cohort_denominator=pw.cohort_denominator,
                    adjudicated_count=pw.adjudicated_count,
                    adjudicated_positive_count=pw.adjudicated_positive_count,
                    unresolved_count=pw.unresolved_count,
                    db_denominator=db_den_map.get((pw.ad_id, pw.scope_id)),
                    authorized_by_request=True,
                )
                if chk["consistent"]:
                    pw.authorized_by_request = True
                    valid_llm_pw.append(pw)
            if not valid_llm_pw:
                valid_llm_pw = [indep_pw]
            extracted.pending_worst_case_overrides = valid_llm_pw

    return extracted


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
        "(2) indivisible reservations & mutually_exclusive_reservations: works across ALL objectives (cost_per_outcome, max_confirmed_outcomes, net_value). "
        "Set mutually_exclusive_reservations=true when the request states bookings are alternatives ('at most one', 'choose one', 'reserve only one', 'can take one', 'full-budget alternatives'). "
        "For each ad whose ad_limits.reason or request defines an indivisible/fixed block quote ('indivisible booking', 'full block price', 'no partial placement', 'no partial blocks', 'fixed media booking', 'full $X booking'), "
        "set reservation_price_usd to that exact dollar quote, is_indivisible_block=true, is_full_budget_alternative=true if mutually exclusive, and floor_projected_outcomes=true ONLY when rounding down / whole outcomes is explicitly required. "
        "NEVER treat standard multi-market cap allocations as mutually exclusive; "
        "(3) pending_worst_case_overrides: ONLY when the request explicitly authorizes deciding today using a worst-case rate bound on a pending fixed cohort (specifying denominator, adjudicated count, observed failures/successes, and unresolved count), populate PendingWorstCaseOverride with exact grounded counts and authorized_by_request=true (leave empty for normal pending reports without explicit worst-case authorization); "
        "(4) A/B test pricing & proposals: set proposed_test_spec.test_requested=true ONLY when the request asks to propose, sketch, draft, design, or write a testable creative/copy sentence/edit, experiment, or follow-up test, OR asks what result would justify switching/testing a creative/audience/variant (set test_requested=false for pure budget allocation, secondary threshold checks, or hypothetical sensitivity math like 'calculate the rate if one project failed'); "
        "put per-arm media cost (e.g. '$25 per arm', '$25 for each arm') in arm_media_cost_usd (NOT setup_fee_usd), "
        "put ONLY explicit one-time readout/setup charges in setup_fee_usd (0.0 if none), leave arm_media_cost_usd null if unstated; "
        "extract sample size per arm, available pool per arm, daily cap per arm, test slot start date (YYYY-MM-DD), review days, and result deadline (YYYY-MM-DD, ONLY if explicitly stated for the test result); "
        "(5) image crop restrictions: extract crop_top_pct on the 0–100 percentage scale (e.g. 76.0 for 'top 76% of its height', never 0.76); "
        "(6) creative_edit_or_brief_requested: set true whenever the request asks to write/propose/draft/sketch/recommend a creative edit, testable copy sentence, opening shot change, or new creative brief; "
        "needs_creative_inspection: set true ONLY when the question asks about visuals/images/videos/timestamps/opening shots/copy edits/new creative briefs, "
        "peer creatives, image crops, or creative-market/language mismatches (false for pure numeric/allocation queries); "
        "(7) complexity_tier ('complex' if net_value projections, indivisible block choices, worst-case pending cohort checks, variant-specific pricing, test proposals/timing, >= floor boundary checks, hypothetical sensitivity calculations, creative inspection/edits, peer benchmarks, partial exports, or A/B confounding apply, else 'routine'). "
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
        resolved_limits: Optional[dict[tuple[str, str], ResolvedAdLimit]] = None,
        deliveries: Optional[list[dict[str, Any]]] = None,
        secondary_snaps: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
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
            or any(kw in request.question.lower() for kw in ("worst-case", "worst case", "indivisible", "complete block"))
        ):
            extracted.complexity_tier = "complex"
        if resolved_limits is not None:
            extracted = reconcile_extracted_constraints(
                extracted,
                request=request,
                resolved_limits=resolved_limits,
                deliveries=deliveries,
                secondary_snaps=secondary_snaps,
                ads_by_id={a["ad_id"]: a for a in ads},
                scopes_by_id={s["scope_id"]: s for s in scopes},
            )
        return extracted

