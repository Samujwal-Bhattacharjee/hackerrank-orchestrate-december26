"""Deterministic verifier validating schemas, budget math, eligibility, limits, and cutoff safety."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent.allocation_optimizer import CandidatePlacement
from data.repository import MarketingRequest


VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


@dataclass
class VerificationReport:
    """Result of deterministic verification on a single case plan."""

    case_id: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def verify_case_plan(
    *,
    request: MarketingRequest,
    plan: dict[str, Any],
    candidates: list[CandidatePlacement],
    retrieved_source_ids: set[str],
    excluded_source_ids: set[str],
    scopes: list[dict[str, Any]],
) -> VerificationReport:
    """Verify every output schema, constraint, budget, and cutoff requirement."""
    errors: list[str] = []
    warnings: list[str] = []
    cand_map = {(c.ad_id, c.scope_id): c for c in candidates}
    scope_map = {s["scope_id"]: s for s in scopes}

    # 1. Check required columns & JSON array structure
    json_cols = (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    )
    parsed: dict[str, list[dict[str, Any]]] = {}
    for col in json_cols:
        val = plan.get(col)
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except json.JSONDecodeError as e:
                errors.append(f"{col} invalid JSON: {e}")
                continue
        if not isinstance(val, list) or not all(isinstance(item, dict) for item in val):
            errors.append(f"{col} must be a JSON array of objects")
            continue
        parsed[col] = val

    # 2. Budget reconciliation & non-negativity
    allocs = parsed.get("allocations_json", [])
    try:
        unalloc = float(plan["unallocated_budget_usd"])
    except (KeyError, TypeError, ValueError):
        errors.append("unallocated_budget_usd must be numeric")
        unalloc = -1.0

    total_alloc = 0.0
    scope_totals: dict[str, float] = {}
    for a in allocs:
        ad_id = a.get("ad_variant_id")
        scope_obj = a.get("scope") or {}
        scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt = a.get("allocation_usd")
        if not ad_id or not scope_id or amt is None:
            errors.append(f"Allocation missing required fields: {a}")
            continue
        amt_f = float(amt)
        if amt_f < 0:
            errors.append(f"Negative allocation for ({ad_id}, {scope_id}): {amt_f}")
        total_alloc += amt_f
        scope_totals[scope_id] = scope_totals.get(scope_id, 0.0) + amt_f

        # Scope eligibility & cap check
        sc = scope_map.get(scope_id)
        if sc is None:
            errors.append(f"Allocated unknown scope_id {scope_id}")
        elif sc["eligible"] != 1:
            errors.append(f"Allocated ineligible scope {scope_id} (eligible={sc['eligible']})")

        cand = cand_map.get((ad_id, scope_id))
        if cand is None:
            errors.append(f"Allocated unverified (ad_id, scope_id)=({ad_id}, {scope_id})")
        else:
            if not cand.is_eligible_for_funding:
                errors.append(
                    f"Allocated ineligible candidate ({ad_id}, {scope_id}): {cand.ineligible_reason}"
                )
            if amt_f > cand.effective_cap_usd + 1e-6:
                errors.append(
                    f"Allocation {amt_f} exceeds effective cap {cand.effective_cap_usd} for ({ad_id}, {scope_id})"
                )

    for sid, stot in scope_totals.items():
        sc = scope_map.get(sid)
        if sc and sc["max_spend_usd"] is not None and stot > float(sc["max_spend_usd"]) + 1e-6:
            errors.append(f"Scope {sid} total {stot} exceeds scope max_spend_usd {sc['max_spend_usd']}")

    if unalloc < -1e-6:
        errors.append(f"Negative unallocated_budget_usd: {unalloc}")
    if abs((total_alloc + unalloc) - float(request.budget_usd)) > 1e-4:
        errors.append(
            f"Budget mismatch: allocated {total_alloc} + unallocated {unalloc} != budget {request.budget_usd}"
        )

    # 3. decision_metrics_json schema check
    for dm in parsed.get("decision_metrics_json", []):
        if "ad_variant_id" not in dm or not isinstance(dm.get("scope"), dict):
            errors.append(f"decision_metrics item missing ad_variant_id or scope: {dm}")
            continue
        for key in ("primary", "secondary"):
            sub = dm.get(key)
            if not isinstance(sub, dict):
                errors.append(f"decision_metrics missing '{key}': {dm}")
                continue
            if sub.get("status") not in VALID_METRIC_STATUSES:
                errors.append(f"Invalid {key} status '{sub.get('status')}' in {dm}")
            if sub.get("status") == "pending" and sub.get("value") is not None:
                errors.append(f"Pending {key} must have null value, got {sub.get('value')}")
            if key == "secondary":
                if sub.get("operator") != request.secondary_operator:
                    errors.append(
                        f"Secondary operator mismatch: {sub.get('operator')} != {request.secondary_operator}"
                    )
                if sub.get("status") == "pending" and sub.get("meets_limit") is not None:
                    errors.append("Pending secondary metric must have meets_limit=null")

    # 4. comparisons_json schema & test budget reconciliation check
    for comp in parsed.get("comparisons_json", []):
        st = comp.get("status")
        if st not in ("analyzed", "proposed"):
            errors.append(f"Invalid comparison status: {st}")
        for list_k in ("arms", "varied", "held_fixed"):
            if not isinstance(comp.get(list_k), list) or not all(
                isinstance(x, str) for x in comp[list_k]
            ):
                errors.append(f"Comparison field '{list_k}' must be list[str]: {comp}")
        if st == "analyzed":
            cid_comp = comp.get("comparison_id")
            if not cid_comp or not comp.get("finding"):
                errors.append(f"Analyzed comparison must include comparison_id and finding: {comp}")
            elif cid_comp in excluded_source_ids:
                errors.append(f"LEAKAGE DETECTED: comparison_id '{cid_comp}' excluded by cutoff")
            elif cid_comp not in retrieved_source_ids:
                errors.append(
                    f"Fabricated or unretrieved comparison_id '{cid_comp}'. Only use comparison_ids from ab_tests."
                )
        elif st == "proposed":
            if comp.get("comparison_id") is not None or not comp.get("decision_rule"):
                errors.append(
                    f"Proposed comparison must have comparison_id=null and decision_rule: {comp}"
                )
            if "available_for_test_usd" in comp and comp["available_for_test_usd"] is not None:
                if abs(float(comp["available_for_test_usd"]) - unalloc) > 1e-4:
                    errors.append(
                        f"Comparison available_for_test_usd ({comp['available_for_test_usd']}) != unallocated_budget_usd ({unalloc})"
                    )

    # 5. creative_recommendations_json citation check
    for rec in parsed.get("creative_recommendations_json", []):
        sid_ref = rec.get("source_id")
        if sid_ref:
            if sid_ref in excluded_source_ids:
                errors.append(f"LEAKAGE DETECTED: creative_recommendation cites post-cutoff source_id '{sid_ref}'")
            if sid_ref not in retrieved_source_ids:
                errors.append(f"Unsupported creative_recommendation source_id '{sid_ref}'")

    # 6. evidence_refs_json citation & cutoff protection check
    refs = parsed.get("evidence_refs_json", [])
    if not refs:
        errors.append("evidence_refs_json must not be empty")
    for ref in refs:
        sid = ref.get("source_id")
        detail = ref.get("detail")
        if not sid or not detail:
            errors.append(f"Invalid evidence_ref object: {ref}")
            continue
        if sid in excluded_source_ids:
            errors.append(f"LEAKAGE DETECTED: evidence_refs cites post-cutoff source_id '{sid}'")
        if sid not in retrieved_source_ids:
            errors.append(f"Unsupported citation '{sid}' not found in tool-retrieved records")

    # 6. rationale check
    rationale = (plan.get("rationale") or "").strip()
    if not rationale:
        errors.append("rationale must be non-empty")

    return VerificationReport(
        case_id=request.case_id,
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )

