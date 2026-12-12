"""Constrained budget allocation optimizer honoring eligibility, caps, and limits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from scipy.optimize import Bounds, LinearConstraint, milp
import numpy as np

from agent.constraint_extractor import ExtractedConstraints, PendingWorstCaseOverride, VariantEconomicsOverride
from data.cutoff_engine import ResolvedAdLimit
from data.metrics import (
    evaluate_pending_worst_case,
    project_reservation_block,
)
from data.repository import MarketingRequest


@dataclass(frozen=True)
class CandidatePlacement:
    """Candidate (ad_id, scope_id) evaluated for constrained budget allocation."""

    ad_id: str
    scope_id: str
    scope_eligible: bool
    scope_cap_usd: Optional[float]
    ad_cap_usd: Optional[float]
    remaining_capacity: Optional[int]
    effective_cap_usd: float
    primary_value: Optional[float | int]
    primary_status: str
    secondary_value: Optional[float]
    secondary_status: str
    secondary_meets_limit: Optional[bool]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    score_per_dollar: float
    is_eligible_for_funding: bool
    ineligible_reason: Optional[str] = None
    projection: Optional[dict[str, Any]] = None
    reservation_price_usd: Optional[float] = None
    is_indivisible_block: bool = False
    pending_worst_case: Optional[dict[str, Any]] = None


def _find_override(
    overrides: list[Any], ad_id: str, scope_id: str
) -> Optional[Any]:
    exact = [o for o in overrides if o.ad_id == ad_id and o.scope_id == scope_id]
    if exact:
        return exact[0]
    by_ad = [o for o in overrides if o.ad_id == ad_id and o.scope_id is None]
    return by_ad[0] if by_ad else None


def evaluate_candidates(
    request: MarketingRequest,
    scopes: list[dict[str, Any]],
    ad_scope_metrics: list[dict[str, Any]],
    resolved_limits: dict[tuple[str, str], ResolvedAdLimit],
    constraints: ExtractedConstraints,
    blocked_pairs: set[tuple[str, str]] | None = None,
) -> list[CandidatePlacement]:
    """Determine funding eligibility, effective spend cap, and objective score per dollar."""
    scope_map = {s["scope_id"]: s for s in scopes}
    blocked = blocked_pairs or set()
    candidates: list[CandidatePlacement] = []

    for m in ad_scope_metrics:
        ad_id = m["ad_id"]
        scope_id = m["scope_id"]
        sc = scope_map.get(scope_id)
        if sc is None:
            continue

        scope_elig = bool(sc["eligible"] == 1)
        scope_cap = float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else None
        lim = resolved_limits.get((scope_id, ad_id))
        active_lim = lim.active_limit if lim else None
        ad_cap = (
            float(active_lim["max_spend_usd"])
            if active_lim and active_lim.get("max_spend_usd") is not None
            else None
        )
        rem_cap = (
            int(active_lim["remaining_capacity"])
            if active_lim and active_lim.get("remaining_capacity") is not None
            else None
        )

        primary = m["primary"]
        secondary = m["secondary"]
        override: Optional[VariantEconomicsOverride] = _find_override(constraints.variant_economics, ad_id, scope_id)
        pw_override: Optional[PendingWorstCaseOverride] = _find_override(
            constraints.pending_worst_case_overrides, ad_id, scope_id
        )

        reasons: list[str] = []
        if not scope_elig:
            reasons.append("scope_ineligible")
        if (ad_id, scope_id) in blocked:
            reasons.append("blocked_by_creative_or_market_rule")
        if scope_cap is not None and scope_cap <= 0:
            reasons.append("scope_cap_zero")
        if ad_cap is not None and ad_cap <= 0:
            reasons.append("ad_limit_zero")
        if rem_cap is not None and rem_cap <= 0:
            reasons.append("remaining_capacity_zero")

        pending_wc: Optional[dict[str, Any]] = None
        if secondary.status == "confirmed":
            if secondary.meets_limit is not True:
                reasons.append("secondary_limit_failed")
        elif secondary.status == "pending" and pw_override is not None:
            pending_wc = evaluate_pending_worst_case(
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                cohort_denominator=pw_override.cohort_denominator,
                adjudicated_count=pw_override.adjudicated_count,
                adjudicated_positive_count=pw_override.adjudicated_positive_count,
                unresolved_count=pw_override.unresolved_count,
                db_denominator=secondary.denominator,
                authorized_by_request=pw_override.authorized_by_request,
            )
            if not pending_wc["consistent"] or not pending_wc["meets_worst_case"]:
                reasons.append(f"secondary_pending_{pending_wc['reason']}")
        else:
            reasons.append(f"secondary_{secondary.status}")

        if primary.status not in ("confirmed", "projected") or primary.value is None:
            reasons.append(f"primary_{primary.status}")

        # Calculate effective upper spend bound
        caps = [request.budget_usd]
        if scope_cap is not None:
            caps.append(scope_cap)
        if ad_cap is not None:
            caps.append(ad_cap)
        if ad_cap is None and rem_cap is not None and m["qualifying_outcomes"] and m["qualifying_outcomes"] > 0:
            cpo_est = m["spend_usd"] / m["qualifying_outcomes"]
            caps.append(round(cpo_est * rem_cap, 2))
        eff_cap = max(0.0, min(caps))

        if eff_cap <= 0 and not reasons:
            reasons.append("effective_cap_zero")

        # Determine objective efficiency score per dollar and optional indivisible block projection
        score = 0.0
        projection: Optional[dict[str, Any]] = None
        res_price: Optional[float] = None
        is_indiv = bool(
            override and (override.is_indivisible_block or override.is_full_budget_alternative)
        )

        if is_indiv:
            res_price = (
                float(override.reservation_price_usd)
                if override and override.reservation_price_usd is not None
                else (ad_cap if ad_cap is not None else float(request.budget_usd))
            )
            unit_val = (
                override.outcome_value_usd
                if override and override.outcome_value_usd is not None
                else request.outcome_value_usd
            )
            inc_val = (
                override.incentive_cost_usd
                if override and override.incentive_cost_usd is not None
                else (request.incentive_cost_usd or 0.0)
            )
            floor_req = bool(override and override.floor_projected_outcomes)
            if res_price <= 0 or res_price > eff_cap + 1e-9:
                reasons.append("indivisible_block_exceeds_capacity")
            else:
                projection = project_reservation_block(
                    historical_spend_usd=m["spend_usd"],
                    historical_outcomes=m["qualifying_outcomes"],
                    reservation_price_usd=res_price,
                    objective=request.objective,
                    outcome_value_usd=float(unit_val) if unit_val is not None else None,
                    incentive_cost_usd=float(inc_val),
                    floor_outcomes=floor_req,
                )
                if projection.get("status") != "projected":
                    reasons.append("projection_unavailable")
                elif request.objective == "net_value":
                    net_v = projection.get("projected_net_value_usd")
                    if net_v is None or net_v <= 0:
                        reasons.append("non_positive_projected_net_value")
                    else:
                        score = float(net_v) / res_price
                elif request.objective == "max_confirmed_outcomes":
                    proj_out = projection.get("projected_outcomes")
                    if proj_out is None or proj_out <= 0:
                        reasons.append("non_positive_projected_outcomes")
                    else:
                        score = float(proj_out) / res_price
                elif request.objective == "cost_per_outcome":
                    proj_cpo = projection.get("projected_cost_per_outcome_usd")
                    if proj_cpo is None or proj_cpo <= 0:
                        reasons.append("invalid_projected_cost_per_outcome")
                    else:
                        score = 1.0 / float(proj_cpo)

        if projection is None and not is_indiv and primary.value is not None:
            if request.objective == "cost_per_outcome":
                if float(primary.value) <= 0:
                    reasons.append("invalid_cost_per_outcome")
                else:
                    # Maximize outcomes per dollar (1 / CPO)
                    score = 1.0 / float(primary.value)
            elif request.objective == "max_confirmed_outcomes":
                if m["spend_usd"] > 0 and m["qualifying_outcomes"]:
                    score = float(m["qualifying_outcomes"]) / float(m["spend_usd"])
                else:
                    score = float(primary.value)
            elif request.objective == "net_value":
                if float(primary.value) <= 0 or m["spend_usd"] <= 0:
                    reasons.append("non_positive_net_value")
                else:
                    score = float(primary.value) / float(m["spend_usd"])

        is_elig = len(reasons) == 0 and score > 0.0 and eff_cap > 0.0
        candidates.append(
            CandidatePlacement(
                ad_id=ad_id,
                scope_id=scope_id,
                scope_eligible=scope_elig,
                scope_cap_usd=scope_cap,
                ad_cap_usd=ad_cap,
                remaining_capacity=rem_cap,
                effective_cap_usd=round(eff_cap, 2),
                primary_value=primary.value,
                primary_status=primary.status,
                secondary_value=secondary.value,
                secondary_status=secondary.status,
                secondary_meets_limit=secondary.meets_limit,
                spend_usd=m["spend_usd"],
                qualifying_outcomes=m["qualifying_outcomes"],
                score_per_dollar=score,
                is_eligible_for_funding=is_elig,
                ineligible_reason=",".join(reasons) if reasons else None,
                projection=projection,
                reservation_price_usd=res_price,
                is_indivisible_block=is_indiv,
                pending_worst_case=pending_wc,
            )
        )
    return candidates


def _indivisible_selection_score(cand: CandidatePlacement, objective: str) -> float:
    """Return total block objective value to maximize when selecting whole blocks."""
    price = float(cand.reservation_price_usd or cand.effective_cap_usd)
    proj = cand.projection or {}
    if objective == "net_value":
        val = proj.get("projected_net_value_usd")
        return float(val) if val is not None else float(cand.score_per_dollar * price)
    if objective == "max_confirmed_outcomes":
        val = proj.get("projected_outcomes")
        return float(val) if val is not None else float(cand.score_per_dollar * price)
    # cost_per_outcome: minimize projected CPO (= maximize 1 / projected_cpo for single selection,
    # or expected outcomes per dollar * price in multi-block selection)
    return float(cand.score_per_dollar * price)


def optimize_allocations(
    request: MarketingRequest,
    candidates: list[CandidatePlacement],
    mutually_exclusive_reservations: bool = False,
) -> dict[str, Any]:
    """
    Solve the constrained budget allocation problem:
    - Sum(allocations) <= request.budget_usd
    - Sum(allocations in scope_id) <= scope.max_spend_usd (when present)
    - Allocation(ad_id, scope_id) <= effective_cap_usd
    - Indivisible booking blocks are selected strictly in full or rejected (never partial).
    - Mutually exclusive alternatives allow at most one complete block across all objectives.
    - Never allocates to candidates that fail secondary limit or lack settled evidence.
    """
    budget = float(request.budget_usd)
    eligible = [c for c in candidates if c.is_eligible_for_funding]

    if budget <= 0 or not eligible:
        return {
            "allocations": [],
            "unallocated_budget_usd": _clean_number(budget),
            "selected_candidates": [],
        }

    # Mode 1: At-most-one mutually exclusive complete-block alternatives across ALL 3 objectives
    has_indiv = any(c.is_indivisible_block for c in eligible)
    if mutually_exclusive_reservations:
        pool = [c for c in eligible if c.is_indivisible_block] if has_indiv else eligible
        feasible = [
            c
            for c in pool
            if (c.reservation_price_usd or c.effective_cap_usd) <= min(budget, c.effective_cap_usd) + 1e-9
        ]
        if not feasible:
            return {
                "allocations": [],
                "unallocated_budget_usd": _clean_number(budget),
                "selected_candidates": [],
            }
        # Compare complete feasible blocks strictly according to the actual client objective
        ordered_feas = sorted(feasible, key=lambda c: (c.ad_id, c.scope_id))
        if request.objective == "cost_per_outcome":
            best = max(
                ordered_feas,
                key=lambda c: (
                    round(c.score_per_dollar, 8),  # highest 1 / projected_cpo => lowest expected CPO
                    round(_indivisible_selection_score(c, request.objective), 6),
                    -(c.reservation_price_usd or c.effective_cap_usd),
                ),
            )
        else:
            best = max(
                ordered_feas,
                key=lambda c: (
                    round(_indivisible_selection_score(c, request.objective), 6),
                    round(c.score_per_dollar, 8),
                    -(c.reservation_price_usd or c.effective_cap_usd),
                ),
            )
        amt = _clean_number(best.reservation_price_usd or best.effective_cap_usd)
        unalloc = _clean_number(round(budget - float(amt), 2))
        return {
            "allocations": [
                {
                    "ad_variant_id": best.ad_id,
                    "scope": {"scope_id": best.scope_id},
                    "allocation_usd": amt,
                }
            ],
            "unallocated_budget_usd": unalloc,
            "selected_candidates": [best],
        }

    # Mode 2: Mixed/binary MILP supporting non-exclusive indivisible whole blocks (0/1) and continuous placements
    ordered = sorted(eligible, key=lambda c: (-c.score_per_dollar, c.ad_id, c.scope_id))
    n = len(ordered)
    unit_prices = np.array(
        [
            float(cand.reservation_price_usd or cand.effective_cap_usd)
            if cand.is_indivisible_block
            else 1.0
            for cand in ordered
        ],
        dtype=float,
    )
    var_ubs = np.array(
        [
            (1.0 if (cand.reservation_price_usd or cand.effective_cap_usd) <= min(budget, cand.effective_cap_usd) + 1e-9 else 0.0)
            if cand.is_indivisible_block
            else float(cand.effective_cap_usd)
            for cand in ordered
        ],
        dtype=float,
    )

    obj_coeffs = []
    for i, cand in enumerate(ordered):
        if cand.is_indivisible_block:
            val = _indivisible_selection_score(cand, request.objective)
            obj_coeffs.append(-(val + (n - i) * 1e-9))
        else:
            obj_coeffs.append(-(cand.score_per_dollar + (n - i) * 1e-9))
    c_vec = np.array(obj_coeffs, dtype=float)

    rows_A = [unit_prices.copy()]
    ub_list = [budget]

    scope_caps: dict[str, float] = {}
    for cand in ordered:
        if cand.scope_cap_usd is not None:
            scope_caps[cand.scope_id] = cand.scope_cap_usd
    for sid, scap in scope_caps.items():
        row = np.array(
            [unit_prices[idx] if cand.scope_id == sid else 0.0 for idx, cand in enumerate(ordered)],
            dtype=float,
        )
        rows_A.append(row)
        ub_list.append(scap)

    A = np.vstack(rows_A)
    lb = np.full(len(ub_list), -np.inf)
    ub = np.array(ub_list, dtype=float)
    var_bounds = Bounds(lb=np.zeros(n), ub=var_ubs)

    all_whole = _is_whole(budget) and all(_is_whole(c.effective_cap_usd) for c in ordered) and all(
        _is_whole(v) for v in scope_caps.values()
    )
    integrality = np.array(
        [1 if (cand.is_indivisible_block or all_whole) else 0 for cand in ordered],
        dtype=int,
    )

    res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=var_bounds,
        constraints=LinearConstraint(A, lb, ub),
    )

    if not res.success:
        raise RuntimeError(f"Allocation MILP failed for {request.case_id}: {res.message}")

    allocs: list[dict[str, Any]] = []
    selected: list[CandidatePlacement] = []
    total_allocated = 0.0
    for idx, (cand, val) in enumerate(zip(ordered, res.x)):
        if cand.is_indivisible_block:
            if float(val) < 0.5:
                continue
            amt_float = round(float(unit_prices[idx]), 2)
        else:
            amt_float = round(float(val), 2)
        if amt_float > 1e-6:
            cleaned = _clean_number(amt_float)
            allocs.append(
                {
                    "ad_variant_id": cand.ad_id,
                    "scope": {"scope_id": cand.scope_id},
                    "allocation_usd": cleaned,
                }
            )
            selected.append(cand)
            total_allocated += float(cleaned)

    unallocated = _clean_number(round(budget - total_allocated, 2))
    return {
        "allocations": allocs,
        "unallocated_budget_usd": unallocated,
        "selected_candidates": selected,
    }


def _is_whole(x: float) -> bool:
    return abs(x - round(x)) < 1e-9


def _clean_number(x: float) -> int | float:
    r = round(float(x), 2)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r

