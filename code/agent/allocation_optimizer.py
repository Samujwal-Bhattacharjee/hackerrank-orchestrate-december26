"""Constrained budget allocation optimizer honoring eligibility, caps, and limits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from scipy.optimize import Bounds, LinearConstraint, milp
import numpy as np

from agent.constraint_extractor import ExtractedConstraints, VariantEconomicsOverride
from data.cutoff_engine import ResolvedAdLimit
from data.metrics import project_full_budget_reservation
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


def _find_override(
    overrides: list[VariantEconomicsOverride], ad_id: str, scope_id: str
) -> Optional[VariantEconomicsOverride]:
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
        override = _find_override(constraints.variant_economics, ad_id, scope_id)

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
        if secondary.status != "confirmed":
            reasons.append(f"secondary_{secondary.status}")
        elif secondary.meets_limit is not True:
            reasons.append("secondary_limit_failed")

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

        # Determine objective efficiency score per dollar
        score = 0.0
        projection: Optional[dict[str, Any]] = None
        res_price: Optional[float] = None

        if (
            request.objective == "net_value"
            and override
            and override.is_full_budget_alternative
            and override.reservation_price_usd
        ):
            unit_val = (
                override.outcome_value_usd
                if override.outcome_value_usd is not None
                else request.outcome_value_usd
            )
            if unit_val is not None and unit_val > 0:
                res_price = float(override.reservation_price_usd)
                inc_val = (
                    override.incentive_cost_usd
                    if override.incentive_cost_usd is not None
                    else (request.incentive_cost_usd or 0.0)
                )
                projection = project_full_budget_reservation(
                    historical_spend_usd=m["spend_usd"],
                    historical_outcomes=m["qualifying_outcomes"],
                    reservation_price_usd=res_price,
                    outcome_value_usd=float(unit_val),
                    incentive_cost_usd=inc_val,
                    floor_outcomes=override.floor_projected_outcomes,
                )
                net_v = projection.get("projected_net_value_usd")
                if net_v is None or net_v <= 0:
                    reasons.append("non_positive_projected_net_value")
                else:
                    score = float(net_v) / res_price
        if projection is None and primary.value is not None:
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
            )
        )
    return candidates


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
    - Optional mutually exclusive full-budget reservation choice (at most 1 winner)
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

    # Mode 1: Mutually exclusive full-budget reservation bookings (net_value full-budget alternatives only)
    if request.objective == "net_value" and (
        mutually_exclusive_reservations or any(c.reservation_price_usd is not None for c in eligible)
    ):
        feasible = [
            c
            for c in eligible
            if (c.reservation_price_usd or c.effective_cap_usd) <= budget + 1e-9
        ]
        if not feasible:
            return {
                "allocations": [],
                "unallocated_budget_usd": _clean_number(budget),
                "selected_candidates": [],
            }
        # Pick the single option with highest total projected net value (tie-break by lower cost, ad_id)
        best = max(
            feasible,
            key=lambda c: (
                (c.projection or {}).get("projected_net_value_usd")
                or (c.score_per_dollar * (c.reservation_price_usd or c.effective_cap_usd)),
                -(c.reservation_price_usd or c.effective_cap_usd),
                c.ad_id,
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

    # Mode 2: Continuous/integer MILP maximizing objective value per USD subject to budget & scope caps
    # Order candidates deterministically so tie-breaks prefer lower ad_id, scope_id
    ordered = sorted(eligible, key=lambda c: (-c.score_per_dollar, c.ad_id, c.scope_id))
    n = len(ordered)
    # Objective: maximize sum(score_i * x_i) -> minimize -score_i * x_i
    # Add tiny deterministic tie-breaker per index so identical scores pick lowest (ad_id, scope_id)
    c_vec = np.array([-(cand.score_per_dollar + (n - i) * 1e-9) for i, cand in enumerate(ordered)])

    rows_A = []
    ub_list = []

    # Global budget constraint
    rows_A.append(np.ones(n))
    ub_list.append(budget)

    # Per-scope cap constraints (handles multiple eligible ads competing within the same scope)
    scope_caps: dict[str, float] = {}
    for cand in ordered:
        if cand.scope_cap_usd is not None:
            scope_caps[cand.scope_id] = cand.scope_cap_usd
    for sid, scap in scope_caps.items():
        row = np.array([1.0 if cand.scope_id == sid else 0.0 for cand in ordered])
        rows_A.append(row)
        ub_list.append(scap)

    A = np.vstack(rows_A)
    lb = np.full(len(ub_list), -np.inf)
    ub = np.array(ub_list, dtype=float)
    var_bounds = Bounds(lb=np.zeros(n), ub=np.array([cand.effective_cap_usd for cand in ordered]))

    # Prefer integer USD allocations when all caps & budget are whole numbers (matches sample_output.csv)
    all_whole = _is_whole(budget) and all(_is_whole(c.effective_cap_usd) for c in ordered) and all(
        _is_whole(v) for v in scope_caps.values()
    )
    integrality = np.ones(n) if all_whole else np.zeros(n)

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
    for cand, val in zip(ordered, res.x):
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

