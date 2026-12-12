"""Deterministic mathematical engine for primary/secondary metrics, pooling, and projections."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from data.repository import MarketingRequest


@dataclass
class MetricResult:
    """Computed primary or secondary metric with status and raw counts."""

    name: str
    value: Optional[float | int]
    unit: str
    status: str  # confirmed | pending | unavailable | partial_window | projected
    operator: Optional[str] = None
    limit: Optional[float] = None
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_primary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
        }

    def to_secondary_dict(self, include_counts: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": self.limit,
            "meets_limit": self.meets_limit,
        }
        if include_counts and self.numerator is not None and self.denominator is not None:
            out["numerator"] = self.numerator
            out["denominator"] = self.denominator
        return out


def evaluate_limit(
    value: Optional[float], operator: str, limit_pct: float
) -> Optional[bool]:
    """Evaluate <= or >= secondary threshold; returns None when value is missing."""
    if value is None:
        return None
    if operator == "<=":
        return value <= limit_pct + 1e-9
    if operator == ">=":
        return value >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary operator: '{operator}'")


def compute_rate_pct(
    numerator: Optional[int], denominator: Optional[int], decimals: int = 2
) -> Optional[float]:
    """Compute percentage rate from pooled counts; returns None if unsettled or 0 denom."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return round((numerator / denominator) * 100.0, decimals)


def wilson_interval_pct(
    numerator: int, denominator: int, z: float = 1.96, decimals: int = 2
) -> Optional[tuple[float, float]]:
    """95% Wilson score confidence interval (in %) for binomial rates."""
    if denominator <= 0 or numerator < 0 or numerator > denominator:
        return None
    p = numerator / denominator
    denom = 1.0 + (z * z) / denominator
    center = (p + (z * z) / (2.0 * denominator)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * denominator)) / denominator)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return round(low, decimals), round(high, decimals)


def max_failures_within_limit(denominator: int, operator: str, limit_pct: float) -> Optional[int]:
    """Compute tolerance boundary count for <= (max failures) or >= (min successes)."""
    if denominator <= 0:
        return None
    if operator == "<=":
        return int(math.floor((limit_pct / 100.0) * denominator + 1e-9))
    if operator == ">=":
        return int(math.ceil((limit_pct / 100.0) * denominator - 1e-9))
    raise ValueError(f"Unsupported operator: {operator}")


def compute_cost_per_outcome(
    spend_usd: float, outcomes: Optional[int], decimals: int = 2
) -> Optional[float]:
    """Compute cost per qualifying outcome; returns None for pending or zero outcomes."""
    if outcomes is None or outcomes <= 0:
        return None
    return round(spend_usd / outcomes, decimals)


def compute_net_value(
    spend_usd: float,
    outcomes: Optional[int],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float] = 0.0,
    decimals: int = 2,
) -> Optional[float]:
    """Compute net contribution: outcomes * (unit_value - incentive) - spend_usd."""
    if outcomes is None or outcome_value_usd is None:
        return None
    inc = incentive_cost_usd or 0.0
    return round(outcomes * (outcome_value_usd - inc) - spend_usd, decimals)


def project_reservation_block(
    *,
    historical_spend_usd: float,
    historical_outcomes: Optional[int],
    reservation_price_usd: float,
    objective: str,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: float = 0.0,
    floor_outcomes: bool = False,
) -> dict[str, Any]:
    """
    Project outcomes and objective value for a fixed-price indivisible reservation block
    across cost_per_outcome, max_confirmed_outcomes, and net_value.
    Applies floor rounding only when floor_outcomes=True.
    """
    if historical_spend_usd <= 0 or historical_outcomes is None or reservation_price_usd <= 0:
        return {
            "reservation_price_usd": reservation_price_usd,
            "projected_outcomes": None,
            "projected_net_value_usd": None,
            "projected_cost_per_outcome_usd": None,
            "objective_value": None,
            "status": "unavailable",
        }
    raw_proj = reservation_price_usd * (historical_outcomes / historical_spend_usd)
    proj_outcomes: int | float = math.floor(raw_proj + 1e-9) if floor_outcomes else round(raw_proj, 4)

    out: dict[str, Any] = {
        "reservation_price_usd": round(reservation_price_usd, 2),
        "raw_projected_outcomes": round(raw_proj, 4),
        "projected_outcomes": proj_outcomes,
        "floor_applied": floor_outcomes,
        "status": "projected",
    }
    if objective == "net_value":
        if outcome_value_usd is None:
            out["status"] = "unavailable"
            out["projected_net_value_usd"] = None
            out["objective_value"] = None
            return out
        net_unit_val = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
        net_val = round(proj_outcomes * net_unit_val - reservation_price_usd, 2)
        out["net_unit_value_usd"] = round(net_unit_val, 2)
        out["projected_net_value_usd"] = net_val
        out["objective_value"] = net_val
    elif objective == "max_confirmed_outcomes":
        out["projected_net_value_usd"] = None
        out["objective_value"] = proj_outcomes
    elif objective == "cost_per_outcome":
        if proj_outcomes <= 0:
            out["status"] = "unavailable"
            out["projected_cost_per_outcome_usd"] = None
            out["objective_value"] = None
        else:
            proj_cpo = round(reservation_price_usd / proj_outcomes, 4)
            out["projected_cost_per_outcome_usd"] = round(proj_cpo, 2)
            out["objective_value"] = proj_cpo
    else:
        raise ValueError(f"Unsupported objective for block projection: '{objective}'")
    return out


def project_full_budget_reservation(
    historical_spend_usd: float,
    historical_outcomes: Optional[int],
    reservation_price_usd: float,
    outcome_value_usd: float,
    incentive_cost_usd: float = 0.0,
    floor_outcomes: bool = True,
) -> dict[str, Any]:
    """
    Project outcomes and net contribution for a full-budget reservation option:
    projected_outcomes = floor(reservation_price * (historical_outcomes / historical_spend))
    net_value = projected_outcomes * (outcome_value_usd - incentive_cost_usd) - reservation_price
    """
    return project_reservation_block(
        historical_spend_usd=historical_spend_usd,
        historical_outcomes=historical_outcomes,
        reservation_price_usd=reservation_price_usd,
        objective="net_value",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        floor_outcomes=floor_outcomes,
    )


def evaluate_pending_worst_case(
    *,
    operator: str,
    limit_pct: float,
    cohort_denominator: int,
    adjudicated_count: int,
    adjudicated_positive_count: int,
    unresolved_count: int,
    db_denominator: Optional[int] = None,
    authorized_by_request: bool = False,
) -> dict[str, Any]:
    """
    Conservatively evaluate an explicitly authorized pending secondary cohort:
    - <= (failure-rate metric): unresolved count treated as failures in worst case;
      0 extra failures in best case.
    - >= (success/share metric): unresolved count treated as failures (0 extra successes) in
      worst case; all unresolved as successes in best case.
    Returns conservative_eligible=False whenever unauthorized or counts are inconsistent.
    """
    base = {
        "authorized_by_request": bool(authorized_by_request),
        "operator": operator,
        "limit_pct": float(limit_pct),
        "cohort_denominator": cohort_denominator,
        "adjudicated_count": adjudicated_count,
        "adjudicated_positive_count": adjudicated_positive_count,
        "unresolved_count": unresolved_count,
        "best_case_pct": None,
        "worst_case_pct": None,
        "meets_worst_case": False,
        "max_additional_failures_tolerated": None,
        "consistent": False,
        "reason": "",
    }
    if not authorized_by_request:
        base["reason"] = "pending_worst_case_not_authorized_by_request"
        return base
    if (
        cohort_denominator <= 0
        or adjudicated_count < 0
        or unresolved_count < 0
        or adjudicated_positive_count < 0
        or adjudicated_positive_count > adjudicated_count
        or (adjudicated_count + unresolved_count) != cohort_denominator
    ):
        base["reason"] = "inconsistent_cohort_counts"
        return base
    if db_denominator is not None and int(db_denominator) != cohort_denominator:
        base["reason"] = "cohort_denominator_mismatch_with_db"
        return base

    if operator == "<=":
        best_pct = compute_rate_pct(adjudicated_positive_count, cohort_denominator)
        worst_pct = compute_rate_pct(adjudicated_positive_count + unresolved_count, cohort_denominator)
        meets = bool(evaluate_limit(worst_pct, "<=", limit_pct))
        max_total = max_failures_within_limit(cohort_denominator, "<=", limit_pct)
        max_add = (max_total - adjudicated_positive_count) if max_total is not None else None
    elif operator == ">=":
        # Conservative lower bound treats all unresolved observations as failures (0 successes added)
        worst_pct = compute_rate_pct(adjudicated_positive_count, cohort_denominator)
        best_pct = compute_rate_pct(adjudicated_positive_count + unresolved_count, cohort_denominator)
        meets = bool(evaluate_limit(worst_pct, ">=", limit_pct))
        min_req = max_failures_within_limit(cohort_denominator, ">=", limit_pct)
        # Max unresolved failures tolerable = (adjudicated_successes + unresolved - min_req_successes) = max_add_failures
        max_add = (
            (adjudicated_positive_count + unresolved_count - min_req)
            if min_req is not None
            else None
        )
    else:
        base["reason"] = f"unsupported_operator_{operator}"
        return base

    base.update(
        {
            "best_case_pct": best_pct,
            "worst_case_pct": worst_pct,
            "meets_worst_case": meets,
            "max_additional_failures_tolerated": max_add,
            "consistent": True,
            "reason": "worst_case_within_limit" if meets else "worst_case_exceeds_limit",
        }
    )
    return base


def _aggregate_outcome_status(statuses: list[str], outcomes: Optional[int], objective: str) -> str:
    if not statuses:
        return "unavailable"
    if any(s == "pending" for s in statuses):
        return "pending"
    if any(s == "unavailable" for s in statuses):
        return "unavailable"
    if any(s == "partial_window" for s in statuses):
        return "partial_window"
    if objective == "cost_per_outcome" and (outcomes is None or outcomes <= 0):
        return "unavailable"
    return "confirmed"


def compute_ad_scope_metrics(
    request: MarketingRequest,
    ad_id: str,
    scope_id: str,
    deliveries: list[dict[str, Any]],
    outcome_snapshots: dict[tuple[str, str], dict[str, Any]],
    secondary_snapshots: dict[tuple[str, str], dict[str, Any]],
    variant_value_override: Optional[float] = None,
    variant_incentive_override: Optional[float] = None,
) -> dict[str, Any]:
    """
    Pool delivery, outcome, and secondary metric counts across all deliveries
    for a given (ad_id, scope_id) pair. Never averages percentages.
    """
    spend_usd = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
    impressions = sum(int(d["impressions"]) for d in deliveries)
    clicks = sum(int(d["clicks"]) for d in deliveries)
    interactions = sum(int(d["interactions"]) for d in deliveries if d["interactions"] is not None)
    video_starts = sum(int(d["video_starts"]) for d in deliveries if d["video_starts"] is not None)

    outcome_statuses: list[str] = []
    outcome_counts: list[int] = []
    outcome_report_ids: list[str] = []
    funnel_totals: dict[str, Optional[int]] = {}
    funnel_details: dict[str, dict[str, Any]] = {}
    measurement_defs: list[str] = []

    for d in deliveries:
        did = d["delivery_id"]
        # Collect primary outcome for request.success_event
        key = (did, request.success_event)
        snap = outcome_snapshots.get(key)
        if snap is None:
            outcome_statuses.append("unavailable")
        else:
            outcome_report_ids.append(snap["report_id"])
            outcome_statuses.append(snap["snapshot_status"])
            if snap["count"] is not None:
                outcome_counts.append(int(snap["count"]))
            if snap.get("measurement_definition"):
                measurement_defs.append(snap["measurement_definition"])

        # Collect funnel events attached to this delivery
        for (o_did, o_ev), o_snap in outcome_snapshots.items():
            if o_did == did and o_snap["stage"] == "funnel":
                if o_snap["count"] is None:
                    funnel_totals[o_ev] = None
                elif o_ev not in funnel_totals or funnel_totals[o_ev] is not None:
                    funnel_totals[o_ev] = (funnel_totals.get(o_ev) or 0) + int(o_snap["count"])
                funnel_details[o_ev] = {
                    "report_id": o_snap["report_id"],
                    "status": o_snap["snapshot_status"],
                    "measurement_definition": o_snap.get("measurement_definition"),
                }
                if o_snap.get("measurement_definition"):
                    measurement_defs.append(o_snap["measurement_definition"])

    has_unsettled_outcome = any(s in ("pending", "unavailable") for s in outcome_statuses) or not deliveries
    qualifying_outcomes: Optional[int] = None if has_unsettled_outcome else sum(outcome_counts)

    unit_value = (
        variant_value_override if variant_value_override is not None else request.outcome_value_usd
    )
    incentive_cost = (
        variant_incentive_override
        if variant_incentive_override is not None
        else (request.incentive_cost_usd or 0.0)
    )

    primary_status = _aggregate_outcome_status(outcome_statuses, qualifying_outcomes, request.objective)
    if request.objective == "cost_per_outcome":
        primary_val = (
            compute_cost_per_outcome(spend_usd, qualifying_outcomes)
            if primary_status in ("confirmed", "partial_window")
            else None
        )
        primary_unit = "USD"
    elif request.objective == "max_confirmed_outcomes":
        primary_val = qualifying_outcomes
        primary_unit = "count"
    elif request.objective == "net_value":
        primary_val = compute_net_value(spend_usd, qualifying_outcomes, unit_value, incentive_cost)
        if primary_val is None and primary_status == "confirmed":
            primary_status = "unavailable"
        primary_unit = "USD"
    else:
        raise ValueError(f"Unsupported objective: {request.objective}")

    primary_metric = MetricResult(
        name=request.objective,
        value=primary_val,
        unit=primary_unit,
        status=primary_status,
    )

    # Secondary metric pooling (must match request.secondary_metric)
    sec_statuses: list[str] = []
    sec_nums: list[int] = []
    sec_dens: list[int] = []
    sec_report_ids: list[str] = []
    sec_settles_on: list[str] = []

    for d in deliveries:
        did = d["delivery_id"]
        s_snap = secondary_snapshots.get((did, request.secondary_metric))
        if s_snap is None:
            sec_statuses.append("unavailable")
            continue
        sec_report_ids.append(s_snap["report_id"])
        sec_statuses.append(s_snap["snapshot_status"])
        if s_snap.get("settles_on"):
            sec_settles_on.append(s_snap["settles_on"])
        if s_snap["numerator"] is not None:
            sec_nums.append(int(s_snap["numerator"]))
        if s_snap["denominator"] is not None:
            sec_dens.append(int(s_snap["denominator"]))

    if not deliveries or any(s == "unavailable" for s in sec_statuses):
        sec_status = "unavailable"
        sec_num, sec_den, sec_val = None, None, None
    elif any(s == "pending" for s in sec_statuses):
        sec_status = "pending"
        sec_num = None
        sec_den = sum(sec_dens) if sec_dens else None
        sec_val = None
    else:
        sec_num = sum(sec_nums)
        sec_den = sum(sec_dens)
        sec_val = compute_rate_pct(sec_num, sec_den)
        sec_status = "confirmed" if sec_val is not None else "unavailable"

    meets = evaluate_limit(sec_val, request.secondary_operator, request.secondary_limit_pct)
    secondary_metric = MetricResult(
        name=request.secondary_metric,
        value=sec_val,
        unit="percent",
        status=sec_status,
        operator=request.secondary_operator,
        limit=request.secondary_limit_pct,
        meets_limit=meets,
        numerator=sec_num,
        denominator=sec_den,
    )

    return {
        "ad_id": ad_id,
        "scope_id": scope_id,
        "delivery_ids": [d["delivery_id"] for d in deliveries],
        "delivery_dates": sorted({d["delivery_date"] for d in deliveries}),
        "spend_usd": spend_usd,
        "impressions": impressions,
        "clicks": clicks,
        "ctr_pct": compute_rate_pct(clicks, impressions),
        "interactions": interactions,
        "video_starts": video_starts,
        "qualifying_outcomes": qualifying_outcomes,
        "funnel_events": funnel_totals,
        "funnel_details": funnel_details,
        "measurement_definitions": measurement_defs,
        "primary": primary_metric,
        "secondary": secondary_metric,
        "secondary_settles_on": sorted(set(sec_settles_on)),
        "outcome_report_ids": outcome_report_ids,
        "secondary_report_ids": sec_report_ids,
        "tolerance_threshold_count": (
            max_failures_within_limit(sec_den, request.secondary_operator, request.secondary_limit_pct)
            if sec_den is not None
            else None
        ),
        "secondary_wilson_95_pct": (
            wilson_interval_pct(sec_num, sec_den)
            if sec_num is not None and sec_den is not None and sec_den > 0
            else None
        ),
    }


def compute_video_segment_metrics(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich video_segment_metrics rows with formatted timestamps and CTA rates per 100 playbacks."""
    def _fmt_ms(ms: int) -> str:
        total_s = ms / 1000.0
        mins = int(total_s // 60)
        secs = total_s - mins * 60
        if ms % 1000 == 0:
            return f"{mins:02d}:{int(secs):02d}"
        return f"{mins:02d}:{secs:04.1f}"

    enriched = []
    for seg in sorted(segments, key=lambda r: (r["delivery_id"], r["segment_start_ms"])):
        starts = int(seg["playbacks_at_start"])
        ends = int(seg["playbacks_at_end"])
        ctas = seg.get("cta_clicks")
        cta_rate_100 = round((ctas / starts) * 100.0, 2) if (ctas is not None and starts > 0) else None
        retention_pct = round((ends / starts) * 100.0, 2) if starts > 0 else None
        item = dict(seg)
        item["timestamp_range"] = f"{_fmt_ms(int(seg['segment_start_ms']))}–{_fmt_ms(int(seg['segment_end_ms']))}"
        item["cta_clicks_per_100_playbacks"] = cta_rate_100
        item["segment_retention_pct"] = retention_pct
        enriched.append(item)
    return enriched
