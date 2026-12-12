"""Strict temporal cutoff engine enforcing as_of evidence visibility rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from data.repository import DatasetRepository


@dataclass(frozen=True)
class ResolvedAdLimit:
    """Resolved spend/capacity constraint for a (scope_id, ad_id) at as_of."""

    scope_id: str
    ad_id: str
    active_limit: Optional[dict[str, Any]]
    future_limits: list[dict[str, Any]]
    all_visible_limits: list[dict[str, Any]]
    excluded_after_cutoff_count: int


def filter_records_by_cutoff(
    records: list[dict[str, Any]],
    as_of: str,
    date_field: str = "reported_on",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition records into (visible_at_cutoff, excluded_after_cutoff)."""
    visible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in records:
        val = row.get(date_field)
        if val is None or val <= as_of:
            visible.append(row)
        else:
            excluded.append(row)
    return visible, excluded


def resolve_latest_outcome_snapshots(
    raw_outcomes: list[dict[str, Any]],
    as_of: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """
    Enforce outcome_reports.reported_on <= as_of and return the latest snapshot
    per (delivery_id, event), plus excluded post-cutoff rows for audit/testing.
    """
    visible, excluded = filter_records_by_cutoff(raw_outcomes, as_of, "reported_on")
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    history: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sorted(visible, key=lambda r: (r["reported_on"], r["report_id"])):
        key = (row["delivery_id"], row["event"])
        history.setdefault(key, []).append(row)
        latest[key] = row

    for key, row in latest.items():
        enriched = dict(row)
        enriched["prior_snapshots"] = history[key][:-1]
        if row["count"] is None:
            enriched["snapshot_status"] = "pending"
        elif row.get("measurement_definition") and "partial" in row["measurement_definition"].lower():
            enriched["snapshot_status"] = "partial_window"
        else:
            enriched["snapshot_status"] = "confirmed"
        latest[key] = enriched
    return latest, excluded


def resolve_latest_secondary_snapshots(
    raw_secondary: list[dict[str, Any]],
    as_of: str,
    metric_name: str | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """
    Enforce secondary_reports.reported_on <= as_of, filter to metric_name when given,
    and pick the latest snapshot per (delivery_id, metric).
    """
    visible, excluded = filter_records_by_cutoff(raw_secondary, as_of, "reported_on")
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    history: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sorted(visible, key=lambda r: (r["reported_on"], r["report_id"])):
        if metric_name is not None and row["metric"] != metric_name:
            continue
        key = (row["delivery_id"], row["metric"])
        history.setdefault(key, []).append(row)
        latest[key] = row

    for key, row in latest.items():
        enriched = dict(row)
        enriched["prior_snapshots"] = history[key][:-1]
        if row["numerator"] is None:
            enriched["snapshot_status"] = "pending"
        elif row["denominator"] == 0:
            enriched["snapshot_status"] = "unavailable"
        else:
            enriched["snapshot_status"] = "confirmed"
        latest[key] = enriched
    return latest, excluded


def resolve_ad_limits_at_cutoff(
    raw_limits: list[dict[str, Any]],
    as_of: str,
    decision_deadline: str | None = None,
) -> tuple[dict[tuple[str, str], ResolvedAdLimit], list[dict[str, Any]]]:
    """
    Enforce ad_limits.reported_on <= as_of and separate active limits
    (effective_on <= as_of) from future-scheduled limits (effective_on > as_of).
    """
    visible, excluded = filter_records_by_cutoff(raw_limits, as_of, "reported_on")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in visible:
        grouped.setdefault((row["scope_id"], row["ad_id"]), []).append(row)

    resolved: dict[tuple[str, str], ResolvedAdLimit] = {}
    excluded_by_pair: dict[tuple[str, str], int] = {}
    for row in excluded:
        pair = (row["scope_id"], row["ad_id"])
        excluded_by_pair[pair] = excluded_by_pair.get(pair, 0) + 1

    for pair, rows in grouped.items():
        ordered = sorted(rows, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
        active_rows = [r for r in ordered if r["effective_on"] <= as_of]
        future_rows = []
        for r in ordered:
            if r["effective_on"] > as_of:
                item = dict(r)
                item["effective_before_or_on_deadline"] = (
                    decision_deadline is not None and r["effective_on"] <= decision_deadline
                )
                future_rows.append(item)
        active = dict(active_rows[-1]) if active_rows else None
        if active is not None:
            active["superseded_limits"] = active_rows[:-1]
        resolved[pair] = ResolvedAdLimit(
            scope_id=pair[0],
            ad_id=pair[1],
            active_limit=active,
            future_limits=future_rows,
            all_visible_limits=ordered,
            excluded_after_cutoff_count=excluded_by_pair.get(pair, 0),
        )
    return resolved, excluded


class CutoffEngine:
    """Retrieves complete, leakage-free evidence packets for a case as of request.as_of."""

    def __init__(self, repo: DatasetRepository) -> None:
        self.repo = repo

    def get_visible_deliveries(
        self, scope_ids: list[str], as_of: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return deliveries with delivery_date <= as_of."""
        raw = self.repo.get_deliveries_for_scopes(scope_ids)
        return filter_records_by_cutoff(raw, as_of, "delivery_date")

    def get_visible_ab_tests(
        self, delivery_ids: list[str], as_of: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return ab_tests rows with reported_on <= as_of."""
        raw = self.repo.get_raw_ab_tests(delivery_ids)
        return filter_records_by_cutoff(raw, as_of, "reported_on")

    def get_visible_video_segments(
        self, delivery_ids: list[str], as_of: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return video_segment_metrics rows with reported_on <= as_of."""
        raw = self.repo.get_raw_video_segment_metrics(delivery_ids)
        return filter_records_by_cutoff(raw, as_of, "reported_on")

