"""Automated P0 and P1 tests for data loading, cutoff leakage, and mathematical engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR  # noqa: E402
from data.cutoff_engine import (  # noqa: E402
    CutoffEngine,
    resolve_ad_limits_at_cutoff,
    resolve_latest_outcome_snapshots,
    resolve_latest_secondary_snapshots,
)
from data.metrics import (  # noqa: E402
    compute_ad_scope_metrics,
    compute_cost_per_outcome,
    compute_net_value,
    compute_rate_pct,
    compute_video_segment_metrics,
    evaluate_limit,
    max_failures_within_limit,
    project_full_budget_reservation,
)
from data.repository import DatasetRepository, MarketingRequest, split_media_paths  # noqa: E402


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


def test_split_media_paths_resolves_all_disk_assets(repo: DatasetRepository) -> None:
    ads = repo.db.query("ads", "SELECT * FROM ads")
    assert len(ads) == 221
    resolved = set()
    for row in ads:
        paths = split_media_paths(row["media_path"])
        for rel in paths:
            full = DATASET_DIR / rel
            assert full.exists(), f"Broken media reference in {row['ad_id']}: {rel}"
            resolved.add(full.resolve())
    disk_files = {p.resolve() for p in (DATASET_DIR / "media").rglob("*") if p.is_file()}
    assert resolved == disk_files


def test_all_requests_and_briefs_load(repo: DatasetRepository) -> None:
    scored = repo.load_requests("scored")
    sample = repo.load_requests("sample")
    assert len(scored) == 500
    assert len(sample) == 37
    assert len({r.case_id for r in scored} & {r.case_id for r in sample}) == 0
    for req in scored + sample:
        brief = repo.get_campaign_brief(req.campaign_id)
        assert brief.campaign_id == req.campaign_id
        scopes = repo.get_case_scopes(req.case_id)
        assert len(scopes) >= 1


def test_no_post_cutoff_leakage_across_all_cases(repo: DatasetRepository) -> None:
    cutoff = CutoffEngine(repo)
    all_reqs = repo.load_requests("scored") + repo.load_requests("sample")
    total_excluded_out = 0
    total_excluded_sec = 0
    total_excluded_lim = 0

    for req in all_reqs:
        scopes = repo.get_case_scopes(req.case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        delivs, ex_delivs = cutoff.get_visible_deliveries(scope_ids, req.as_of)
        assert ex_delivs == []
        deliv_ids = [d["delivery_id"] for d in delivs]

        out_snaps, ex_out = resolve_latest_outcome_snapshots(
            repo.get_raw_outcome_reports(deliv_ids), req.as_of
        )
        total_excluded_out += len(ex_out)
        for snap in out_snaps.values():
            assert snap["reported_on"] <= req.as_of

        sec_snaps, ex_sec = resolve_latest_secondary_snapshots(
            repo.get_raw_secondary_reports(deliv_ids), req.as_of, req.secondary_metric
        )
        total_excluded_sec += len(ex_sec)
        for snap in sec_snaps.values():
            assert snap["reported_on"] <= req.as_of
            assert snap["metric"] == req.secondary_metric

        limits, ex_lim = resolve_ad_limits_at_cutoff(
            repo.get_raw_ad_limits(scope_ids), req.as_of, req.decision_deadline
        )
        total_excluded_lim += len(ex_lim)
        for lim in limits.values():
            if lim.active_limit is not None:
                assert lim.active_limit["reported_on"] <= req.as_of
                assert lim.active_limit["effective_on"] <= req.as_of
            for fut in lim.future_limits:
                assert fut["reported_on"] <= req.as_of
                assert fut["effective_on"] > req.as_of

    # Confirm the dataset actually exercises exclusions (prevents vacuous test)
    assert total_excluded_out == 54
    assert total_excluded_sec == 71
    assert total_excluded_lim == 116


def test_latest_snapshot_selection_and_pending_not_zero() -> None:
    raw_outcomes = [
        {
            "report_id": "r1",
            "delivery_id": "d1",
            "event": "order",
            "stage": "outcome",
            "count": None,
            "reported_on": "2026-06-01",
            "settles_on": "2026-06-05",
            "measurement_definition": None,
        },
        {
            "report_id": "r2",
            "delivery_id": "d1",
            "event": "order",
            "stage": "outcome",
            "count": 15,
            "reported_on": "2026-06-05",
            "settles_on": None,
            "measurement_definition": None,
        },
        {
            "report_id": "r3",
            "delivery_id": "d1",
            "event": "order",
            "stage": "outcome",
            "count": 12,
            "reported_on": "2026-06-10",
            "settles_on": None,
            "measurement_definition": "Return reconciliation",
        },
    ]
    snaps_03, ex_03 = resolve_latest_outcome_snapshots(raw_outcomes, "2026-06-03")
    assert snaps_03[("d1", "order")]["count"] is None
    assert snaps_03[("d1", "order")]["snapshot_status"] == "pending"
    assert len(ex_03) == 2

    snaps_06, ex_06 = resolve_latest_outcome_snapshots(raw_outcomes, "2026-06-06")
    assert snaps_06[("d1", "order")]["count"] == 15
    assert snaps_06[("d1", "order")]["snapshot_status"] == "confirmed"
    assert len(ex_06) == 1


def test_secondary_metric_pooling_and_operators() -> None:
    # Never average percentages: 1/10 (10%) + 0/90 (0%) = 1/100 (1.0%), NOT 5.0%!
    req = MarketingRequest(
        case_id="c_test",
        campaign_id="campaign_01",
        question="test",
        as_of="2026-06-10",
        decision_deadline="2026-06-12",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="ev",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="verify_share",
        secondary_operator=">=",
        secondary_limit_pct=94.0,
    )
    deliveries = [
        {
            "delivery_id": "d1",
            "scope_id": "s1",
            "delivery_date": "2026-06-01",
            "impressions": 1000,
            "clicks": 50,
            "interactions": None,
            "video_starts": None,
            "spend_usd": 40.0,
            "ad_id": "a1",
        },
        {
            "delivery_id": "d2",
            "scope_id": "s1",
            "delivery_date": "2026-06-02",
            "impressions": 1000,
            "clicks": 50,
            "interactions": None,
            "video_starts": None,
            "spend_usd": 60.0,
            "ad_id": "a1",
        },
    ]
    out_snaps = {
        ("d1", "ev"): {
            "report_id": "o1",
            "delivery_id": "d1",
            "event": "ev",
            "stage": "outcome",
            "count": 10,
            "reported_on": "2026-06-05",
            "settles_on": None,
            "measurement_definition": None,
            "snapshot_status": "confirmed",
        },
        ("d2", "ev"): {
            "report_id": "o2",
            "delivery_id": "d2",
            "event": "ev",
            "stage": "outcome",
            "count": 15,
            "reported_on": "2026-06-05",
            "settles_on": None,
            "measurement_definition": None,
            "snapshot_status": "confirmed",
        },
    }
    sec_snaps = {
        ("d1", "verify_share"): {
            "report_id": "s1",
            "delivery_id": "d1",
            "metric": "verify_share",
            "numerator": 8,
            "denominator": 10,
            "window_days": 3,
            "reported_on": "2026-06-05",
            "settles_on": None,
            "snapshot_status": "confirmed",
        },
        ("d2", "verify_share"): {
            "report_id": "s2",
            "delivery_id": "d2",
            "metric": "verify_share",
            "numerator": 39,
            "denominator": 40,
            "window_days": 3,
            "reported_on": "2026-06-05",
            "settles_on": None,
            "snapshot_status": "confirmed",
        },
    }
    res = compute_ad_scope_metrics(req, "a1", "s1", deliveries, out_snaps, sec_snaps)
    assert res["primary"].value == 4.0  # 100 / 25
    assert res["secondary"].numerator == 47
    assert res["secondary"].denominator == 50
    assert res["secondary"].value == 94.0  # NOT (80 + 97.5)/2 = 88.75!
    assert res["secondary"].meets_limit is True  # 94.0 >= 94.0


def test_zero_outcomes_and_projections() -> None:
    assert compute_cost_per_outcome(50.0, 0) is None
    assert compute_cost_per_outcome(50.0, None) is None
    assert compute_net_value(50.0, 10, 26.0, 0.55) == 204.5
    proj = project_full_budget_reservation(
        historical_spend_usd=50.0,
        historical_outcomes=17,
        reservation_price_usd=135.0,
        outcome_value_usd=26.0,
        incentive_cost_usd=0.55,
        floor_outcomes=True,
    )
    # 135 * (17/50) = 45.9 -> floor = 45; 45 * 25.45 - 135 = 1010.25
    assert proj["projected_outcomes"] == 45
    assert proj["projected_net_value_usd"] == 1010.25
    assert evaluate_limit(None, "<=", 8.0) is None
    assert compute_rate_pct(0, 0) is None
    assert max_failures_within_limit(23, "<=", 6.0) == 1


def test_video_segment_formatting() -> None:
    segs = [
        {
            "segment_report_id": "vs1",
            "delivery_id": "d1",
            "segment_start_ms": 4000,
            "segment_end_ms": 7800,
            "playbacks_at_start": 549,
            "playbacks_at_end": 410,
            "cta_clicks": 29,
            "reported_on": "2026-06-10",
        }
    ]
    enriched = compute_video_segment_metrics(segs)
    assert enriched[0]["timestamp_range"] == "00:04–00:07.8"
    assert enriched[0]["cta_clicks_per_100_playbacks"] == 5.28

