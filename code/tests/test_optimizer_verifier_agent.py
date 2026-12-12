"""Automated P0/P1 tests for multimodal media, optimizer, verifier, and bounded agent loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.allocation_optimizer import evaluate_candidates, optimize_allocations  # noqa: E402
from agent.constraint_extractor import (  # noqa: E402
    CropRestriction,
    ExtractedConstraints,
    PendingWorstCaseOverride,
    ProposedTestSpec,
    VariantEconomicsOverride,
    compute_test_feasibility,
    parse_indivisible_reservations,
    parse_worst_case_pending_authorization,
    reconcile_extracted_constraints,
)
from agent.planner import AgentSynthesisOutput, CampaignAgentPlanner, ComparisonItem, EvidenceRefItem  # noqa: E402
from agent.reasoning import LLMClient, UsageTracker  # noqa: E402
from agent.verifier import verify_case_plan  # noqa: E402
from config import DATASET_DIR, ModelConfig  # noqa: E402
from data.cutoff_engine import resolve_ad_limits_at_cutoff, resolve_latest_outcome_snapshots, resolve_latest_secondary_snapshots  # noqa: E402
from data.metrics import compute_ad_scope_metrics, evaluate_pending_worst_case  # noqa: E402
from data.repository import DatasetRepository, MarketingRequest  # noqa: E402
from main import main as cli_main  # noqa: E402
from multimodal.media_cache import MediaCache  # noqa: E402
from multimodal.media_inspector import (  # noqa: E402
    MediaInspector,
    encode_image_bytes,
    extract_technical_metadata,
    extract_video_keyframes,
    normalize_crop_top_pct,
)


def test_real_media_crop_and_video_keyframe_extraction(tmp_path: Path) -> None:
    # Verify actual image crop (top 76%) and ffmpeg video keyframe extraction
    img_path = DATASET_DIR / "media/amul/nashik-scooping-parlour-1931441694681199.jpg"
    meta_img = extract_technical_metadata(img_path)
    assert meta_img["kind"] == "image"
    assert (meta_img["width"], meta_img["height"]) == (480, 600)

    cropped_bytes, mime = encode_image_bytes(img_path, crop_top_pct=76.0)
    assert mime == "image/jpeg"
    assert len(cropped_bytes) > 500
    from PIL import Image
    import io

    with Image.open(io.BytesIO(cropped_bytes)) as im:
        assert im.size == (480, 456)  # round(600 * 0.76) = 456

    vid_path = DATASET_DIR / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
    meta_vid = extract_technical_metadata(vid_path)
    assert meta_vid["kind"] == "video"
    assert meta_vid["duration_s"] > 9.5
    frames = extract_video_keyframes(vid_path, meta_vid["duration_s"], [3.2, 4.5], max_frames=4)
    assert len(frames) >= 2
    assert all(len(f[1]) > 500 for f in frames)


def test_optimizer_rejects_cheaper_ad_failing_secondary_limit() -> None:
    req = MarketingRequest(
        case_id="c_opt",
        campaign_id="campaign_03",
        question="test",
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
        budget_usd=180.0,
        objective="cost_per_outcome",
        success_event="order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="uninstall",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    scopes = [
        {"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0},
    ]
    # ad_cheap has $6 CPO but 12% uninstall (FAILS <=10%); ad_safe has $9 CPO and 4% (PASSES)
    deliveries_cheap = [{"delivery_id": "d1", "scope_id": "s1", "delivery_date": "2026-05-26", "impressions": 1000, "clicks": 50, "interactions": None, "video_starts": None, "spend_usd": 72.0, "ad_id": "ad_cheap"}]
    deliveries_safe = [{"delivery_id": "d2", "scope_id": "s1", "delivery_date": "2026-05-26", "impressions": 1000, "clicks": 40, "interactions": None, "video_starts": None, "spend_usd": 72.0, "ad_id": "ad_safe"}]
    out_snaps = {
        ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 12, "reported_on": "2026-05-29", "settles_on": None, "measurement_definition": None, "snapshot_status": "confirmed"},
        ("d2", "order"): {"report_id": "o2", "delivery_id": "d2", "event": "order", "stage": "outcome", "count": 8, "reported_on": "2026-05-29", "settles_on": None, "measurement_definition": None, "snapshot_status": "confirmed"},
    }
    sec_snaps = {
        ("d1", "uninstall"): {"report_id": "sr1", "delivery_id": "d1", "metric": "uninstall", "numerator": 3, "denominator": 25, "window_days": 7, "reported_on": "2026-06-03", "settles_on": None, "snapshot_status": "confirmed"},
        ("d2", "uninstall"): {"report_id": "sr2", "delivery_id": "d2", "metric": "uninstall", "numerator": 1, "denominator": 25, "window_days": 7, "reported_on": "2026-06-03", "settles_on": None, "measurement_definition": None, "snapshot_status": "confirmed"},
    }
    raw_limits = [
        {"limit_id": "l1", "scope_id": "s1", "ad_id": "ad_safe", "max_spend_usd": 55.0, "remaining_capacity": 12, "effective_on": "2026-06-05", "reported_on": "2026-06-05", "reason": "cleared"},
    ]
    res_lim, _ = resolve_ad_limits_at_cutoff(raw_limits, req.as_of, req.decision_deadline)
    metrics = [
        compute_ad_scope_metrics(req, "ad_cheap", "s1", deliveries_cheap, out_snaps, sec_snaps),
        compute_ad_scope_metrics(req, "ad_safe", "s1", deliveries_safe, out_snaps, sec_snaps),
    ]
    cands = evaluate_candidates(req, scopes, metrics, res_lim, ExtractedConstraints())
    opt = optimize_allocations(req, cands)
    assert opt["allocations"] == [
        {"ad_variant_id": "ad_safe", "scope": {"scope_id": "s1"}, "allocation_usd": 55}
    ]
    # Must NOT exhaust the remaining $125 on ad_cheap!
    assert opt["unallocated_budget_usd"] == 125


def test_optimizer_mutually_exclusive_reservation_and_test_timing() -> None:
    req = MarketingRequest(
        case_id="c_res",
        campaign_id="campaign_22",
        question="mutually exclusive reservation",
        as_of="2026-07-24",
        decision_deadline="2026-07-26",
        budget_usd=135.0,
        objective="net_value",
        success_event="drink",
        outcome_value_usd=None,
        incentive_cost_usd=0.55,
        secondary_metric="cancel",
        secondary_operator="<=",
        secondary_limit_pct=8.0,
    )
    scopes = [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 135.0}]
    d1 = [{"delivery_id": "d1", "scope_id": "s1", "delivery_date": "2026-07-10", "impressions": 1000, "clicks": 50, "interactions": None, "video_starts": None, "spend_usd": 50.0, "ad_id": "a1"}]
    d2 = [{"delivery_id": "d2", "scope_id": "s1", "delivery_date": "2026-07-10", "impressions": 1000, "clicks": 50, "interactions": None, "video_starts": None, "spend_usd": 50.0, "ad_id": "a2"}]
    out_snaps = {
        ("d1", "drink"): {"report_id": "o1", "delivery_id": "d1", "event": "drink", "stage": "outcome", "count": 17, "reported_on": "2026-07-15", "settles_on": None, "measurement_definition": None, "snapshot_status": "confirmed"},
        ("d2", "drink"): {"report_id": "o2", "delivery_id": "d2", "event": "drink", "stage": "outcome", "count": 10, "reported_on": "2026-07-15", "settles_on": None, "measurement_definition": None, "snapshot_status": "confirmed"},
    }
    sec_snaps = {
        ("d1", "cancel"): {"report_id": "sr1", "delivery_id": "d1", "metric": "cancel", "numerator": 1, "denominator": 20, "window_days": 3, "reported_on": "2026-07-15", "settles_on": None, "snapshot_status": "confirmed"},
        ("d2", "cancel"): {"report_id": "sr2", "delivery_id": "d2", "metric": "cancel", "numerator": 1, "denominator": 20, "window_days": 3, "reported_on": "2026-07-15", "settles_on": None, "snapshot_status": "confirmed"},
    }
    constraints = ExtractedConstraints(
        mutually_exclusive_reservations=True,
        variant_economics=[
            VariantEconomicsOverride(ad_id="a1", outcome_value_usd=10.0, incentive_cost_usd=0.55, reservation_price_usd=135.0, is_full_budget_alternative=True, floor_projected_outcomes=True),
            VariantEconomicsOverride(ad_id="a2", outcome_value_usd=10.0, incentive_cost_usd=0.55, reservation_price_usd=135.0, is_full_budget_alternative=True, floor_projected_outcomes=True),
        ],
    )
    metrics = [
        compute_ad_scope_metrics(req, "a1", "s1", d1, out_snaps, sec_snaps, 10.0, 0.55),
        compute_ad_scope_metrics(req, "a2", "s1", d2, out_snaps, sec_snaps, 10.0, 0.55),
    ]
    cands = evaluate_candidates(req, scopes, metrics, {}, constraints)
    opt = optimize_allocations(req, cands, mutually_exclusive_reservations=True)
    assert len(opt["allocations"]) == 1
    assert opt["allocations"][0]["ad_variant_id"] == "a1"
    assert opt["unallocated_budget_usd"] == 0

    feas = compute_test_feasibility(
        ProposedTestSpec(
            test_requested=True,
            arm_media_cost_usd=22.0,
            num_arms=2,
            setup_fee_usd=6.0,
            target_sample_per_arm=19,
            available_per_arm=24,
            daily_cap_per_arm=21,
            start_date="2026-12-10",
            review_days=2,
            result_deadline="2026-12-13",
        ),
        available_for_test_usd=60.0,
    )
    # delivery_days = ceil(19/21)=1, review=2 => 2026-12-10 + 3d = 2026-12-13 <= 2026-12-13
    assert feas["estimated_cost_usd"] == 50.0
    assert feas["fits_budget"] is True
    assert feas["expected_result_date"] == "2026-12-13"
    assert feas["fits_deadline"] is True


def test_cost_per_outcome_ignores_spurious_mutually_exclusive_flag() -> None:
    req = MarketingRequest(
        case_id="c_cpo",
        campaign_id="campaign_30",
        question="Book up to cap",
        as_of="2026-11-22",
        decision_deadline="2026-11-25",
        budget_usd=150.0,
        objective="cost_per_outcome",
        success_event="wf",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="fail_rate",
        secondary_operator="<=",
        secondary_limit_pct=6.0,
    )
    scopes = [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 150.0}]
    d1 = [{"delivery_id": "d1", "scope_id": "s1", "delivery_date": "2026-11-10", "impressions": 1000, "clicks": 50, "interactions": None, "video_starts": None, "spend_usd": 80.0, "ad_id": "ad_139"}]
    out_snaps = {("d1", "wf"): {"report_id": "o1", "delivery_id": "d1", "event": "wf", "stage": "outcome", "count": 19, "reported_on": "2026-11-15", "settles_on": None, "measurement_definition": None, "snapshot_status": "confirmed"}}
    sec_snaps = {("d1", "fail_rate"): {"report_id": "sr1", "delivery_id": "d1", "metric": "fail_rate", "numerator": 1, "denominator": 20, "window_days": 3, "reported_on": "2026-11-15", "settles_on": None, "snapshot_status": "confirmed"}}
    res_lim, _ = resolve_ad_limits_at_cutoff(
        [{"limit_id": "l1", "scope_id": "s1", "ad_id": "ad_139", "max_spend_usd": 120.0, "remaining_capacity": None, "effective_on": "2026-11-20", "reported_on": "2026-11-20", "reason": "Signed cap"}],
        req.as_of,
        req.decision_deadline,
    )
    spurious = ExtractedConstraints(
        mutually_exclusive_reservations=True,
        variant_economics=[VariantEconomicsOverride(ad_id="ad_139", scope_id="s1", reservation_price_usd=120.0, is_full_budget_alternative=True)],
    )
    metrics = [compute_ad_scope_metrics(req, "ad_139", "s1", d1, out_snaps, sec_snaps)]
    cands = evaluate_candidates(req, scopes, metrics, res_lim, spurious)
    opt = optimize_allocations(req, cands, mutually_exclusive_reservations=True)
    assert opt["allocations"] == [{"ad_variant_id": "ad_139", "scope": {"scope_id": "s1"}, "allocation_usd": 120}]
    assert opt["unallocated_budget_usd"] == 30


def test_verifier_catches_leakage_and_budget_errors() -> None:
    req = MarketingRequest(
        case_id="c_ver",
        campaign_id="campaign_01",
        question="test",
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="ev",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="sec",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    plan = {
        "case_id": "c_ver",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": "s1"}, "allocation_usd": 60}]),
        "unallocated_budget_usd": 50,  # Wrong: 60 + 50 != 100
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": json.dumps([
            {
                "status": "analyzed",
                "comparison_id": "comparison_fake_123",
                "arms": ["a1", "a2"],
                "varied": ["x"],
                "held_fixed": ["y"],
                "finding": "fake",
            }
        ]),
        "evidence_refs_json": json.dumps([{"source_id": "outcome-report_999", "detail": "future leak"}]),
        "rationale": "test",
    }
    rep = verify_case_plan(
        request=req,
        plan=plan,
        candidates=[],
        retrieved_source_ids={"c_ver"},
        excluded_source_ids={"outcome-report_999"},
        scopes=[{"scope_id": "s1", "eligible": 0, "max_spend_usd": 50.0}],
    )
    assert not rep.passed
    assert any("LEAKAGE DETECTED" in e for e in rep.errors)
    assert any("Budget mismatch" in e for e in rep.errors)
    assert any("ineligible scope" in e for e in rep.errors)
    assert any("Fabricated or unretrieved comparison_id" in e for e in rep.errors)


def test_verifier_catches_contradictory_rationale_missing_test_and_bad_arms() -> None:
    from agent.allocation_optimizer import CandidatePlacement

    req = MarketingRequest(
        case_id="c_qual",
        campaign_id="campaign_30",
        question="Book eligible variant and write a testable copy sentence.",
        as_of="2026-11-22",
        decision_deadline="2026-11-25",
        budget_usd=171.0,
        objective="cost_per_outcome",
        success_event="wf",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="verify_rate",
        secondary_operator=">=",
        secondary_limit_pct=94.0,
    )
    cand = CandidatePlacement(
        ad_id="ad_139",
        scope_id="s1",
        scope_eligible=True,
        scope_cap_usd=171.0,
        ad_cap_usd=65.0,
        remaining_capacity=None,
        effective_cap_usd=65.0,
        primary_value=4.0,
        primary_status="confirmed",
        secondary_value=94.0,
        secondary_status="confirmed",
        secondary_meets_limit=True,
        spend_usd=80.0,
        qualifying_outcomes=20,
        score_per_dollar=0.25,
        is_eligible_for_funding=True,
    )
    # Case A: Contradictory rationale claiming full budget $171 unallocated + ad_139 fails threshold
    bad_rat_plan = {
        "case_id": "c_qual",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_139", "scope": {"scope_id": "s1"}, "allocation_usd": 65}]),
        "unallocated_budget_usd": 106,
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "c_qual", "detail": "request"}]),
        "rationale": "Under strict rules, ad_139 fails the quality threshold, leaving the total campaign budget of USD 171.0 unallocated.",
    }
    rep_a = verify_case_plan(
        request=req,
        plan=bad_rat_plan,
        candidates=[cand],
        retrieved_source_ids={"c_qual"},
        excluded_source_ids=set(),
        scopes=[{"scope_id": "s1", "eligible": 1, "max_spend_usd": 171.0}],
        delivered_ad_ids={"ad_139", "ad_142"},
        proposed_test_requested=True,
        creative_edit_requested=True,
    )
    assert not rep_a.passed
    assert any("Rationale claims full budget $171" in e for e in rep_a.errors)
    assert any("Rationale claims funded ad 'ad_139' fails" in e for e in rep_a.errors)
    assert any("must include a status='proposed' comparison" in e for e in rep_a.errors)
    assert any("creative_recommendations_json must include" in e for e in rep_a.errors)

    # Case B: Proposed test arms citing undelivered archive ad_140 or bare ad IDs
    bad_arms_plan = {
        "case_id": "c_qual",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_139", "scope": {"scope_id": "s1"}, "allocation_usd": 65}]),
        "unallocated_budget_usd": 106,
        "decision_metrics_json": "[]",
        "creative_recommendations_json": json.dumps([{"ad_variant_id": "ad_139", "element": "copy", "proposed_change": "Clarify check."}]),
        "comparisons_json": json.dumps([
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["ad_139", "ad_140"],
                "varied": ["copy"],
                "held_fixed": ["audience"],
                "decision_rule": "Switch if verified rate >= 94% and lower CPO.",
            }
        ]),
        "evidence_refs_json": json.dumps([{"source_id": "c_qual", "detail": "request"}]),
        "rationale": "Allocated $65 to ad_139 (94.0% >= 94.0%), leaving $106 unallocated.",
    }
    rep_b = verify_case_plan(
        request=req,
        plan=bad_arms_plan,
        candidates=[cand],
        retrieved_source_ids={"c_qual"},
        excluded_source_ids=set(),
        scopes=[{"scope_id": "s1", "eligible": 1, "max_spend_usd": 171.0}],
        delivered_ad_ids={"ad_139", "ad_142"},
        proposed_test_requested=True,
        creative_edit_requested=True,
    )
    assert not rep_b.passed
    assert any("references undelivered ad(s) ['ad_140']" in e for e in rep_b.errors)
    assert any("bare ad IDs" in e for e in rep_b.errors)


def test_verifier_rejects_borrowed_sibling_copy_and_unsolicited_proposed_tests() -> None:
    from agent.allocation_optimizer import CandidatePlacement

    req = MarketingRequest(
        case_id="c_ground",
        campaign_id="campaign_29",
        question="Reserve the supported spend and calculate the rate if one project fails.",
        as_of="2026-10-21",
        decision_deadline="2026-10-24",
        budget_usd=188.0,
        objective="cost_per_outcome",
        success_event="rev",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="fail_rate",
        secondary_operator="<=",
        secondary_limit_pct=16.0,
    )
    cand = CandidatePlacement(
        ad_id="ad_137",
        scope_id="s1",
        scope_eligible=True,
        scope_cap_usd=81.0,
        ad_cap_usd=None,
        remaining_capacity=None,
        effective_cap_usd=81.0,
        primary_value=4.0,
        primary_status="confirmed",
        secondary_value=6.0,
        secondary_status="confirmed",
        secondary_meets_limit=True,
        spend_usd=80.0,
        qualifying_outcomes=20,
        score_per_dollar=0.25,
        is_eligible_for_funding=True,
    )
    ads_by_id = {
        "ad_136": {
            "ad_id": "ad_136",
            "ad_source": "campaign",
            "ad_copy": "Try Cursor on the starter repository. Check that the assigned change passes the exercise tests before submitting your first review.",
        },
        "ad_137": {
            "ad_id": "ad_137",
            "ad_source": "campaign",
            "ad_copy": "Run one prompt across multiple models. Pick the best output, then ship. Review demos, not diffs.",
        },
    }

    # 1. Borrowed copy from sibling ad_136 attributed to ad_137 + unsolicited proposed test
    bad_plan = {
        "case_id": "c_ground",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_137", "scope": {"scope_id": "s1"}, "allocation_usd": 81}]),
        "unallocated_budget_usd": 107,
        "decision_metrics_json": "[]",
        "creative_recommendations_json": json.dumps([
            {
                "ad_variant_id": "ad_137",
                "element": "ad_copy",
                "proposed_change": "Run starter tests before submitting.",
                "reference": "Try Cursor on the starter repository. Check that the assigned change passes the exercise tests before submitting your first review.",
                "source_id": "ad_137",
            }
        ]),
        "comparisons_json": json.dumps([
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["Current ad_137 copy", "ad_137 with enhanced copy"],
                "varied": ["copy"],
                "held_fixed": ["audience"],
                "decision_rule": "Switch if better.",
            }
        ]),
        "evidence_refs_json": json.dumps([{"source_id": "c_ground", "detail": "request"}]),
        "rationale": "Allocated $81 to ad_137, leaving $107 unallocated.",
    }
    rep = verify_case_plan(
        request=req,
        plan=bad_plan,
        candidates=[cand],
        retrieved_source_ids={"c_ground", "ad_137"},
        excluded_source_ids=set(),
        scopes=[{"scope_id": "s1", "eligible": 1, "max_spend_usd": 81.0}],
        delivered_ad_ids={"ad_136", "ad_137"},
        proposed_test_requested=False,
        creative_edit_requested=False,
        allow_proposed_comparison=False,
        ads_by_id=ads_by_id,
    )
    assert not rep.passed
    assert any("borrows ad_copy from sibling ad 'ad_136'" in e for e in rep.errors)
    assert any("Unsolicited status='proposed' comparison" in e for e in rep.errors)

    # 2. Valid own-copy reference & mandatory proposed test when test_requested=True
    good_plan = {
        "case_id": "c_ground",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_137", "scope": {"scope_id": "s1"}, "allocation_usd": 81}]),
        "unallocated_budget_usd": 107,
        "decision_metrics_json": "[]",
        "creative_recommendations_json": json.dumps([
            {
                "ad_variant_id": "ad_137",
                "element": "ad_copy",
                "proposed_change": "Lead with starter test instruction.",
                "reference": "Review demos, not diffs.",
                "source_id": "ad_137",
            }
        ]),
        "comparisons_json": bad_plan["comparisons_json"],
        "evidence_refs_json": json.dumps([{"source_id": "c_ground", "detail": "request"}]),
        "rationale": "Allocated $81 to ad_137, leaving $107 unallocated.",
    }
    rep_ok = verify_case_plan(
        request=req,
        plan=good_plan,
        candidates=[cand],
        retrieved_source_ids={"c_ground", "ad_137"},
        excluded_source_ids=set(),
        scopes=[{"scope_id": "s1", "eligible": 1, "max_spend_usd": 81.0}],
        delivered_ad_ids={"ad_136", "ad_137"},
        proposed_test_requested=True,
        creative_edit_requested=True,
        allow_proposed_comparison=True,
        ads_by_id=ads_by_id,
    )
    assert rep_ok.passed, rep_ok.errors


class _MockLLMClient(LLMClient):
    """Test double simulating structured outputs, tool calling, and media inspection without live API."""

    def __init__(self) -> None:
        self.config = ModelConfig(
            provider="mock",
            api_key_env="MOCK",
            fast_model="mock-fast",
            strong_model="mock-strong",
            vision_model="mock-vision",
        )
        self.tracker = UsageTracker()
        self.api_key = "mock-key"

    def generate_structured(self, *, case_id: str, purpose: str, system_prompt: str, user_prompt: str, schema: Any, tier: str = "fast") -> Any:
        self.tracker.record(case_id, purpose, "mock", f"mock-{tier}", 100, 40)
        if schema is ExtractedConstraints:
            return ExtractedConstraints(
                complexity_tier="complex",
                needs_creative_inspection=True,
                creative_ad_ids_to_inspect=["ad_13"],
                proposed_test_spec=ProposedTestSpec(test_requested=True),
            )
        raise NotImplementedError(schema)

    def run_tool_loop(self, *, case_id: str, purpose: str, system_prompt: str, user_prompt: str, tool_schemas: Any, tool_executor: Any, final_schema: Any, tier: str = "fast", max_steps: int | None = None) -> tuple[Any, list[dict[str, Any]]]:
        trace = []
        # Exercise real tool execution through CaseToolbelt
        brief = tool_executor("get_campaign_brief", {})
        trace.append({"step": 0, "tool": "get_campaign_brief", "args": {}})
        creative = tool_executor("inspect_creative", {"ad_id": "ad_13"})
        trace.append({"step": 0, "tool": "inspect_creative", "args": {"ad_id": "ad_13"}})
        self.tracker.record(case_id, purpose, "mock", f"mock-{tier}", 500, 150)

        out = AgentSynthesisOutput(
            rationale="Booked eligible cleared variant within secondary limit and left remaining funds unallocated.",
            evidence_refs=[
                EvidenceRefItem(source_id=case_id, detail=f"Brief checked: {brief['campaign_id']}"),
                EvidenceRefItem(source_id="ad_13", detail=f"Creative checked: {creative['media_type']}"),
            ],
            comparisons=[
                ComparisonItem(
                    status="proposed",
                    comparison_id=None,
                    arms=["Current ad_13 opening", "ad_13 opening with phone shot first"],
                    varied=["opening shot"],
                    held_fixed=["copy", "CTA", "audience", "placement"],
                    decision_rule="Switch if cost per outcome improves and 7-day uninstalls stay <= 10%.",
                )
            ],
            creative_recommendations=[],
        )
        return out, trace

    def inspect_visual_media(self, **kwargs: Any) -> dict[str, Any]:
        self.tracker.record(kwargs.get("case_id", "media"), "inspect_creative", "mock", "mock-vision", 200, 80)
        return {
            "visual_summary": "Video showing mobile pickup ordering flow.",
            "on_screen_text": ["Order ahead in the app"],
            "timestamp_scenes": [{"timestamp_range": "00:03–00:04", "scene_summary": "Phone shot", "cta_visible": True}],
            "detected_language": "en",
            "detected_market_signals": [],
            "detected_incentives_or_offers": [],
            "crop_impact_notes": None,
        }


def test_bounded_agent_loop_end_to_end_with_mock_transport(tmp_path: Path) -> None:
    repo = DatasetRepository()
    sample_reqs = repo.load_requests("sample")
    req = sample_reqs[0]  # First sample request (Starbucks)
    mock_llm = _MockLLMClient()
    cache = MediaCache(cache_path=tmp_path / "cache.json")
    inspector = MediaInspector(llm_client=mock_llm, cache=cache)
    planner = CampaignAgentPlanner(repo=repo, llm_client=mock_llm, media_inspector=inspector)

    result = planner.solve_case(req)
    assert result["verification"]["passed"] is True, result["verification"]["errors"]
    row = result["row"]
    assert row["case_id"] == req.case_id
    allocs = json.loads(row["allocations_json"])
    assert len(allocs) >= 1
    assert mock_llm.tracker.summarize(1)["total_calls"] >= 3


def test_evaluator_writes_reports_and_refuses_empty_telemetry(tmp_path: Path) -> None:
    from evaluation.main import evaluate_csv

    empty_usage = tmp_path / "empty_usage.json"
    empty_usage.write_text(json.dumps({"summary": {"total_calls": 0}}), encoding="utf-8")
    # Prepare minimal sample CSV copy from dataset/sample_output.csv
    sample_csv = DATASET_DIR / "sample_output.csv"
    with pytest.raises(RuntimeError, match="Refusing to fabricate"):
        evaluate_csv(
            split="sample",
            csv_path=sample_csv,
            traces_path=tmp_path / "no_traces.jsonl",
            usage_json_path=empty_usage,
            eval_md_path=tmp_path / "eval.md",
            usage_md_path=tmp_path / "usage.md",
        )

    valid_usage = tmp_path / "valid_usage.json"
    valid_usage.write_text(
        json.dumps(
            {
                "summary": {
                    "num_requests": 37,
                    "total_calls": 100,
                    "total_input_tokens": 50000,
                    "total_output_tokens": 12000,
                    "total_cached_tokens": 0,
                    "total_tokens": 62000,
                    "avg_tokens_per_request": 1675.68,
                    "estimated_total_cost_usd": 0.045,
                    "estimated_cost_per_request_usd": 0.001216,
                    "by_model": [
                        {
                            "provider": "gemini",
                            "model": "gemini-2.5-flash",
                            "calls": 100,
                            "input_tokens": 50000,
                            "output_tokens": 12000,
                            "cached_tokens": 0,
                            "total_tokens": 62000,
                            "estimated_cost_usd": 0.045,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    res = evaluate_csv(
        split="sample",
        csv_path=sample_csv,
        traces_path=tmp_path / "no_traces.jsonl",
        usage_json_path=valid_usage,
        eval_md_path=tmp_path / "eval.md",
        usage_md_path=tmp_path / "usage.md",
    )
    assert res["total"] == 37
    assert res["passed"] == 37
    assert (tmp_path / "eval.md").exists()
    assert (tmp_path / "usage.md").exists()


def test_cli_fails_loudly_without_api_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(env_k, raising=False)
    # Prevent reading any local .env during test
    import config as cfg
    monkeypatch.setattr(cfg, "load_env_if_present", lambda: None)
    exit_code = cli_main(["--split", "sample", "--limit", "1"])
    assert exit_code == 2


def test_crop_percentage_normalization_and_validation(tmp_path: Path) -> None:
    assert normalize_crop_top_pct(0.76) == 76.0
    assert normalize_crop_top_pct(0.5) == 50.0
    assert normalize_crop_top_pct(1.0) == 100.0
    assert normalize_crop_top_pct(76.0) == 76.0
    assert normalize_crop_top_pct(None) is None
    for bad in (0.0, -0.1, 100.1, 150.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            normalize_crop_top_pct(bad)

    cr = CropRestriction(ad_id="ad_71", scope_id="scope_191", crop_top_pct=0.76, note="Top 76% crop")
    assert cr.crop_top_pct == 76.0

    img_path = DATASET_DIR / "media/amul/nashik-scooping-parlour-1931441694681199.jpg"
    cropped_bytes, mime = encode_image_bytes(img_path, crop_top_pct=0.76)
    assert mime == "image/jpeg"
    from PIL import Image
    import io

    with Image.open(io.BytesIO(cropped_bytes)) as im:
        assert im.size == (480, 456)  # 76% of 600px, NOT 0.76% (~5px)

    seen_pcts: list[Any] = []

    class _RecordingVisionLLM(_MockLLMClient):
        def inspect_visual_media(self, **kwargs: Any) -> dict[str, Any]:
            seen_pcts.append(kwargs.get("crop_top_pct"))
            return super().inspect_visual_media(**kwargs)

    cache = MediaCache(cache_path=tmp_path / "crop_cache.json")
    insp = MediaInspector(llm_client=_RecordingVisionLLM(), cache=cache)
    res = insp.inspect_ad_media(
        {"ad_id": "ad_71", "ad_copy": "Nashik copy", "cta": "Learn More", "media_paths": ["media/amul/nashik-scooping-parlour-1931441694681199.jpg"]},
        crop_top_pct=0.76,
    )
    assert res["cached"] is False
    assert seen_pcts == [76.0]
    assert any("::crop=76.00::" in k for k in cache._data)


def test_indivisible_reservations_all_objectives_and_at_most_one() -> None:
    scopes = [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 160.0}]
    delivs = [
        {"delivery_id": "d1", "scope_id": "s1", "delivery_date": "2026-03-08", "impressions": 1000, "clicks": 50, "interactions": 60, "video_starts": None, "spend_usd": 1453.08, "ad_id": "ad_a"},
        {"delivery_id": "d2", "scope_id": "s1", "delivery_date": "2026-03-08", "impressions": 1000, "clicks": 60, "interactions": 70, "video_starts": None, "spend_usd": 1453.08, "ad_id": "ad_b"},
    ]
    raw_limits = [
        {"limit_id": "l1", "scope_id": "s1", "ad_id": "ad_a", "max_spend_usd": 150.0, "remaining_capacity": None, "effective_on": "2026-03-25", "reported_on": "2026-03-25", "reason": "Signed indivisible booking for the next flight: $150 total. No partial placement."},
        {"limit_id": "l2", "scope_id": "s1", "ad_id": "ad_b", "max_spend_usd": 71.0, "remaining_capacity": None, "effective_on": "2026-03-25", "reported_on": "2026-03-25", "reason": "Signed indivisible booking for the next flight: $71 total. No partial placement."},
    ]
    res_lim, _ = resolve_ad_limits_at_cutoff(raw_limits, "2026-03-26", "2026-03-29")
    out_snaps = {
        ("d1", "ev"): {"report_id": "o1", "delivery_id": "d1", "event": "ev", "stage": "outcome", "count": 108, "reported_on": "2026-03-18", "snapshot_status": "confirmed"},
        ("d2", "ev"): {"report_id": "o2", "delivery_id": "d2", "event": "ev", "stage": "outcome", "count": 156, "reported_on": "2026-03-18", "snapshot_status": "confirmed"},
    }
    sec_snaps = {
        ("d1", "sec"): {"report_id": "s1", "delivery_id": "d1", "metric": "sec", "numerator": 5, "denominator": 100, "reported_on": "2026-03-18", "snapshot_status": "confirmed"},
        ("d2", "sec"): {"report_id": "s2", "delivery_id": "d2", "metric": "sec", "numerator": 5, "denominator": 100, "reported_on": "2026-03-18", "snapshot_status": "confirmed"},
    }

    # 1) max_confirmed_outcomes (at most one + floor):
    # ad_a @ $150 -> floor(150/1453.08 * 108) = 11 > ad_b @ $71 -> floor(71/1453.08 * 156) = 7
    req_mco = MarketingRequest(
        case_id="c_mco", campaign_id="c",
        question="Book at most one complete block at its signed amount. No partial blocks. Round the projected count down to a whole outcome.",
        as_of="2026-03-26", decision_deadline="2026-03-29", budget_usd=160.0,
        objective="max_confirmed_outcomes", success_event="ev", outcome_value_usd=None, incentive_cost_usd=None,
        secondary_metric="sec", secondary_operator="<=", secondary_limit_pct=10.0,
    )
    cons_mco = reconcile_extracted_constraints(ExtractedConstraints(), request=req_mco, resolved_limits=res_lim)
    assert cons_mco.mutually_exclusive_reservations is True
    metrics_mco = [compute_ad_scope_metrics(req_mco, aid, "s1", [d], out_snaps, sec_snaps) for aid, d in [("ad_a", delivs[0]), ("ad_b", delivs[1])]]
    cands_mco = evaluate_candidates(req_mco, scopes, metrics_mco, res_lim, cons_mco)
    opt_mco = optimize_allocations(req_mco, cands_mco, mutually_exclusive_reservations=cons_mco.mutually_exclusive_reservations)
    assert opt_mco["allocations"] == [{"ad_variant_id": "ad_a", "scope": {"scope_id": "s1"}, "allocation_usd": 150}]
    assert opt_mco["unallocated_budget_usd"] == 10

    # 2) net_value (at most one + incentives + floor):
    req_nv = MarketingRequest(
        case_id="c_nv", campaign_id="c",
        question="Use at most one block. Round down to a whole outcome.",
        as_of="2026-03-26", decision_deadline="2026-03-29", budget_usd=160.0,
        objective="net_value", success_event="ev", outcome_value_usd=25.0, incentive_cost_usd=1.0,
        secondary_metric="sec", secondary_operator="<=", secondary_limit_pct=10.0,
    )
    # ad_a net = 11 * 24 - 150 = 114; ad_b net = 7 * 24 - 71 = 97 -> ad_a ($150) wins
    cons_nv = reconcile_extracted_constraints(ExtractedConstraints(), request=req_nv, resolved_limits=res_lim)
    metrics_nv = [compute_ad_scope_metrics(req_nv, aid, "s1", [d], out_snaps, sec_snaps) for aid, d in [("ad_a", delivs[0]), ("ad_b", delivs[1])]]
    cands_nv = evaluate_candidates(req_nv, scopes, metrics_nv, res_lim, cons_nv)
    opt_nv = optimize_allocations(req_nv, cands_nv, mutually_exclusive_reservations=True)
    assert opt_nv["allocations"] == [{"ad_variant_id": "ad_a", "scope": {"scope_id": "s1"}, "allocation_usd": 150}]

    # 3) cost_per_outcome (at most one complete block): ad_b @ $71 / 7.6224 ~= $9.31 < ad_a @ $150 / 11.1487 ~= $13.45 -> picks ad_b ($71), never partial
    req_cpo = MarketingRequest(
        case_id="c_cpo", campaign_id="c",
        question="Book at most one complete block at its signed amount. No partial blocks.",
        as_of="2026-03-26", decision_deadline="2026-03-29", budget_usd=160.0,
        objective="cost_per_outcome", success_event="ev", outcome_value_usd=None, incentive_cost_usd=None,
        secondary_metric="sec", secondary_operator="<=", secondary_limit_pct=10.0,
    )
    cons_cpo = reconcile_extracted_constraints(ExtractedConstraints(), request=req_cpo, resolved_limits=res_lim)
    metrics_cpo = [compute_ad_scope_metrics(req_cpo, aid, "s1", [d], out_snaps, sec_snaps) for aid, d in [("ad_a", delivs[0]), ("ad_b", delivs[1])]]
    cands_cpo = evaluate_candidates(req_cpo, scopes, metrics_cpo, res_lim, cons_cpo)
    opt_cpo = optimize_allocations(req_cpo, cands_cpo, mutually_exclusive_reservations=True)
    assert opt_cpo["allocations"] == [{"ad_variant_id": "ad_b", "scope": {"scope_id": "s1"}, "allocation_usd": 71}]
    assert opt_cpo["unallocated_budget_usd"] == 89

    # 4) Verifier rejects partial split or >1 allocation on indivisible blocks
    bad_partial_row = {
        "case_id": "c_mco",
        "allocations_json": json.dumps([
            {"ad_variant_id": "ad_b", "scope": {"scope_id": "s1"}, "allocation_usd": 71},
            {"ad_variant_id": "ad_a", "scope": {"scope_id": "s1"}, "allocation_usd": 89},
        ]),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": json.dumps([]),
        "creative_recommendations_json": json.dumps([]),
        "comparisons_json": json.dumps([]),
        "evidence_refs_json": json.dumps([{"source_id": "c_mco", "detail": "test"}]),
        "rationale": "Split allocation across ad_b and partial ad_a.",
    }
    vr = verify_case_plan(
        request=req_mco,
        plan=bad_partial_row,
        candidates=cands_mco,
        retrieved_source_ids={"c_mco"},
        excluded_source_ids=set(),
        scopes=scopes,
        mutually_exclusive_reservations=True,
    )
    assert not vr.passed
    assert any("Partial allocation" in e for e in vr.errors)
    assert any("at-most-one" in e for e in vr.errors)


def test_pending_worst_case_bounds_le_ge_and_unauthorized_rejection() -> None:
    # Exact math helper verification for <=, >=, inconsistency, and unauthorized cases
    le_pass = evaluate_pending_worst_case(
        operator="<=", limit_pct=2.0, cohort_denominator=100, adjudicated_count=98,
        adjudicated_positive_count=0, unresolved_count=2, db_denominator=100, authorized_by_request=True,
    )
    assert le_pass["consistent"] is True
    assert le_pass["best_case_pct"] == 0.0
    assert le_pass["worst_case_pct"] == 2.0
    assert le_pass["meets_worst_case"] is True
    assert le_pass["max_additional_failures_tolerated"] == 2

    le_fail = evaluate_pending_worst_case(
        operator="<=", limit_pct=2.0, cohort_denominator=100, adjudicated_count=97,
        adjudicated_positive_count=0, unresolved_count=3, db_denominator=100, authorized_by_request=True,
    )
    assert le_fail["worst_case_pct"] == 3.0
    assert le_fail["meets_worst_case"] is False

    ge_pass = evaluate_pending_worst_case(
        operator=">=", limit_pct=80.0, cohort_denominator=100, adjudicated_count=95,
        adjudicated_positive_count=81, unresolved_count=5, db_denominator=100, authorized_by_request=True,
    )
    assert ge_pass["worst_case_pct"] == 81.0
    assert ge_pass["best_case_pct"] == 86.0
    assert ge_pass["meets_worst_case"] is True

    ge_fail = evaluate_pending_worst_case(
        operator=">=", limit_pct=80.0, cohort_denominator=100, adjudicated_count=95,
        adjudicated_positive_count=78, unresolved_count=5, db_denominator=100, authorized_by_request=True,
    )
    assert ge_fail["worst_case_pct"] == 78.0
    assert ge_fail["meets_worst_case"] is False

    inconsistent = evaluate_pending_worst_case(
        operator="<=", limit_pct=2.0, cohort_denominator=100, adjudicated_count=98,
        adjudicated_positive_count=0, unresolved_count=1, db_denominator=100, authorized_by_request=True,
    )
    assert inconsistent["consistent"] is False
    assert inconsistent["meets_worst_case"] is False

    unauthorized = evaluate_pending_worst_case(
        operator="<=", limit_pct=2.0, cohort_denominator=100, adjudicated_count=98,
        adjudicated_positive_count=0, unresolved_count=2, db_denominator=100, authorized_by_request=False,
    )
    assert unauthorized["meets_worst_case"] is False

    # End-to-end optimizer behavior: authorized Spanish pending (ad_es) vs settled English (ad_en)
    scopes = [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 140.0, "language": "es-US", "region": "US Eastern", "audience": "Spanish"}]
    delivs = [
        {"delivery_id": "d_en", "scope_id": "s1", "delivery_date": "2026-10-13", "impressions": 6000, "clicks": 260, "interactions": 300, "video_starts": None, "spend_usd": 112.7, "ad_id": "ad_en"},
        {"delivery_id": "d_es", "scope_id": "s1", "delivery_date": "2026-10-13", "impressions": 6000, "clicks": 320, "interactions": 350, "video_starts": None, "spend_usd": 112.7, "ad_id": "ad_es"},
    ]
    out_snaps = {
        ("d_en", "co"): {"report_id": "o1", "delivery_id": "d_en", "event": "co", "stage": "outcome", "count": 14, "reported_on": "2026-10-16", "snapshot_status": "confirmed"},
        ("d_es", "co"): {"report_id": "o2", "delivery_id": "d_es", "event": "co", "stage": "outcome", "count": 28, "reported_on": "2026-10-16", "snapshot_status": "confirmed"},
    }
    sec_snaps = {
        ("d_en", "mis"): {"report_id": "sr1", "delivery_id": "d_en", "metric": "mis", "numerator": 1, "denominator": 101, "reported_on": "2026-10-23", "snapshot_status": "confirmed"},
        ("d_es", "mis"): {"report_id": "sr2", "delivery_id": "d_es", "metric": "mis", "numerator": None, "denominator": 100, "reported_on": "2026-10-23", "settles_on": "2026-10-26", "snapshot_status": "pending"},
    }
    req_auth = MarketingRequest(
        case_id="c_wc", campaign_id="c",
        question=(
            "It covers a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
            "The audit handoff records 0 misroutes among the 98 adjudicated checkouts. "
            "Require the Spanish variant's worst-case rate to be at or below the 2% limit before spending today."
        ),
        as_of="2026-10-24", decision_deadline="2026-10-27", budget_usd=140.0,
        objective="cost_per_outcome", success_event="co", outcome_value_usd=None, incentive_cost_usd=None,
        secondary_metric="mis", secondary_operator="<=", secondary_limit_pct=2.0,
    )
    cons_auth = reconcile_extracted_constraints(
        ExtractedConstraints(),
        request=req_auth,
        resolved_limits={},
        deliveries=delivs,
        secondary_snaps=sec_snaps,
        ads_by_id={"ad_en": {"ad_copy": "English"}, "ad_es": {"ad_copy": "Spanish"}},
        scopes_by_id={"s1": scopes[0]},
    )
    metrics_wc = [compute_ad_scope_metrics(req_auth, aid, "s1", [d], out_snaps, sec_snaps) for aid, d in [("ad_en", delivs[0]), ("ad_es", delivs[1])]]
    cands_wc = evaluate_candidates(req_auth, scopes, metrics_wc, {}, cons_auth)
    opt_wc = optimize_allocations(req_auth, cands_wc)
    assert opt_wc["allocations"] == [{"ad_variant_id": "ad_es", "scope": {"scope_id": "s1"}, "allocation_usd": 140}]

    # Normal pending report WITHOUT explicit authorization must still stay blocked even if LLM hallucinated an override
    req_no_auth = MarketingRequest(
        case_id="c_norm", campaign_id="c",
        question="Fund the lowest cost per checkout ad within the 2% ceiling.",
        as_of="2026-10-24", decision_deadline="2026-10-27", budget_usd=140.0,
        objective="cost_per_outcome", success_event="co", outcome_value_usd=None, incentive_cost_usd=None,
        secondary_metric="mis", secondary_operator="<=", secondary_limit_pct=2.0,
    )
    hallucinated = ExtractedConstraints(
        pending_worst_case_overrides=[
            PendingWorstCaseOverride(
                ad_id="ad_es", scope_id="s1", authorized_by_request=True,
                cohort_denominator=100, adjudicated_count=98, adjudicated_positive_count=0, unresolved_count=2,
            )
        ]
    )
    cons_clean = reconcile_extracted_constraints(
        hallucinated,
        request=req_no_auth,
        resolved_limits={},
        deliveries=delivs,
        secondary_snaps=sec_snaps,
        ads_by_id={"ad_en": {"ad_copy": "English"}, "ad_es": {"ad_copy": "Spanish"}},
        scopes_by_id={"s1": scopes[0]},
    )
    assert cons_clean.pending_worst_case_overrides == []
    cands_no_auth = evaluate_candidates(req_no_auth, scopes, metrics_wc, {}, cons_clean)
    opt_no_auth = optimize_allocations(req_no_auth, cands_no_auth)
    assert opt_no_auth["allocations"] == [{"ad_variant_id": "ad_en", "scope": {"scope_id": "s1"}, "allocation_usd": 140}]


def test_evaluator_independence_and_pilot_nuances() -> None:
    from evaluation.main import evaluate_single_case

    repo = DatasetRepository()
    reqs = {r.case_id: r for r in repo.load_requests("scored")}

    # 1) Evaluator independently rejects partial indivisible split on case_54 even with mistaken empty trace constraints
    req_54 = reqs["case_54"]
    bad_54_row = {
        "case_id": "case_54",
        "allocations_json": json.dumps([
            {"ad_variant_id": "ad_42", "scope": {"scope_id": "scope_336"}, "allocation_usd": 71},
            {"ad_variant_id": "ad_41", "scope": {"scope_id": "scope_336"}, "allocation_usd": 89},
        ]),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": json.dumps([]),
        "creative_recommendations_json": json.dumps([]),
        "comparisons_json": json.dumps([]),
        "evidence_refs_json": json.dumps([{"source_id": "case_54", "detail": "test"}]),
        "rationale": "Allocated $71 to ad_42 and $89 to ad_41.",
    }
    ev_54 = evaluate_single_case(
        request=req_54,
        row=bad_54_row,
        repo=repo,
        trace_entry={"tool_trace": [{"tool": "get_ad_limits"}], "constraints": ExtractedConstraints().model_dump()},
    )
    assert ev_54.verdict == "FAIL"
    assert ev_54.decision_ok is False

    # 2) Evaluator catches unauthorized allocation to pending ad on case_85 even if trace hallucinated worst-case approval
    req_85 = reqs["case_85"]
    scopes_85 = repo.get_case_scopes("case_85")
    elig_s85 = next(s["scope_id"] for s in scopes_85 if s["eligible"] == 1)
    bad_85_row = {
        "case_id": "case_85",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_182", "scope": {"scope_id": elig_s85}, "allocation_usd": 130}]),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": json.dumps([]),
        "creative_recommendations_json": json.dumps([]),
        "comparisons_json": json.dumps([]),
        "evidence_refs_json": json.dumps([{"source_id": "case_85", "detail": "test"}]),
        "rationale": "Funded pending ad.",
    }
    bad_trace_85 = {
        "tool_trace": [{"tool": "get_secondary_reports"}],
        "constraints": ExtractedConstraints(
            pending_worst_case_overrides=[
                PendingWorstCaseOverride(
                    ad_id="ad_182", scope_id=elig_s85, authorized_by_request=True,
                    cohort_denominator=100, adjudicated_count=98, adjudicated_positive_count=0, unresolved_count=2,
                )
            ]
        ).model_dump(),
    }
    ev_85 = evaluate_single_case(request=req_85, row=bad_85_row, repo=repo, trace_entry=bad_trace_85)
    assert ev_85.verdict == "FAIL"

    # 3) Pilot nuance verifier checks: pending vs confounded A/B, funded contradicts "no additional spend", partial benchmark omitted
    req_99 = reqs["case_99"]
    metrics_99_mock = [{"delivery_ids": ["delivery_2004"], "scope_id": "scope_1110", "measurement_definitions": ["The final day is a partial export."]}]
    pooled_pending = [{"comparison_id": "ab-test_1", "is_pending_settlement": True, "is_confounded_design": False}]
    cand_norm = evaluate_candidates(
        MarketingRequest(
            case_id="c_nu", campaign_id="c", question="test", as_of="2026-10-07", decision_deadline="2026-10-10",
            budget_usd=125.0, objective="cost_per_outcome", success_event="ev", outcome_value_usd=None,
            incentive_cost_usd=None, secondary_metric="sec", secondary_operator="<=", secondary_limit_pct=12.0,
        ),
        [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 62.0}],
        [{
            "ad_id": "ad_1", "scope_id": "s1", "spend_usd": 100.0, "qualifying_outcomes": 20,
            "primary": type("P", (), {"status": "confirmed", "value": 5.0})(),
            "secondary": type("S", (), {"status": "confirmed", "value": 5.0, "meets_limit": True, "denominator": 100})(),
        }],
        {},
        ExtractedConstraints(),
    )
    bad_nuance_row = {
        "case_id": "case_99",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": "s1"}, "allocation_usd": 62}]),
        "unallocated_budget_usd": "63",
        "decision_metrics_json": json.dumps([]),
        "creative_recommendations_json": json.dumps([]),
        "comparisons_json": json.dumps([{"status": "analyzed", "comparison_id": "ab-test_1", "arms": ["a", "b"], "varied": ["x"], "held_fixed": ["y"], "finding": "Test is confounded while pending."}]),
        "evidence_refs_json": json.dumps([{"source_id": "case_99", "detail": "ref"}, {"source_id": "ab-test_1", "detail": "ab"}]),
        "rationale": "There is no additional spend that can be allocated. The A/B test is confounded. Delivery_2004 lacked conversions.",
    }
    vr_nu = verify_case_plan(
        request=req_99,
        plan=bad_nuance_row,
        candidates=cand_norm,
        retrieved_source_ids={"case_99", "ab-test_1"},
        excluded_source_ids=set(),
        scopes=[{"scope_id": "s1", "eligible": 1, "max_spend_usd": 62.0}, {"scope_id": "scope_1110", "eligible": 0, "max_spend_usd": None}],
        pooled_ab=pooled_pending,
        ad_scope_metrics=metrics_99_mock,
    )
    assert not vr_nu.passed
    assert any("confounded" in e for e in vr_nu.errors)
    assert any("contradicts non-empty allocations" in e for e in vr_nu.errors)
    assert any("partial/incomplete" in e for e in vr_nu.errors)

    # 4) Reconcile strips spurious LLM mutually_exclusive / indivisible hallucinations on ordinary caps
    req_plain = reqs["case_81"]
    s81_limits, _ = resolve_ad_limits_at_cutoff(
        repo.get_raw_ad_limits([s["scope_id"] for s in repo.get_case_scopes("case_81")]),
        req_plain.as_of,
        req_plain.decision_deadline,
    )
    spurious_cons = ExtractedConstraints(
        mutually_exclusive_reservations=True,
        variant_economics=[
            VariantEconomicsOverride(
                ad_id="ad_124", reservation_price_usd=77.0, is_indivisible_block=True, is_full_budget_alternative=True
            )
        ],
    )
    cleaned_81 = reconcile_extracted_constraints(spurious_cons, request=req_plain, resolved_limits=s81_limits)
    assert cleaned_81.mutually_exclusive_reservations is False
    assert cleaned_81.variant_economics[0].is_indivisible_block is False
    assert cleaned_81.variant_economics[0].is_full_budget_alternative is False

    # 5) CTA grounding rejects fabricated 'Shop now' reference when ad cta is None
    bad_cta_row = {
        "case_id": "case_71",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": "s1"}, "allocation_usd": 62}]),
        "unallocated_budget_usd": "63",
        "decision_metrics_json": json.dumps([]),
        "creative_recommendations_json": json.dumps([{"ad_variant_id": "ad_1", "element": "CTA", "proposed_change": "Change CTA", "reference": "Shop now", "source_id": "ad_1"}]),
        "comparisons_json": json.dumps([]),
        "evidence_refs_json": json.dumps([{"source_id": "case_71", "detail": "ref"}]),
        "rationale": "Allocated $62 to ad_1 in s1.",
    }
    vr_cta = verify_case_plan(
        request=reqs["case_71"],
        plan=bad_cta_row,
        candidates=cand_norm,
        retrieved_source_ids={"case_71", "ad_1"},
        excluded_source_ids=set(),
        scopes=[{"scope_id": "s1", "eligible": 1, "max_spend_usd": 62.0}],
        ads_by_id={"ad_1": {"ad_id": "ad_1", "ad_source": "campaign", "ad_copy": "Workout clip", "cta": None}},
    )
    assert not vr_cta.passed
    assert any("CTA reference" in e for e in vr_cta.errors)
