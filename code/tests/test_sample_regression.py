"""Regression validation against all 37 worked sample_output.csv cases using the evaluator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.allocation_optimizer import evaluate_candidates, optimize_allocations  # noqa: E402
from agent.constraint_extractor import ExtractedConstraints  # noqa: E402
from data.cutoff_engine import (  # noqa: E402
    CutoffEngine,
    resolve_ad_limits_at_cutoff,
    resolve_latest_outcome_snapshots,
    resolve_latest_secondary_snapshots,
)
from data.metrics import compute_ad_scope_metrics  # noqa: E402
from data.repository import DatasetRepository  # noqa: E402
from evaluation.main import evaluate_single_case  # noqa: E402


def test_evaluator_passes_all_37_worked_samples() -> None:
    repo = DatasetRepository()
    sample_reqs = repo.load_requests("sample")
    sample_outs = repo.load_sample_outputs()
    assert len(sample_reqs) == 37

    for req in sample_reqs:
        out_row = sample_outs[req.case_id]
        ev = evaluate_single_case(
            request=req,
            row=out_row,
            repo=repo,
            trace_entry=None,
            sample_reference=out_row,
        )
        assert ev.verdict == "PASS", f"Sample {req.case_id} failed evaluator: {ev.details}"


def test_optimizer_baseline_matches_all_37_sample_allocations() -> None:
    repo = DatasetRepository()
    cutoff = CutoffEngine(repo)
    sample_reqs = repo.load_requests("sample")
    sample_outs = repo.load_sample_outputs()

    for req in sample_reqs:
        scopes = repo.get_case_scopes(req.case_id)
        sids = [s["scope_id"] for s in scopes]
        delivs, _ = cutoff.get_visible_deliveries(sids, req.as_of)
        dids = [d["delivery_id"] for d in delivs]
        out_snaps, _ = resolve_latest_outcome_snapshots(
            repo.get_raw_outcome_reports(dids), req.as_of
        )
        sec_snaps, _ = resolve_latest_secondary_snapshots(
            repo.get_raw_secondary_reports(dids), req.as_of, req.secondary_metric
        )
        res_lim, _ = resolve_ad_limits_at_cutoff(
            repo.get_raw_ad_limits(sids), req.as_of, req.decision_deadline
        )
        grouped = {}
        for d in delivs:
            grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
        metrics = [
            compute_ad_scope_metrics(req, aid, sid, dl, out_snaps, sec_snaps)
            for (aid, sid), dl in sorted(grouped.items())
        ]
        cands = evaluate_candidates(req, scopes, metrics, res_lim, ExtractedConstraints())
        opt = optimize_allocations(req, cands)

        got = sorted(
            (x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"]))
            for x in opt["allocations"]
        )
        ref = sorted(
            (x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"]))
            for x in json.loads(sample_outs[req.case_id]["allocations_json"])
        )
        assert got == ref, f"Allocation mismatch on {req.case_id}: {got} vs {ref}"
        assert float(opt["unallocated_budget_usd"]) == float(
            sample_outs[req.case_id]["unallocated_budget_usd"]
        )
