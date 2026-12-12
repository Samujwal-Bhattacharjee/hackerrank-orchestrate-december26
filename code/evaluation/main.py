"""Full-run evaluator checking evidence retrieval, cutoff compliance, math, constraints, and usage telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.allocation_optimizer import evaluate_candidates, optimize_allocations  # noqa: E402
from agent.constraint_extractor import (  # noqa: E402
    ExtractedConstraints,
    parse_indivisible_reservations,
    parse_worst_case_pending_authorization,
    reconcile_extracted_constraints,
)
from agent.planner import build_pooled_ab_comparisons  # noqa: E402
from agent.verifier import verify_case_plan  # noqa: E402
from config import DEFAULT_OUTPUT_PATH, EVALUATION_DIR, OUTPUT_COLUMNS  # noqa: E402
from data.cutoff_engine import (  # noqa: E402
    CutoffEngine,
    resolve_ad_limits_at_cutoff,
    resolve_latest_outcome_snapshots,
    resolve_latest_secondary_snapshots,
)
from data.metrics import compute_ad_scope_metrics  # noqa: E402
from data.repository import DatasetRepository, MarketingRequest  # noqa: E402


@dataclass
class CaseEvaluation:
    """Structured evaluator verdict for one case_id."""

    case_id: str
    campaign_id: str
    verdict: str  # PASS | FAIL
    evidence_ok: bool
    reasoning_ok: bool
    decision_ok: bool
    reasons: list[str]
    details: str


def evaluate_single_case(
    *,
    request: MarketingRequest,
    row: dict[str, Any],
    repo: DatasetRepository,
    trace_entry: Optional[dict[str, Any]] = None,
    sample_reference: Optional[dict[str, Any]] = None,
) -> CaseEvaluation:
    """Independently audit Evidence, Reasoning, and Decision for a single output row."""
    cutoff = CutoffEngine(repo)
    scopes = repo.get_case_scopes(request.case_id)
    scope_ids = [s["scope_id"] for s in scopes]
    deliveries, _ = cutoff.get_visible_deliveries(scope_ids, request.as_of)
    deliv_ids = [d["delivery_id"] for d in deliveries]

    raw_out = repo.get_raw_outcome_reports(deliv_ids)
    out_snaps, ex_out = resolve_latest_outcome_snapshots(raw_out, request.as_of)
    raw_sec = repo.get_raw_secondary_reports(deliv_ids)
    sec_snaps, ex_sec = resolve_latest_secondary_snapshots(
        raw_sec, request.as_of, metric_name=request.secondary_metric
    )
    raw_lim = repo.get_raw_ad_limits(scope_ids)
    resolved_limits, ex_lim = resolve_ad_limits_at_cutoff(
        raw_lim, request.as_of, request.decision_deadline
    )

    # Reconstruct valid & excluded source_ids independently from the database
    valid_sources: set[str] = {request.case_id, request.campaign_id}
    valid_sources.update(scope_ids)
    valid_sources.update(d["delivery_id"] for d in deliveries)
    valid_sources.update(d["ad_id"] for d in deliveries)
    for a in repo.get_ads_for_campaign(request.campaign_id):
        valid_sources.add(a["ad_id"])
    for ps in repo.get_peer_scopes_for_campaign(request.campaign_id):
        valid_sources.add(ps["scope_id"])
    peer_delivs, _ = cutoff.get_visible_deliveries(
        [ps["scope_id"] for ps in repo.get_peer_scopes_for_campaign(request.campaign_id)],
        request.as_of,
    )
    valid_sources.update(d["delivery_id"] for d in peer_delivs)
    peer_out_snaps, _ = resolve_latest_outcome_snapshots(
        repo.get_raw_outcome_reports([d["delivery_id"] for d in peer_delivs]), request.as_of
    )
    for s in list(out_snaps.values()) + list(peer_out_snaps.values()):
        valid_sources.add(s["report_id"])
        for p in s.get("prior_snapshots", []):
            valid_sources.add(p["report_id"])
    for s in sec_snaps.values():
        valid_sources.add(s["report_id"])
        for p in s.get("prior_snapshots", []):
            valid_sources.add(p["report_id"])
    for lim in resolved_limits.values():
        for row_l in lim.all_visible_limits:
            valid_sources.add(row_l["limit_id"])
    ab_rows, _ = cutoff.get_visible_ab_tests(deliv_ids, request.as_of)
    for ab in ab_rows:
        valid_sources.add(ab["comparison_id"])
        valid_sources.add(ab["arm_id"])
    vs_rows, _ = cutoff.get_visible_video_segments(
        deliv_ids + [d["delivery_id"] for d in peer_delivs], request.as_of
    )
    for vs in vs_rows:
        valid_sources.add(vs["segment_report_id"])

    excluded_sources = (
        {x["report_id"] for x in ex_out}
        | {x["report_id"] for x in ex_sec}
        | {x["limit_id"] for x in ex_lim}
    )

    # Recompute deterministic ad-scope metrics
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    if trace_entry and trace_entry.get("constraints"):
        constraints = ExtractedConstraints.model_validate(trace_entry["constraints"])
    else:
        constraints = ExtractedConstraints()

    campaign_ads = repo.get_ads_for_campaign(request.campaign_id)
    ads_by_id = {a["ad_id"]: a for a in campaign_ads}
    scope_map = {s["scope_id"]: s for s in scopes}

    # Independently parse indivisible booking rules and pending worst-case authorization from DB & request
    constraints = reconcile_extracted_constraints(
        constraints,
        request=request,
        resolved_limits=resolved_limits,
        deliveries=deliveries,
        secondary_snaps=sec_snaps,
        ads_by_id=ads_by_id,
        scopes_by_id=scope_map,
    )
    indep_booking = parse_indivisible_reservations(request, resolved_limits)
    indep_pw = parse_worst_case_pending_authorization(
        request=request,
        deliveries=deliveries,
        secondary_snaps=sec_snaps,
        ads_by_id=ads_by_id,
        scopes_by_id=scope_map,
    )

    override_by_pair = {(o.ad_id, o.scope_id): o for o in constraints.variant_economics}
    recomputed_metrics = []
    for (aid, sid), d_list in sorted(grouped.items()):
        ov = override_by_pair.get((aid, sid)) or override_by_pair.get((aid, None))
        recomputed_metrics.append(
            compute_ad_scope_metrics(
                request=request,
                ad_id=aid,
                scope_id=sid,
                deliveries=d_list,
                outcome_snapshots=out_snaps,
                secondary_snapshots=sec_snaps,
                variant_value_override=ov.outcome_value_usd if ov else None,
                variant_incentive_override=ov.incentive_cost_usd if ov else None,
            )
        )
    recomp_map = {(m["ad_id"], m["scope_id"]): m for m in recomputed_metrics}
    candidates = evaluate_candidates(
        request, scopes, recomputed_metrics, resolved_limits, constraints
    )
    deliv_by_id = {d["delivery_id"]: d for d in deliveries}
    pooled_ab = build_pooled_ab_comparisons(ab_rows, deliv_by_id, out_snaps, sec_snaps, request)

    allow_proposed: Optional[bool] = None
    if trace_entry is not None and trace_entry.get("constraints"):
        allow_proposed = bool(
            constraints.proposed_test_spec.test_requested
            or len(ab_rows) > 0
            or constraints.creative_edit_or_brief_requested
        )

    ver_report = verify_case_plan(
        request=request,
        plan=row,
        candidates=candidates,
        retrieved_source_ids=valid_sources,
        excluded_source_ids=excluded_sources,
        scopes=scopes,
        delivered_ad_ids={d["ad_id"] for d in deliveries},
        proposed_test_requested=constraints.proposed_test_spec.test_requested,
        creative_edit_requested=constraints.creative_edit_or_brief_requested,
        allow_proposed_comparison=allow_proposed,
        mutually_exclusive_reservations=constraints.mutually_exclusive_reservations,
        ads_by_id=ads_by_id,
        pooled_ab=pooled_ab,
        ad_scope_metrics=recomputed_metrics,
    )

    evidence_errors: list[str] = []
    reasoning_errors: list[str] = []
    decision_errors: list[str] = []

    for err in ver_report.errors:
        if "LEAKAGE" in err or "citation" in err or "evidence_refs" in err:
            evidence_errors.append(err)
        elif "decision_metrics" in err or "Comparison" in err or "rationale" in err or "Rationale" in err or "mislabels" in err or "best-case" in err:
            reasoning_errors.append(err)
        else:
            decision_errors.append(err)

    # Independent evaluator checks on indivisible booking optimality & pending worst-case authorization
    try:
        actual_allocs = json.loads(row["allocations_json"])
    except Exception:
        actual_allocs = []

    cand_by_pair = {(c.ad_id, c.scope_id): c for c in candidates}
    if indep_booking["blocks"] or indep_booking["mutually_exclusive"]:
        for al in actual_allocs:
            aid_a = al.get("ad_variant_id")
            sid_a = (al.get("scope") or {}).get("scope_id")
            amt_a = float(al.get("allocation_usd") or 0.0)
            req_price = indep_booking["blocks"].get((aid_a, sid_a))
            if req_price is not None and abs(amt_a - req_price) > 1e-4:
                err_msg = (
                    f"Independent check: partial allocation {amt_a} violates signed indivisible block quote {req_price} for ({aid_a}, {sid_a})"
                )
                if err_msg not in decision_errors:
                    decision_errors.append(err_msg)
        if indep_booking["mutually_exclusive"] and len(actual_allocs) == 1:
            indep_opt = optimize_allocations(
                request,
                candidates,
                mutually_exclusive_reservations=True,
            )
            opt_cands = indep_opt.get("selected_candidates") or []
            if opt_cands:
                opt_cand = opt_cands[0]
                chosen_pair = (
                    actual_allocs[0].get("ad_variant_id"),
                    (actual_allocs[0].get("scope") or {}).get("scope_id"),
                )
                chosen_cand = cand_by_pair.get(chosen_pair)
                if chosen_cand and (chosen_cand.ad_id, chosen_cand.scope_id) != (opt_cand.ad_id, opt_cand.scope_id):
                    opt_val = (opt_cand.projection or {}).get("objective_value")
                    cho_val = (chosen_cand.projection or {}).get("objective_value")
                    if opt_val is not None and cho_val is not None:
                        strictly_better = (
                            float(opt_val) < float(cho_val) - 1e-4
                            if request.objective == "cost_per_outcome"
                            else float(opt_val) > float(cho_val) + 1e-4
                        )
                        if strictly_better:
                            decision_errors.append(
                                f"Independent check: chosen block {chosen_pair} (objective={cho_val}) is strictly suboptimal vs feasible indivisible block ({opt_cand.ad_id}, {opt_cand.scope_id}) (objective={opt_val})"
                            )

    # Check if an unauthorized pending secondary candidate was funded, or an authorized passing candidate was ignored
    for al in actual_allocs:
        aid_a = al.get("ad_variant_id")
        sid_a = (al.get("scope") or {}).get("scope_id")
        rm = recomp_map.get((aid_a, sid_a))
        if rm and rm["secondary"].status == "pending":
            if indep_pw is None or (indep_pw.ad_id, indep_pw.scope_id) != (aid_a, sid_a):
                decision_errors.append(
                    f"Independent check: unauthorized funding of pending secondary metric candidate ({aid_a}, {sid_a})"
                )
    if indep_pw is not None:
        pw_cand = cand_by_pair.get((indep_pw.ad_id, indep_pw.scope_id))
        if pw_cand and pw_cand.is_eligible_for_funding:
            funded_pairs = {(al.get("ad_variant_id"), (al.get("scope") or {}).get("scope_id")) for al in actual_allocs}
            if (pw_cand.ad_id, pw_cand.scope_id) not in funded_pairs:
                for fp in funded_pairs:
                    fc = cand_by_pair.get(fp)
                    if fc and pw_cand.score_per_dollar > fc.score_per_dollar + 1e-6:
                        decision_errors.append(
                            f"Independent check: authorized worst-case pending candidate ({pw_cand.ad_id}, {pw_cand.scope_id}) outperforms funded {fp} and was wrongly skipped."
                        )
                        break

    # Check tool trace presence when traces are supplied
    if trace_entry is not None:
        tools_used = {t.get("tool") for t in trace_entry.get("tool_trace", [])}
        if not tools_used:
            evidence_errors.append("No tool calls recorded in agent trace")

    # Cross-check decision_metrics_json numeric accuracy against cutoff-filtered recomputation
    try:
        dm_items = json.loads(row["decision_metrics_json"])
    except Exception as exc:
        dm_items = []
        reasoning_errors.append(f"Invalid decision_metrics_json: {exc}")

    for dm in dm_items:
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        ref_m = recomp_map.get((aid, sid))
        if ref_m is None:
            continue
        p_rep = dm.get("primary") or {}
        s_rep = dm.get("secondary") or {}
        if p_rep.get("status") != ref_m["primary"].status:
            reasoning_errors.append(
                f"Primary status mismatch for ({aid},{sid}): got {p_rep.get('status')}, expected {ref_m['primary'].status}"
            )
        if (
            ref_m["primary"].value is not None
            and p_rep.get("value") is not None
            and abs(float(p_rep["value"]) - float(ref_m["primary"].value)) > 0.05
        ):
            reasoning_errors.append(
                f"Primary value mismatch for ({aid},{sid}): got {p_rep['value']}, expected {ref_m['primary'].value}"
            )
        if s_rep.get("status") != ref_m["secondary"].status:
            reasoning_errors.append(
                f"Secondary status mismatch for ({aid},{sid}): got {s_rep.get('status')}, expected {ref_m['secondary'].status}"
            )
        if s_rep.get("meets_limit") != ref_m["secondary"].meets_limit:
            reasoning_errors.append(
                f"Secondary meets_limit mismatch for ({aid},{sid}): got {s_rep.get('meets_limit')}, expected {ref_m['secondary'].meets_limit}"
            )

    # Optional diagnostic check against sample_output.csv when evaluating sample split
    note_extra = ""
    if sample_reference is not None:
        ref_alloc = json.loads(sample_reference["allocations_json"])
        got_alloc = json.loads(row["allocations_json"])
        if ref_alloc != got_alloc:
            note_extra = f" | sample_diff: got {got_alloc} vs sample_ref {ref_alloc}"

    all_errors = evidence_errors + reasoning_errors + decision_errors
    verdict = "PASS" if not all_errors else "FAIL"
    details = (
        "All evidence, cutoff, math, secondary-limit, and budget checks passed."
        if verdict == "PASS"
        else "; ".join(all_errors)
    ) + note_extra

    return CaseEvaluation(
        case_id=request.case_id,
        campaign_id=request.campaign_id,
        verdict=verdict,
        evidence_ok=len(evidence_errors) == 0,
        reasoning_ok=len(reasoning_errors) == 0,
        decision_ok=len(decision_errors) == 0,
        reasons=all_errors,
        details=details,
    )


def evaluate_csv(
    *,
    split: str = "scored",
    csv_path: Path | None = None,
    traces_path: Path | None = None,
    usage_json_path: Path | None = None,
    eval_md_path: Path | None = None,
    usage_md_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate every request in split against the generated CSV and write markdown reports."""
    repo = DatasetRepository()
    requests = repo.load_requests(split=split)
    target_csv = csv_path or (
        DEFAULT_OUTPUT_PATH if split == "scored" else EVALUATION_DIR / f"{split}_output.generated.csv"
    )
    if not target_csv.exists():
        raise FileNotFoundError(f"Generated output CSV not found: {target_csv}")

    with target_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != OUTPUT_COLUMNS:
            raise ValueError(f"Header mismatch in {target_csv}: {reader.fieldnames}")
        rows = list(reader)

    rows_by_id = {r["case_id"]: r for r in rows}
    if len(rows) != len(requests) or set(rows_by_id) != {r.case_id for r in requests}:
        raise ValueError(
            f"Case ID coverage mismatch: expected {len(requests)} unique case_ids, got {len(rows)} rows / {len(rows_by_id)} unique"
        )

    traces_by_id: dict[str, dict[str, Any]] = {}
    t_path = traces_path or (EVALUATION_DIR / f"traces_{split}.jsonl")
    if t_path.exists():
        for line in t_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cid = obj["row"]["case_id"]
                traces_by_id[cid] = obj

    sample_refs = repo.load_sample_outputs() if split == "sample" else {}

    evals: list[CaseEvaluation] = []
    for req in requests:
        evals.append(
            evaluate_single_case(
                request=req,
                row=rows_by_id[req.case_id],
                repo=repo,
                trace_entry=traces_by_id.get(req.case_id),
                sample_reference=sample_refs.get(req.case_id),
            )
        )

    passed_cnt = sum(1 for e in evals if e.verdict == "PASS")
    failed_cnt = len(evals) - passed_cnt

    # Write evaluation/evaluation.md
    out_eval_md = eval_md_path or (EVALUATION_DIR / "evaluation.md")
    lines = [
        f"# Evaluation Report ({split} split)",
        "",
        f"- **Total cases evaluated:** {len(evals)}",
        f"- **Passed:** {passed_cnt}",
        f"- **Failed:** {failed_cnt}",
        "",
        "| case_id | campaign_id | verdict | evidence | reasoning | decision | details |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in evals:
        safe_detail = e.details.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {e.case_id} | {e.campaign_id} | {e.verdict} | "
            f"{'PASS' if e.evidence_ok else 'FAIL'} | "
            f"{'PASS' if e.reasoning_ok else 'FAIL'} | "
            f"{'PASS' if e.decision_ok else 'FAIL'} | {safe_detail} |"
        )
    out_eval_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # Write evaluation/usage_report.md strictly from real logged telemetry
    u_path = usage_json_path or (EVALUATION_DIR / f"usage_{split}.json")
    if not u_path.exists():
        raise FileNotFoundError(
            f"Real token usage telemetry file not found ({u_path}). Refusing to fabricate usage_report.md."
        )
    usage_data = json.loads(u_path.read_text(encoding="utf-8"))
    summary = usage_data.get("summary") or {}
    if summary.get("total_calls", 0) <= 0:
        raise RuntimeError("Telemetry contains 0 model calls. Refusing to fabricate usage_report.md.")

    out_usage_md = usage_md_path or (EVALUATION_DIR / "usage_report.md")
    u_lines = [
        f"# Token Usage and Cost Report ({split} run)",
        "",
        f"- **Requests processed:** {summary['num_requests']}",
        f"- **Total model calls:** {summary['total_calls']}",
        f"- **Total input tokens:** {summary['total_input_tokens']}",
        f"- **Total output tokens:** {summary['total_output_tokens']}",
        f"- **Total cached tokens:** {summary['total_cached_tokens']}",
        f"- **Total tokens:** {summary['total_tokens']}",
        f"- **Average tokens per request:** {summary['avg_tokens_per_request']}",
        f"- **Estimated total cost (USD):** ${summary['estimated_total_cost_usd']:.6f}",
        f"- **Estimated cost per request (USD):** ${summary['estimated_cost_per_request_usd']:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary.get("by_model", []):
        u_lines.append(
            f"| {m['provider']} | {m['model']} | {m['calls']} | {m['input_tokens']} | "
            f"{m['output_tokens']} | {m['cached_tokens']} | {m['total_tokens']} | "
            f"${m['estimated_cost_usd']:.6f} |"
        )
    out_usage_md.write_text("\n".join(u_lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "split": split,
        "total": len(evals),
        "passed": passed_cnt,
        "failed": failed_cnt,
        "evaluation_md": str(out_eval_md),
        "usage_report_md": str(out_usage_md),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated campaign plans and write reports.")
    parser.add_argument("--split", choices=["scored", "sample"], default="scored")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--traces", type=Path, default=None)
    parser.add_argument("--usage", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        res = evaluate_csv(
            split=args.split,
            csv_path=args.csv,
            traces_path=args.traces,
            usage_json_path=args.usage,
        )
    except Exception as exc:
        print(f"EVALUATION ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0 if res["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

