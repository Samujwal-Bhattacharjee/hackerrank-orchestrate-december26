"""End-to-end bounded agent planner uniting LLM tool retrieval, math, optimizer, and verifier."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Optional

from pydantic import BaseModel, Field

from agent.allocation_optimizer import CandidatePlacement, evaluate_candidates, optimize_allocations
from agent.constraint_extractor import (
    ConstraintExtractor,
    ExtractedConstraints,
    compute_test_feasibility,
    parse_indivisible_reservations,
)
from agent.reasoning import CaseToolbelt, LLMClient, TOOL_SCHEMAS, load_system_prompt
from agent.verifier import VerificationReport, verify_case_plan
from config import OUTPUT_COLUMNS
from data.cutoff_engine import (
    resolve_ad_limits_at_cutoff,
    resolve_latest_outcome_snapshots,
    resolve_latest_secondary_snapshots,
)
from data.metrics import compute_ad_scope_metrics, compute_rate_pct, compute_cost_per_outcome, evaluate_limit
from data.repository import DatasetRepository, MarketingRequest
from multimodal.media_inspector import MediaInspector


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    status: str  # "analyzed" | "proposed"
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class BlockedPair(BaseModel):
    ad_id: str
    scope_id: str


class AgentSynthesisOutput(BaseModel):
    """Structured narrative, creative, comparison, and citation output from the LLM agent."""

    rationale: str = Field(
        description="Concise, accurate rationale covering objective, secondary limit, exclusions/pending items, and budget."
    )
    evidence_refs: list[EvidenceRefItem] = Field(
        min_length=1,
        max_length=25,
        description="Required non-empty list of cited source_ids from retrieved_source_ids with supporting details.",
    )
    blocked_pairs: list[BlockedPair] = Field(
        default_factory=list,
        description="Optional list of {ad_id, scope_id} pairs that must be excluded due to market/language/creative mismatch.",
    )
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)


def build_pooled_ab_comparisons(
    ab_test_rows: list[dict[str, Any]],
    deliveries_by_id: dict[str, dict[str, Any]],
    outcome_snaps: dict[tuple[str, str], dict[str, Any]],
    secondary_snaps: dict[tuple[str, str], dict[str, Any]],
    request: MarketingRequest,
) -> list[dict[str, Any]]:
    """
    Pool multi-delivery A/B test arms strictly from cutoff-visible records.
    Never averages percentages across deliveries.
    """
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for row in ab_test_rows:
        by_comp.setdefault(row["comparison_id"], []).append(row)

    summaries: list[dict[str, Any]] = []
    for comp_id, rows in sorted(by_comp.items()):
        arms_data: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            arms_data.setdefault(r["arm_id"], []).append(r)

        arm_summaries = []
        for arm_id, arm_rows in sorted(arms_data.items()):
            deliv_ids = [r["delivery_id"] for r in arm_rows]
            arm_delivs = [deliveries_by_id[did] for did in deliv_ids if did in deliveries_by_id]
            spend = round(sum(float(d["spend_usd"]) for d in arm_delivs), 2)
            out_vals = []
            out_pending = False
            for did in deliv_ids:
                snap = outcome_snaps.get((did, request.success_event))
                if snap is None or snap["count"] is None:
                    out_pending = True
                else:
                    out_vals.append(int(snap["count"]))
            outcomes = None if out_pending else sum(out_vals)
            cpo = compute_cost_per_outcome(spend, outcomes) if outcomes is not None else None

            sec_nums = []
            sec_dens = []
            sec_pending = False
            for did in deliv_ids:
                ss = secondary_snaps.get((did, request.secondary_metric))
                if ss is None or ss["numerator"] is None:
                    sec_pending = True
                else:
                    sec_nums.append(int(ss["numerator"]))
                    sec_dens.append(int(ss["denominator"]))
            sec_num = None if sec_pending else sum(sec_nums)
            sec_den = sum(sec_dens) if sec_dens else None
            sec_rate = compute_rate_pct(sec_num, sec_den) if not sec_pending else None
            meets = evaluate_limit(sec_rate, request.secondary_operator, request.secondary_limit_pct)

            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted({d["ad_id"] for d in arm_delivs}),
                    "scope_ids": sorted({d["scope_id"] for d in arm_delivs}),
                    "delivery_ids": deliv_ids,
                    "spend_usd": spend,
                    "qualifying_outcomes": outcomes,
                    "cost_per_outcome_usd": cpo,
                    "secondary_numerator": sec_num,
                    "secondary_denominator": sec_den,
                    "secondary_rate_pct": sec_rate,
                    "meets_secondary_limit": meets,
                    "assignment_method": arm_rows[0]["assignment_method"],
                    "changed_element": arm_rows[0]["changed_element"],
                    "held_fixed": arm_rows[0]["held_fixed"],
                }
            )
        is_pending_settlement = any(
            a["qualifying_outcomes"] is None or a["secondary_rate_pct"] is None
            for a in arm_summaries
        )
        arm_scope_sets = [tuple(a["scope_ids"]) for a in arm_summaries]
        multi_scope_confound = len(set(arm_scope_sets)) > 1 or any(len(s) > 1 for s in arm_scope_sets)
        assign_txt = " ".join(str(a.get("assignment_method") or "") for a in arm_summaries).lower()
        roster_confound = any(
            kw in assign_txt
            for kw in ("non-random", "not randomized", "unreconciled", "cross-list", "different audience", "ineligible")
        )
        is_confounded_design = bool(multi_scope_confound or roster_confound)
        if is_confounded_design:
            classification = "confounded_design"
        elif is_pending_settlement:
            classification = "unconfounded_pending_settlement"
        else:
            classification = "settled_clean"
        summaries.append(
            {
                "comparison_id": comp_id,
                "design_assessment": classification,
                "is_pending_settlement": is_pending_settlement,
                "is_confounded_design": is_confounded_design,
                "arms": arm_summaries,
            }
        )
    return summaries


class CampaignAgentPlanner:
    """Orchestrates tool-based LLM reasoning, math, optimization, and verification."""

    def __init__(
        self,
        repo: DatasetRepository,
        llm_client: LLMClient,
        media_inspector: MediaInspector,
    ) -> None:
        self.repo = repo
        self.llm = llm_client
        self.media_inspector = media_inspector
        self.extractor = ConstraintExtractor(llm_client)
        self.system_prompt = load_system_prompt()

    def solve_case(self, request: MarketingRequest) -> dict[str, Any]:
        """Run the full bounded agent pipeline for a single MarketingRequest."""
        toolbelt = CaseToolbelt(request, self.repo, self.media_inspector)

        # 1. Retrieve baseline case records through the cutoff-enforced toolbelt.execute() so tool_call_log captures them
        brief = toolbelt.execute("get_campaign_brief", {})
        scopes_res = toolbelt.execute("get_case_scopes", {"include_peer": True})
        perf_res = toolbelt.execute("get_ad_performance", {"include_peer": True})
        out_res = toolbelt.execute("get_outcome_reports", {"include_peer": True})
        sec_res = toolbelt.execute("get_secondary_reports", {"include_all_metrics": False})
        limits_res = toolbelt.execute("get_ad_limits", {})
        ab_res = toolbelt.execute("get_ab_tests", {})

        scopes = scopes_res["client_scopes"]
        deliveries = perf_res["deliveries"]
        deliv_by_id = {d["delivery_id"]: d for d in deliveries}
        delivered_ad_ids = {d["ad_id"] for d in deliveries}
        relevant_ads = [
            a for a in perf_res["ads"] if a["ad_id"] in delivered_ad_ids
        ] + perf_res.get("peer_ads", [])

        # Reconstruct cutoff-safe dicts keyed for deterministic math
        raw_out = self.repo.get_raw_outcome_reports([d["delivery_id"] for d in deliveries])
        out_snaps, _ = resolve_latest_outcome_snapshots(raw_out, request.as_of)
        raw_sec = self.repo.get_raw_secondary_reports([d["delivery_id"] for d in deliveries])
        sec_snaps, _ = resolve_latest_secondary_snapshots(
            raw_sec, request.as_of, metric_name=request.secondary_metric
        )
        raw_limits = self.repo.get_raw_ad_limits([s["scope_id"] for s in scopes])
        resolved_limits, _ = resolve_ad_limits_at_cutoff(
            raw_limits, request.as_of, request.decision_deadline
        )

        # 2. Extract natural-language business rules, variant economics, crops, and test specs via LLM
        constraints: ExtractedConstraints = self.extractor.extract(
            request=request,
            brief_dict=brief,
            scopes=scopes,
            ads=relevant_ads,
            limits_data=limits_res,
            outcome_snaps=out_res["latest_snapshots"],
            ab_test_rows=ab_res["ab_test_rows"],
            video_segments=perf_res["video_segment_metrics"],
            resolved_limits=resolved_limits,
            deliveries=deliveries,
            secondary_snaps=sec_snaps,
        )

        # 3. Inspect required creative assets via multimodal inspector (respecting crop specs)
        crop_map = {
            (cr.ad_id, cr.scope_id): cr.crop_top_pct for cr in constraints.crop_restrictions
        }
        inspected_creatives: list[dict[str, Any]] = []
        allowed_inspect_ids = delivered_ad_ids | {a["ad_id"] for a in perf_res.get("peer_ads", [])}
        ad_ids_to_inspect = [
            aid
            for aid in dict.fromkeys(constraints.creative_ad_ids_to_inspect)
            if aid in allowed_inspect_ids
        ]
        if (
            constraints.needs_creative_inspection
            or len(perf_res["video_segment_metrics"]) > 0
            or len(constraints.crop_restrictions) > 0
        ) and not ad_ids_to_inspect:
            ad_ids_to_inspect = sorted(delivered_ad_ids)
            if constraints.needs_peer_benchmark_check:
                ad_ids_to_inspect.extend(a["ad_id"] for a in perf_res.get("peer_ads", []))
        elif len(perf_res["video_segment_metrics"]) > 0:
            # Ensure video ads with segment metrics are always inspected visually (cached by SHA-256)
            seg_deliv_ids = {s["delivery_id"] for s in perf_res["video_segment_metrics"]}
            for d in deliveries:
                if d["delivery_id"] in seg_deliv_ids and d["ad_id"] not in ad_ids_to_inspect:
                    ad_ids_to_inspect.append(d["ad_id"])
        for aid in ad_ids_to_inspect:
            crop_pct = crop_map.get((aid, None))
            if crop_pct is None:
                crop_pct = next((v for (k_ad, _), v in crop_map.items() if k_ad == aid), None)
            inspected_creatives.append(
                toolbelt.execute("inspect_creative", {"ad_id": aid, "crop_top_pct": crop_pct})
            )

        # 4. Compute deterministic ad-scope metrics (with variant overrides from constraints)
        grouped_delivs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in deliveries:
            grouped_delivs.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

        override_by_pair: dict[tuple[str, Optional[str]], Any] = {
            (o.ad_id, o.scope_id): o for o in constraints.variant_economics
        }
        ad_scope_metrics: list[dict[str, Any]] = []
        for (aid, sid), d_list in sorted(grouped_delivs.items()):
            ov = override_by_pair.get((aid, sid)) or override_by_pair.get((aid, None))
            m = compute_ad_scope_metrics(
                request=request,
                ad_id=aid,
                scope_id=sid,
                deliveries=d_list,
                outcome_snapshots=out_snaps,
                secondary_snapshots=sec_snaps,
                variant_value_override=ov.outcome_value_usd if ov else None,
                variant_incentive_override=ov.incentive_cost_usd if ov else None,
            )
            ad_scope_metrics.append(m)

        pooled_ab = build_pooled_ab_comparisons(
            ab_res["ab_test_rows"], deliv_by_id, out_snaps, sec_snaps, request
        )

        # 5. Bounded LLM Tool Loop + Final Synthesis (tier-routed: fast vs strong)
        tier = "strong" if constraints.complexity_tier == "complex" else "fast"
        candidates_initial = evaluate_candidates(
            request, scopes, ad_scope_metrics, resolved_limits, constraints
        )
        opt_initial = optimize_allocations(
            request,
            candidates_initial,
            mutually_exclusive_reservations=constraints.mutually_exclusive_reservations,
        )
        test_feasibility = compute_test_feasibility(
            constraints.proposed_test_spec,
            float(opt_initial["unallocated_budget_usd"]),
        )

        peer_delivery_ids = {d["delivery_id"] for d in perf_res.get("peer_deliveries", [])}
        peer_outcomes = [
            s for s in out_res["latest_snapshots"] if s["delivery_id"] in peer_delivery_ids
        ]

        ads_by_id = perf_res.get("all_ads_by_id") or {a["ad_id"]: a for a in perf_res["ads"] + perf_res.get("peer_ads", [])}
        inspected_by_ad = {item["ad_id"]: item for item in inspected_creatives if "ad_id" in item}
        allow_proposed = bool(
            constraints.proposed_test_spec.test_requested
            or len(pooled_ab) > 0
            or constraints.creative_edit_or_brief_requested
        )

        synthesis_context = self._build_synthesis_prompt(
            request=request,
            brief=brief,
            scopes=scopes,
            client_ads=[a for a in perf_res["ads"] if a["ad_id"] in delivered_ad_ids],
            ad_scope_metrics=ad_scope_metrics,
            candidates=candidates_initial,
            optimization=opt_initial,
            limits_res=limits_res,
            pooled_ab=pooled_ab,
            video_segments=perf_res["video_segment_metrics"],
            inspected_creatives=inspected_creatives,
            peer_ads=perf_res.get("peer_ads", []),
            peer_deliveries=perf_res.get("peer_deliveries", []),
            peer_outcomes=peer_outcomes,
            test_feasibility=test_feasibility,
            test_requested=constraints.proposed_test_spec.test_requested,
            allow_proposed_comparison=allow_proposed,
            retrieved_source_ids=sorted(toolbelt.retrieved_source_ids),
        )

        if constraints.complexity_tier == "complex":
            synthesis, tool_trace = self.llm.run_tool_loop(
                case_id=request.case_id,
                purpose="synthesize_plan",
                system_prompt=self.system_prompt,
                user_prompt=synthesis_context,
                tool_schemas=TOOL_SCHEMAS,
                tool_executor=toolbelt.execute,
                final_schema=AgentSynthesisOutput,
                tier=tier,
            )
        else:
            synthesis = self.llm.generate_structured(
                case_id=request.case_id,
                purpose="synthesize_plan",
                system_prompt=self.system_prompt,
                user_prompt=synthesis_context,
                schema=AgentSynthesisOutput,
                tier=tier,
            )
            tool_trace = []

        # If LLM identified creative/market-blocked pairs (e.g. wrong parlour or crop issue), re-solve optimizer
        blocked = {(pair.ad_id, pair.scope_id) for pair in synthesis.blocked_pairs}
        candidates_final = evaluate_candidates(
            request, scopes, ad_scope_metrics, resolved_limits, constraints, blocked_pairs=blocked
        )
        opt_final = optimize_allocations(
            request,
            candidates_final,
            mutually_exclusive_reservations=constraints.mutually_exclusive_reservations,
        )
        if blocked:
            test_feasibility = compute_test_feasibility(
                constraints.proposed_test_spec,
                float(opt_final["unallocated_budget_usd"]),
            )

        plan_row = self._assemble_output_row(
            request=request,
            optimization=opt_final,
            ad_scope_metrics=ad_scope_metrics,
            synthesis=synthesis,
            test_feasibility=test_feasibility,
        )

        # 6. Verify & bounded self-repair loop
        report = verify_case_plan(
            request=request,
            plan=plan_row,
            candidates=candidates_final,
            retrieved_source_ids=toolbelt.retrieved_source_ids,
            excluded_source_ids=toolbelt.excluded_source_ids,
            scopes=scopes,
            delivered_ad_ids=delivered_ad_ids,
            proposed_test_requested=constraints.proposed_test_spec.test_requested,
            creative_edit_requested=constraints.creative_edit_or_brief_requested,
            allow_proposed_comparison=allow_proposed,
            mutually_exclusive_reservations=constraints.mutually_exclusive_reservations,
            ads_by_id=ads_by_id,
            inspected_creatives_by_ad=inspected_by_ad,
            pooled_ab=pooled_ab,
            ad_scope_metrics=ad_scope_metrics,
        )

        repair_history: list[list[str]] = []
        for repair_idx in range(self.llm.config.max_repair_attempts):
            if report.passed:
                break
            repair_history.append(list(report.errors))
            repair_prompt = (
                f"{synthesis_context}\n\n"
                f"VERIFIER FAILED ON ATTEMPT {repair_idx + 1} WITH ERRORS:\n"
                + json.dumps(report.errors)
                + "\nFix ONLY the issues flagged above while strictly keeping retrieved source_ids and numeric facts."
            )
            synthesis = self.llm.generate_structured(
                case_id=request.case_id,
                purpose=f"repair_{repair_idx + 1}",
                system_prompt=self.system_prompt,
                user_prompt=repair_prompt,
                schema=AgentSynthesisOutput,
                tier="strong",
            )
            blocked = {(p.ad_id, p.scope_id) for p in synthesis.blocked_pairs}
            candidates_final = evaluate_candidates(
                request, scopes, ad_scope_metrics, resolved_limits, constraints, blocked_pairs=blocked
            )
            opt_final = optimize_allocations(
                request,
                candidates_final,
                mutually_exclusive_reservations=constraints.mutually_exclusive_reservations,
            )
            test_feasibility = compute_test_feasibility(
                constraints.proposed_test_spec,
                float(opt_final["unallocated_budget_usd"]),
            )
            plan_row = self._assemble_output_row(
                request=request,
                optimization=opt_final,
                ad_scope_metrics=ad_scope_metrics,
                synthesis=synthesis,
                test_feasibility=test_feasibility,
            )
            report = verify_case_plan(
                request=request,
                plan=plan_row,
                candidates=candidates_final,
                retrieved_source_ids=toolbelt.retrieved_source_ids,
                excluded_source_ids=toolbelt.excluded_source_ids,
                scopes=scopes,
                delivered_ad_ids=delivered_ad_ids,
                proposed_test_requested=constraints.proposed_test_spec.test_requested,
                creative_edit_requested=constraints.creative_edit_or_brief_requested,
                allow_proposed_comparison=allow_proposed,
                mutually_exclusive_reservations=constraints.mutually_exclusive_reservations,
                ads_by_id=ads_by_id,
                inspected_creatives_by_ad=inspected_by_ad,
                pooled_ab=pooled_ab,
                ad_scope_metrics=ad_scope_metrics,
            )

        return {
            "row": plan_row,
            "verification": asdict(report),
            "repair_history": repair_history,
            "tool_trace": toolbelt.tool_call_log + tool_trace,
            "constraints": constraints.model_dump(),
            "retrieved_source_ids": sorted(toolbelt.retrieved_source_ids),
            "excluded_source_ids": sorted(toolbelt.excluded_source_ids),
        }

    def _assemble_output_row(
        self,
        *,
        request: MarketingRequest,
        optimization: dict[str, Any],
        ad_scope_metrics: list[dict[str, Any]],
        synthesis: AgentSynthesisOutput,
        test_feasibility: dict[str, Any],
    ) -> dict[str, Any]:
        dm_list: list[dict[str, Any]] = []
        for m in ad_scope_metrics:
            entry: dict[str, Any] = {
                "ad_variant_id": m["ad_id"],
                "scope": {"scope_id": m["scope_id"]},
                "spend_usd": m["spend_usd"],
                "qualifying_outcomes": m["qualifying_outcomes"],
                "primary": m["primary"].to_primary_dict(),
                "secondary": m["secondary"].to_secondary_dict(include_counts=True),
            }
            dm_list.append(entry)

        creatives_list = [
            {k: v for k, v in item.model_dump().items() if v is not None or k == "ad_variant_id"}
            for item in synthesis.creative_recommendations
        ]

        comp_list: list[dict[str, Any]] = []
        for item in synthesis.comparisons:
            obj: dict[str, Any] = {
                "status": item.status,
                "comparison_id": item.comparison_id,
                "arms": item.arms,
                "varied": item.varied,
                "held_fixed": item.held_fixed,
            }
            if item.status == "analyzed":
                obj["finding"] = item.finding or ""
            else:
                obj["decision_rule"] = item.decision_rule or ""
                if test_feasibility.get("estimated_cost_usd") is not None:
                    obj["estimated_cost_usd"] = test_feasibility["estimated_cost_usd"]
                    obj["available_for_test_usd"] = test_feasibility["available_for_test_usd"]
                    obj["fits_budget"] = test_feasibility["fits_budget"]
                elif item.estimated_cost_usd is not None:
                    obj["estimated_cost_usd"] = item.estimated_cost_usd
                    obj["available_for_test_usd"] = optimization["unallocated_budget_usd"]
                    obj["fits_budget"] = (
                        float(optimization["unallocated_budget_usd"]) + 1e-9 >= item.estimated_cost_usd
                    )
                if "fits_deadline" in test_feasibility:
                    obj["fits_deadline"] = test_feasibility["fits_deadline"]
            comp_list.append(obj)

        refs_list = [{"source_id": r.source_id, "detail": r.detail} for r in synthesis.evidence_refs]
        return {
            "case_id": request.case_id,
            "allocations_json": json.dumps(optimization["allocations"], separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": optimization["unallocated_budget_usd"],
            "decision_metrics_json": json.dumps(dm_list, separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(creatives_list, separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(comp_list, separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(refs_list, separators=(",", ":"), ensure_ascii=False),
            "rationale": synthesis.rationale.strip(),
        }

    def _build_synthesis_prompt(self, **kwargs: Any) -> str:
        # Serialize compact, deduplicated evidence packet for LLM reasoning
        req = kwargs["request"]
        metrics_clean = []
        scope_elig_map = {s["scope_id"]: bool(s["eligible"] == 1) for s in kwargs["scopes"]}
        cand_by_pair = {(c.ad_id, c.scope_id): c for c in kwargs["candidates"]}
        for m in kwargs["ad_scope_metrics"]:
            c_obj = cand_by_pair.get((m["ad_id"], m["scope_id"]))
            metrics_clean.append(
                {
                    "ad_id": m["ad_id"],
                    "scope_id": m["scope_id"],
                    "scope_eligible": scope_elig_map.get(m["scope_id"]),
                    "delivery_ids": m["delivery_ids"],
                    "delivery_dates": m["delivery_dates"],
                    "spend_usd": m["spend_usd"],
                    "impressions": m["impressions"],
                    "clicks": m["clicks"],
                    "ctr_pct": m["ctr_pct"],
                    "qualifying_outcomes": m["qualifying_outcomes"],
                    "funnel_events": m["funnel_events"],
                    "funnel_details": m["funnel_details"],
                    "measurement_definitions": m["measurement_definitions"],
                    "primary": m["primary"].to_primary_dict(),
                    "secondary": m["secondary"].to_secondary_dict(include_counts=True),
                    "secondary_settles_on": m["secondary_settles_on"],
                    "tolerance_threshold_count": m["tolerance_threshold_count"],
                    "pending_worst_case_evaluation": c_obj.pending_worst_case if c_obj else None,
                    "outcome_report_ids": m["outcome_report_ids"],
                    "secondary_report_ids": m["secondary_report_ids"],
                }
            )

        compact_scopes = [
            {
                "scope_id": s["scope_id"],
                "country": s["country"],
                "region": s["region"],
                "audience": s["audience"],
                "platform": s["platform"],
                "channel": s["channel"],
                "device": s["device"],
                "os": s["os"],
                "language": s["language"],
                "age_band": s["age_band"],
                "eligible": s["eligible"],
                "max_spend_usd": s["max_spend_usd"],
            }
            for s in kwargs["scopes"]
        ]

        opt_allocs = kwargs["optimization"]["allocations"]
        allocated_total = round(sum(float(a["allocation_usd"]) for a in opt_allocs), 2)
        verified_allocation_summary = {
            "budget_usd": req.budget_usd,
            "allocated_total_usd": allocated_total,
            "unallocated_budget_usd": kwargs["optimization"]["unallocated_budget_usd"],
            "allocation_meaning": (
                f"funded_placements holds NEW recommended spend (${allocated_total:.2f}) for this booking, "
                f"NOT already-spent budget (remaining unallocated=${kwargs['optimization']['unallocated_budget_usd']})."
            ),
            "funded_placements": [
                {
                    "ad_variant_id": a["ad_variant_id"],
                    "scope_id": a["scope"]["scope_id"],
                    "allocation_usd": a["allocation_usd"],
                    "primary": next(
                        (m["primary"] for m in metrics_clean if m["ad_id"] == a["ad_variant_id"] and m["scope_id"] == a["scope"]["scope_id"]),
                        None,
                    ),
                    "secondary": next(
                        (m["secondary"] for m in metrics_clean if m["ad_id"] == a["ad_variant_id"] and m["scope_id"] == a["scope"]["scope_id"]),
                        None,
                    ),
                    "pending_worst_case_evaluation": next(
                        (
                            m["pending_worst_case_evaluation"]
                            for m in metrics_clean
                            if m["ad_id"] == a["ad_variant_id"] and m["scope_id"] == a["scope"]["scope_id"]
                        ),
                        None,
                    ),
                }
                for a in opt_allocs
            ],
        }

        serializable = {
            "verified_allocation_summary": verified_allocation_summary,
            "request": {
                "case_id": req.case_id,
                "campaign_id": req.campaign_id,
                "question": req.question,
                "as_of": req.as_of,
                "decision_deadline": req.decision_deadline,
                "budget_usd": req.budget_usd,
                "objective": req.objective,
                "success_event": req.success_event,
                "outcome_value_usd": req.outcome_value_usd,
                "incentive_cost_usd": req.incentive_cost_usd,
                "secondary_metric": req.secondary_metric,
                "secondary_operator": req.secondary_operator,
                "secondary_limit_pct": req.secondary_limit_pct,
            },
            "brief": kwargs["brief"],
            "scopes": compact_scopes,
            "client_ads": [
                {
                    "ad_id": a["ad_id"],
                    "brand": a["brand"],
                    "ad_copy": a["ad_copy"],
                    "cta": a["cta"],
                    "media_paths": a["media_paths"],
                }
                for a in kwargs.get("client_ads", [])
            ],
            "ad_scope_metrics": metrics_clean,
            "candidates": [
                {
                    "ad_id": c.ad_id,
                    "scope_id": c.scope_id,
                    "effective_cap_usd": c.effective_cap_usd,
                    "is_eligible_for_funding": c.is_eligible_for_funding,
                    "ineligible_reason": c.ineligible_reason,
                    "is_indivisible_block": c.is_indivisible_block,
                    "reservation_price_usd": c.reservation_price_usd,
                    "projection": c.projection,
                    "pending_worst_case": c.pending_worst_case,
                }
                for c in kwargs["candidates"]
            ],
            "optimization": {
                "allocations": kwargs["optimization"]["allocations"],
                "unallocated_budget_usd": kwargs["optimization"]["unallocated_budget_usd"],
            },
            "limits": kwargs["limits_res"]["limits"],
            "pooled_ab_comparisons": kwargs["pooled_ab"],
            "video_segment_metrics": kwargs["video_segments"],
            "inspected_creatives": kwargs["inspected_creatives"],
            "peer_ads": kwargs["peer_ads"],
            "peer_deliveries": kwargs["peer_deliveries"],
            "peer_outcomes": kwargs["peer_outcomes"],
            "test_feasibility": kwargs["test_feasibility"],
            "test_requested": kwargs.get("test_requested", False),
            "allow_proposed_comparison": kwargs.get("allow_proposed_comparison", False),
            "retrieved_source_ids": kwargs["retrieved_source_ids"],
        }
        return (
            "Analyze this marketing request using the cutoff-filtered evidence packet below. "
            "All baseline DB tables up to as_of have already been retrieved into this packet; "
            "ONLY call retrieval tools (e.g. inspect_creative or get_secondary_reports) if you still need an uninspected creative or missing detail, "
            "otherwise reply with just 'READY' (do not draft JSON yet) so we move straight to final validated JSON synthesis.\n"
            "Requirements:\n"
            "1. Only cite actual database IDs present in retrieved_source_ids (e.g. case_*, scope_*, ad_*, delivery_*, outcome-report_*, secondary-report_*, ad-limit_*, ab-test_*, video-segment_*). NEVER use JSON wrapper field names such as 'ad_scope_metrics' or 'verified_allocation_summary' as source_ids.\n"
            "2. Include creative_recommendations ONLY when the request asks for a creative edit, opening change, copy/visual test, testable sentence, new creative brief, or flags a creative/crop/market/language violation (emit [] otherwise). Anchor edits on a funded/eligible delivered ad when available; for creative_recommendations[].reference on ad_X, ONLY quote text from client_ads[ad_X].ad_copy or ad_X's OWN inspected media/video_segments — NEVER borrow copy from a sibling ad (or omit reference if adding a net-new sentence). When an active ad_limit specifies an image crop percentage plus keeping supplied caption/CTA unchanged or excluding artwork/addresses, state BOTH the normalized crop percentage AND the required caption/CTA/exclusion conditions explicitly.\n"
            "3. Include comparisons ONLY when warranted: comparisons[].status MUST ALWAYS be strictly 'analyzed' or 'proposed' (NEVER output 'unconfounded_pending_settlement' or 'pending_verification' as status). Use status='analyzed' ONLY for real comparison_ids present in pooled_ab_comparisons (NEVER invent a comparison_id; if pooled_ab_comparisons is empty, emit NO analyzed comparison). Check pooled_ab_comparisons[].design_assessment: if 'unconfounded_pending_settlement' (design/roster held fixed while outcomes or secondary are pending), describe it in finding as pending/incomplete waiting for settlement — NEVER call an unconfounded pending test 'confounded'; reserve 'confounded' ONLY when is_confounded_design is true (e.g. scope/audience/roster confounding). ONLY emit status='proposed' when test_requested is true or pooled_ab_comparisons has a confounded/incomplete test needing a follow-up (emit [] when allow_proposed_comparison is false — NEVER invent unsolicited proposed tests on pure allocation/math requests). For a copy/creative edit test on ad_X, name the two arms descriptively such as ['Current ad_X copy', 'ad_X with <specific edit>'] and NEVER cite undelivered ad_ids; do NOT set estimated_cost_usd unless test prices are explicitly given.\n"
            "4. Populate blocked_pairs ONLY if creative copy/image/crop violates a scope/market/language/artwork restriction.\n"
            "5. Your rationale MUST strictly agree with verified_allocation_summary (funded_placements, allocated_total_usd, unallocated_budget_usd, and secondary.meets_limit). When allocated_total_usd > 0, state the newly allocated dollars clearly and NEVER claim 'no additional spend can be allocated'; never describe an option with remaining_capacity=0, max_spend=0, or future effective_on > as_of as currently funded or usable before cutoff. When evaluating a named reference/benchmark delivery_*, explicitly state any 'partial'/'incomplete' export limitation and whether its scope is eligible (eligible=1 vs eligible=0). When pending_worst_case_evaluation is present on a funded placement, you MUST explicitly write ALL of: the adjudicated/unresolved/denominator counts, 'best-case <X>%', 'worst-case <Y>%', '<operator> <limit>%', and maximum additional failures tolerated in BOTH evidence_refs and rationale.\n\n"
            + json.dumps(serializable, ensure_ascii=False, default=str)
        )
