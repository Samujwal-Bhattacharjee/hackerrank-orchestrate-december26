"""Deterministic verifier validating schemas, budget math, eligibility, limits, and cutoff safety."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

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


def _check_rationale_consistency(
    *,
    rationale: str,
    total_alloc: float,
    unalloc: float,
    budget_usd: float,
    cand_map: dict[tuple[str, str], CandidatePlacement],
    allocs: list[dict[str, Any]],
    pooled_ab: Optional[list[dict[str, Any]]] = None,
    comps: Optional[list[dict[str, Any]]] = None,
    refs: Optional[list[dict[str, Any]]] = None,
    ad_scope_metrics: Optional[list[dict[str, Any]]] = None,
    request: Optional[MarketingRequest] = None,
    scope_map: Optional[dict[str, dict[str, Any]]] = None,
) -> list[str]:
    """Catch rationale statements that directly contradict verified allocations, A/B classification, benchmarks, or thresholds."""
    errs: list[str] = []
    lower = rationale.lower()

    if total_alloc > 1e-6:
        contradictory_zero_phrases = (
            r"\bzero budget can be committed\b",
            r"\bno eligible ads? meet\b",
            r"\bno ads? meet the secondary\b",
            r"\bnone meet the secondary\b",
            r"\bno additional(?: eligible)? (?:spend|capacity|budget)(?: that)? (?:can be allocated|to allocate)\b",
            r"\bis currently funded at\b",
            r"\bentire campaign budget\b.{0,30}\bunallocated\b",
            r"\btotal campaign budget\b.{0,30}\bunallocated\b",
            r"\bfull budget\b.{0,30}\bunallocated\b",
            r"\b0(?:\.0+)?\s+allocated\b",
        )
        for pat in contradictory_zero_phrases:
            if re.search(pat, lower):
                errs.append(
                    f"Rationale contradicts non-empty allocations (${total_alloc:.2f} allocated): matched '{pat}'"
                )
        # Check if rationale claims the full budget_usd is unallocated (e.g., "leaving ... $171 unallocated" when total_alloc > 0)
        budget_int = int(round(budget_usd))
        if abs(budget_usd - budget_int) < 1e-6 and abs(unalloc - budget_usd) > 1e-4:
            if re.search(
                rf"\b(?:leaving|leaves)\b[^.]{{0,45}}(?:usd\s*|\$){budget_int}(?:\.0+)?\s+(?:usd\s+)?unallocated\b"
                rf"|\b(?:leaving|leaves)\s+{budget_int}(?:\.0+)?\s+(?:usd\s+)?unallocated\b",
                lower,
            ):
                errs.append(
                    f"Rationale claims full budget ${budget_int} is unallocated, contradicting actual unallocated=${unalloc:.2f}"
                )

        # Check funded candidates aren't described as failing secondary threshold in rationale
        for a in allocs:
            ad_id = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id")
            if ad_id and sid and (ad_id, sid) in cand_map:
                if re.search(
                    rf"\b{re.escape(ad_id.lower())}\b[^.]{{0,80}}\bfails?\s+the\s+(?:quality|secondary)\s+(?:threshold|limit|floor|cap)\b",
                    lower,
                ):
                    errs.append(
                        f"Rationale claims funded ad '{ad_id}' fails the secondary threshold, contradicting verified meets_limit=True"
                    )
    elif budget_usd > 0:
        if re.search(r"\ballocated\s+\$?[1-9]\d*(?:\.\d+)?\s+to\s+ad_\d+\b", lower):
            errs.append("Rationale claims a rollout allocation was funded when allocations_json is empty")

    # Distinguish pending/incomplete A/B comparison from confounded design
    if pooled_ab:
        has_confounded_ab = any(c.get("is_confounded_design") for c in pooled_ab)
        has_clean_pending_ab = any(
            c.get("is_pending_settlement") and not c.get("is_confounded_design")
            for c in pooled_ab
        )
        if has_clean_pending_ab and not has_confounded_ab:
            if re.search(r"\bconfound(?:ed|ing)\b", lower) and not re.search(
                r"\bnot\s+confound(?:ed|ing)\b", lower
            ):
                errs.append(
                    "Rationale mislabels an unconfounded pending A/B comparison as 'confounded'."
                )
            for comp in comps or []:
                finding = str(comp.get("finding") or "").lower()
                if comp.get("status") == "analyzed" and re.search(r"\bconfound(?:ed|ing)\b", finding) and not re.search(r"\bnot\s+confound(?:ed|ing)\b", finding):
                    errs.append(
                        f"Analyzed comparison '{comp.get('comparison_id')}' mislabels a clean pending test as 'confounded'."
                    )

    # Ensure funded pending worst-case exceptions explicitly document best/worst case & threshold
    refs_text = " ".join(str(r.get("detail") or "") for r in (refs or [])).lower()
    combined_expl = f"{lower} {refs_text}"
    for a in allocs:
        ad_id = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        cand = cand_map.get((ad_id, sid)) if ad_id and sid else None
        if cand and cand.pending_worst_case:
            pw = cand.pending_worst_case
            if "worst" not in combined_expl or "best" not in combined_expl:
                errs.append(
                    f"Funded pending worst-case exception for ({ad_id}, {sid}) must document both best-case and worst-case rates in rationale/evidence_refs."
                )
            limit_str = f"{pw['limit_pct']:g}%"
            if str(pw["operator"]) not in combined_expl and limit_str not in combined_expl and f"{pw['limit_pct']:.0f}%" not in combined_expl:
                errs.append(
                    f"Funded pending worst-case exception for ({ad_id}, {sid}) must document threshold {pw['operator']} {limit_str}."
                )

    # Ensure named partial-export / ineligible benchmark deliveries are explained explicitly
    if request and ad_scope_metrics:
        q_low = (request.question or "").lower()
        ref_dids = re.findall(r"\bdelivery_\d+\b", q_low)
        if ref_dids and any(k in q_low for k in ("benchmark", "reference", "extract")):
            for rdid in ref_dids:
                for m in ad_scope_metrics:
                    if rdid in (m.get("delivery_ids") or []):
                        mdefs = " ".join(str(x) for x in (m.get("measurement_definitions") or [])).lower()
                        if ("partial" in mdefs or "incomplete" in mdefs) and not any(
                            k in lower for k in ("partial", "incomplete")
                        ):
                            errs.append(
                                f"Rationale omits partial/incomplete limitation for benchmark delivery '{rdid}'."
                            )
                        sc = (scope_map or {}).get(m["scope_id"]) or {}
                        if sc.get("eligible") == 0 and not any(
                            k in lower for k in ("ineligible", "not eligible", m["scope_id"].lower())
                        ):
                            errs.append(
                                f"Rationale omits ineligible scope status for benchmark delivery '{rdid}' ({m['scope_id']})."
                            )

    return errs


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def _check_creative_grounding(
    *,
    creatives: list[dict[str, Any]],
    ads_by_id: Optional[dict[str, dict[str, Any]]],
    inspected_creatives_by_ad: Optional[dict[str, dict[str, Any]]],
) -> list[str]:
    """Ensure creative recommendations cite the ad_variant_id's own copy or media, never a sibling ad's copy."""
    if not ads_by_id:
        return []
    errs: list[str] = []
    # Build sibling campaign ad copy sentences (>= 18 chars normalized) for cross-ad borrow detection
    sibling_sentences: list[tuple[str, str]] = []
    for oid, oad in ads_by_id.items():
        if oad.get("ad_source") != "campaign" or not oad.get("ad_copy"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n+", str(oad["ad_copy"])):
            ns = _norm_text(sent)
            if len(ns) >= 18:
                sibling_sentences.append((oid, ns))

    for rec in creatives:
        aid = rec.get("ad_variant_id")
        if aid is None:
            continue
        if aid not in ads_by_id:
            errs.append(f"Creative recommendation references unknown ad_variant_id '{aid}'")
            continue
        ad_obj = ads_by_id[aid]
        own_copy = str(ad_obj.get("ad_copy") or "").strip()
        own_copy_norm = _norm_text(own_copy)

        own_media_texts: list[str] = []
        if inspected_creatives_by_ad and aid in inspected_creatives_by_ad:
            va = inspected_creatives_by_ad[aid].get("visual_analysis") or {}
            if va.get("visual_summary"):
                own_media_texts.append(str(va["visual_summary"]))
            for t in va.get("on_screen_text") or []:
                own_media_texts.append(str(t))
            for sc in va.get("timestamp_scenes") or []:
                if isinstance(sc, dict) and sc.get("scene_summary"):
                    own_media_texts.append(str(sc["scene_summary"]))
        own_media_norm = _norm_text(" ".join(own_media_texts))

        ref = str(rec.get("reference") or "").strip()
        if not ref:
            continue
        ref_norm = _norm_text(ref)
        if not ref_norm:
            continue

        # Check if reference borrowed copy from a sibling campaign ad that is NOT in this ad's own copy or media
        for other_id, sib_sent_norm in sibling_sentences:
            if other_id == aid:
                continue
            if sib_sent_norm in ref_norm and sib_sent_norm not in own_copy_norm and sib_sent_norm not in own_media_norm:
                errs.append(
                    f"Creative recommendation for '{aid}' borrows ad_copy from sibling ad '{other_id}': {ref!r}"
                )
                break

        # If element targets copy or CTA and source_id is the same ad (or omitted), verify reference in own copy/CTA/media
        elem = str(rec.get("element") or "").lower()
        src_id = rec.get("source_id")
        own_cta_norm = _norm_text(str(ad_obj.get("cta") or ""))
        is_timestamp = bool(re.search(r"\d{1,2}:\d{2}|\d+(?:\.\d+)?s\b", ref))
        is_media_path = "media/" in ref
        if (
            any(k in elem for k in ("copy", "caption", "headline", "sentence"))
            and (src_id is None or src_id == aid)
            and not is_timestamp
            and not is_media_path
            and len(ref_norm) >= 12
        ):
            if own_copy_norm and ref_norm not in own_copy_norm and (not own_media_norm or ref_norm not in own_media_norm):
                errs.append(
                    f"Creative recommendation reference for '{aid}' ({ref!r}) does not appear in '{aid}' own ad_copy or inspected media."
                )
        if elem == "cta" and (src_id is None or src_id == aid) and not is_timestamp and not is_media_path:
            allowed_cta_text = " ".join(x for x in (own_cta_norm, own_copy_norm, own_media_norm) if x)
            if ref_norm not in allowed_cta_text:
                errs.append(
                    f"Creative recommendation CTA reference for '{aid}' ({ref!r}) does not appear in '{aid}' own CTA ({ad_obj.get('cta')!r}), ad_copy, or inspected media."
                )

    return errs


def verify_case_plan(
    *,
    request: MarketingRequest,
    plan: dict[str, Any],
    candidates: list[CandidatePlacement],
    retrieved_source_ids: set[str],
    excluded_source_ids: set[str],
    scopes: list[dict[str, Any]],
    delivered_ad_ids: Optional[set[str]] = None,
    proposed_test_requested: bool = False,
    creative_edit_requested: bool = False,
    allow_proposed_comparison: Optional[bool] = None,
    mutually_exclusive_reservations: bool = False,
    ads_by_id: Optional[dict[str, dict[str, Any]]] = None,
    inspected_creatives_by_ad: Optional[dict[str, dict[str, Any]]] = None,
    pooled_ab: Optional[list[dict[str, Any]]] = None,
    ad_scope_metrics: Optional[list[dict[str, Any]]] = None,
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
            if cand.is_indivisible_block and cand.reservation_price_usd is not None:
                if abs(amt_f - float(cand.reservation_price_usd)) > 1e-4:
                    errors.append(
                        f"Partial allocation {amt_f} not allowed for indivisible block ({ad_id}, {scope_id}) quoted at {cand.reservation_price_usd}"
                    )

    if mutually_exclusive_reservations and len(allocs) > 1:
        errors.append(
            f"Multiple allocations ({len(allocs)}) violate at-most-one mutually exclusive reservation constraint."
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

    # 4. comparisons_json schema, arm grounding, & test budget reconciliation check
    comps = parsed.get("comparisons_json", [])
    has_proposed_comp = False
    for comp in comps:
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
            has_proposed_comp = True
            if comp.get("comparison_id") is not None or not comp.get("decision_rule"):
                errors.append(
                    f"Proposed comparison must have comparison_id=null and decision_rule: {comp}"
                )
            if "available_for_test_usd" in comp and comp["available_for_test_usd"] is not None:
                if abs(float(comp["available_for_test_usd"]) - unalloc) > 1e-4:
                    errors.append(
                        f"Comparison available_for_test_usd ({comp['available_for_test_usd']}) != unallocated_budget_usd ({unalloc})"
                    )
            arms = comp.get("arms") or []
            if len(arms) < 2:
                errors.append(f"Proposed comparison must specify 2 arms: {comp}")
            if delivered_ad_ids is not None:
                for arm in arms:
                    if not isinstance(arm, str):
                        continue
                    referenced_ads = re.findall(r"\bad_\d+\b", arm)
                    undelivered = [aid for aid in referenced_ads if aid not in delivered_ad_ids]
                    if undelivered:
                        errors.append(
                            f"Proposed comparison arm '{arm}' references undelivered ad(s) {undelivered}; describe the edited variant relative to the delivered ad instead."
                        )
                if len(arms) == 2 and all(
                    isinstance(a, str) and re.fullmatch(r"ad_\d+", a.strip()) for a in arms
                ):
                    errors.append(
                        f"Proposed comparison arms {arms} should describe the control vs modified variant rather than bare ad IDs."
                    )

    if proposed_test_requested and not has_proposed_comp:
        errors.append(
            "Request asked to propose/sketch/write a testable creative or follow-up experiment, so comparisons_json must include a status='proposed' comparison."
        )
    if allow_proposed_comparison is False and has_proposed_comp:
        errors.append(
            "Unsolicited status='proposed' comparison generated when neither the request nor an existing A/B test called for a test."
        )

    # 5. creative_recommendations_json citation & grounding check
    creatives = parsed.get("creative_recommendations_json", [])
    if creative_edit_requested and not creatives:
        errors.append(
            "Request asked for a creative/copy edit or testable wording, so creative_recommendations_json must include the proposed change."
        )
    for rec in creatives:
        sid_ref = rec.get("source_id")
        if sid_ref:
            if sid_ref in excluded_source_ids:
                errors.append(f"LEAKAGE DETECTED: creative_recommendation cites post-cutoff source_id '{sid_ref}'")
            if sid_ref not in retrieved_source_ids:
                errors.append(f"Unsupported creative_recommendation source_id '{sid_ref}'")
    errors.extend(
        _check_creative_grounding(
            creatives=creatives,
            ads_by_id=ads_by_id,
            inspected_creatives_by_ad=inspected_creatives_by_ad,
        )
    )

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

    # 7. rationale check & consistency
    rationale = (plan.get("rationale") or "").strip()
    if not rationale:
        errors.append("rationale must be non-empty")
    else:
        errors.extend(
            _check_rationale_consistency(
                rationale=rationale,
                total_alloc=total_alloc,
                unalloc=unalloc,
                budget_usd=float(request.budget_usd),
                cand_map=cand_map,
                allocs=allocs,
                pooled_ab=pooled_ab,
                comps=comps,
                refs=refs,
                ad_scope_metrics=ad_scope_metrics,
                request=request,
                scope_map=scope_map,
            )
        )

    return VerificationReport(
        case_id=request.case_id,
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )

