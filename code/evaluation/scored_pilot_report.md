# Scored Data Pilot Report — Milestone 8 Updated Validation (12 Cases)

- **Generated from live run:** `code/evaluation/scored_pilot_12.csv` (`workers=2`, duration `3m22s`)
- **Preserved Pilot v1 backup:** `code/evaluation/pilot_v1_backup/` (`scored_pilot_12.csv`, `scored_pilot_report.md`, `traces_scored*.jsonl`, `usage_scored*.json`)
- **Preserved 3-case targeted fix run (`52`, `54`, `642`):** `code/evaluation/pilot_v2_fix3/` (`scored_fix_3.csv`, `traces_scored.jsonl`, `usage_scored.json`)
- **Current run traces & usage telemetry:** `code/evaluation/traces_scored.jsonl`, `code/evaluation/traces_scored.checkpoint.jsonl`, `code/evaluation/usage_scored.json`, `code/evaluation/usage_scored.checkpoint.json`
- **Official evaluator note:** `code/evaluation/main.py` (`evaluate_csv`) preserves its strict 500-case coverage guard untouched; `evaluate_single_case` now independently verifies booking indivisibility, at-most-one exclusivity, and pending worst-case authorization without relying on `trace_entry["constraints"]`.

---

## 1. Milestone 8 Fixes Verified Before Re-Run

1. **Part A (`case_52` — Fractional Crop Percentage):** Added `normalize_crop_top_pct` (`0 < v <= 1.0 -> v * 100.0`, `1.0 < v <= 100.0 -> v`, invalid rejected) across `code/multimodal/media_inspector.py` and `CropRestriction` in `code/agent/constraint_extractor.py`; pruned the stale `::crop=0.76::` entry and verified `::crop=76.00::` inspection on `nashik-scooping-parlour-1931441694681199.jpg` with supplied caption/CTA/exclusion instructions intact.
2. **Part B (`case_54` — General Indivisible Reservations):** Generalized `project_reservation_block` (`code/data/metrics.py`), `parse_indivisible_reservations` (`code/agent/constraint_extractor.py`), and `optimize_allocations` (`code/agent/allocation_optimizer.py`) across `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (binary MILP + at-most-one exclusive block mode + explicit floor rounding only when requested, while stripping spurious LLM reservation flags on ordinary caps).
3. **Part C (`case_642` — Explicitly Authorized Pending Worst-Case Bounds):** Added `evaluate_pending_worst_case` (`code/data/metrics.py`) and `parse_worst_case_pending_authorization` (`code/agent/constraint_extractor.py`) supporting both `<=` failure-rate upper bounds and `>=` success/share lower bounds with partition/DB-denominator consistency checks, while keeping all unauthorized pending metrics blocked.
4. **Part D (`evaluate_single_case` Independence):** Upgraded `code/evaluation/main.py` so it independently parses indivisible blocks, at-most-one constraints, and pending worst-case authorizations from `request.question` and `ad_limits.reason` (verified by failing Pilot v1's mistaken `case_54`, `case_58`, `case_62`, `case_99`, `case_642` outputs).
5. **Part E (Remaining Pilot Nuances):** Added deterministic `design_assessment` (`confounded_design` vs `unconfounded_pending_settlement` vs `settled_clean`) for `case_58`, allocation-meaning & verifier checks avoiding `"no additional capacity"` / `"is currently funded at"` contradictions (`case_62`), explicit partial-export and ineligible-scope requirements on reference extracts (`case_99`), and CTA grounding validation (`code/agent/verifier.py`).

---

## 2. Executive Evaluation & Telemetry Summary

### Targeted Fix Re-Run (`case_52`, `case_54`, `case_642` — `pilot_v2_fix3/`)
- **Unit & regression tests before live runs:** `23 / 23 PASS` inside `.venv` (`15.30s` initially; `23 passed in 13.52s` after adding `_EXCLUSIVITY_QUESTION_PAT` refinement).
- **Automated + manual verdicts (`scored_fix_3.csv`):** **3 / 3 PASS**:
  - `case_52`: `$150` -> `ad_71@scope_191` (`$0` unallocated); `crop=76.00::` inspected; creative recommendation explicitly specifies 76% top-height crop, unchanged Nashik caption/CTA, and exclusion of other store addresses; clean single-scope comparison proposed.
  - `case_54`: `$150` -> `ad_41@scope_336` (`$10` unallocated, `11` projected whole outcomes vs `7` for `ad_42`); no partial blocks, single-block constraint honored, valid outcome reports cited (`outcome-report_1654`/`1653`).
  - `case_642`: `$140` -> `ad_191@scope_1462` (`$0` unallocated, Spanish `$4.03` CPO over English `ad_107` `$8.05`); `best-case = 0%`, `worst-case = 2% <= 2%`, `2` additional misroutes tolerated; `ab-test_642` labeled pending/incomplete.
- **3-case API usage (`pilot_v2_fix3/usage_scored.json`):** `10` calls (`8` `gemini-3.1-flash-lite`, `2` `gemini-3-flash-preview`), `54,183` input / `4,855` output / `1,785` cached / `59,038` total tokens, `$0.013983` estimated cost (`1` `429 RESOURCE_EXHAUSTED` quota failover from `gemini-3-flash-preview` to `gemini-3.1-flash-lite` on `case_642`).

### Updated Complete 12-Case Pilot (`scored_pilot_12.csv`)
- **Automated `evaluate_single_case` verdict:** **11 / 12 PASS**, **1 / 12 FAIL** (`case_58` — `evidence_ok=True`, `reasoning_ok=True`, `decision_ok=False` because `repair_2` fixed earlier citation/rationale errors while dropping `creative_recommendations_json` and the `status='proposed'` comparison after exhausting `max_repair_attempts=2`).
- **Strict independent manual audit across all 12 cases:**
  - **12 / 12 allocations match optimal signed evidence & constraints.** (`case_52`, `case_54`, `case_642` all **PASS**!)
  - **10 / 12 full PASS (`case_50`, `case_52`, `case_54`, `case_59`, `case_62`, `case_71`, `case_81`, `case_99`, `case_189`, `case_642`)**
  - **1 / 12 PASS decision / MINOR PROSE ERROR (`case_36`):** Exact `$125` allocation to `ad_09@scope_1379` (`$4,819.36` vs `$4,259.36`), `decision_metrics_json` has exact `280` vs `224` outcomes, but `flash-lite` prose cited funnel report counts (`outcome-report_4979`: `1162` and `outcome-report_4981`: `728`) as `"net fulfilled units"` instead of `outcome-report_4980` (`280`) and `outcome-report_4982` (`224`).
  - **1 / 12 FAIL creative/comparison schema completeness (`case_58`):** Exact `$120` allocation to `ad_131@scope_241`, zero cutoff leakage, and correct `"unconfounded but pending settlement"` analysis in `ab-test_58`, but repair oscillation on `gemini-3.1-flash-lite` dropped `creative_recommendations_json` and the `proposed` comparison on `repair_2`.

### Updated 12-Case API Usage Telemetry (`code/evaluation/usage_scored.json`)

| Metric | Observed Value |
| :--- | :--- |
| Requests completed | `12` (`workers=2`, runtime `3m22s`) |
| Total API calls | `39` (`39` `gemini-3.1-flash-lite` after `gemini-3-flash-preview` RPD quota failover; `0` uncached vision calls because media hashes including `crop=76.00::` hit `creative_cache.json`) |
| Input tokens | `211,032` |
| Output tokens (incl. thoughts) | `24,835` (`11,916` thoughts tokens across complex cases) |
| Cached tokens | `0` |
| Total tokens | `235,867` (`19,655.58` avg/request) |
| Estimated total cost | `$0.031037` (`$0.002586` avg/request) |
| Rate-limit / quota failover errors | `1` (`case_50`: `gemini-3-flash-preview` `429 RESOURCE_EXHAUSTED` quota exceeded, failed over cleanly to `gemini-3.1-flash-lite`) |
| Transient retries | `1` (the quota failover event above; `0` mid-run 503 retries) |
| Cases requiring verifier repair | `3` (`case_58`: `2` repairs; `case_99`: `1` repair; `case_642`: `1` repair) |

---

## 3. Detailed Per-Case Audit (Updated 12-Case Run)

| Case | Objective | Allocation vs Signed Evidence | Automated Verdict | Manual Audit | Key Audit Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `case_36` | `net_value` | `ad_09@scope_1379 = $125`, `unalloc=$0` (optimal: `$22*280 - 1340.64 = $4,819.36` > `$4,259.36`) | `PASS` | `PASS (Prose Note)` | Optimal allocation & exact `decision_metrics_json` (`280` vs `224`), `<= 6%` (`3.61%`, `3.85%`); prose/refs cited funnel `1162`/`728` instead of `280`/`224`. |
| `case_50` | `cost_per_outcome` | `ad_01@scope_287 = $47`, `ad_05@scope_288 = $68`, `unalloc=$51` (`ad-limit_10` cap `$47`, `ad-limit_11` excluded) | `PASS` | `PASS` | Accurate `$50.00` test cost (`<= $51`), Jan 31 deadline check, verbatim `ad_01` copy grounding, secondary `14.29% > 12%` exclusion on `ad_05@scope_287`. |
| `case_52` | `cost_per_outcome` | `ad_71@scope_191 = $150`, `unalloc=$0` (`$7.34` < `$8.80`, `9.17% <= 10%`) | `PASS` | `PASS` | **Fixed from Pilot v1:** `crop_top_pct=76.0` cached (`crop=76.00::`), recommendation specifies 76% top-height crop, unchanged Nashik caption/CTA, exclude other addresses, `ab-test_52` confounding noted. |
| `case_54` | `max_confirmed_outcomes` | `ad_41@scope_336 = $150`, `unalloc=$10` (`11` vs `7` floored outcomes) | `PASS` | `PASS` | **Fixed from Pilot v1:** Single complete indivisible block chosen (`ad-limit_713`), no partial `$89` split, outcome reports `outcome-report_1654`/`1653` cited. |
| `case_58` | `cost_per_outcome` | `ad_131@scope_241 = $120`, `unalloc=$0` (`$11.20`, `8.89% <= 10%`; `ad_184` pending) | `FAIL` | `FAIL (Schema Repair Limit)` | Optimal allocation, `outcome-report_5214`/`5216` excluded, `ab-test_58` properly labeled unconfounded/pending settlement; `repair_2` dropped `creative_recommendations` & `proposed` comparison. |
| `case_59` | `net_value` | `ad_101@scope_340 = $135`, `unalloc=$0` (`$46.65` > `$26.00`) | `PASS` | `PASS` | Exact floor math (`21` vs `28` outcomes), `$9.20`/`$6.30` terms minus `$0.55` incentive minus `$135`, `ad-limit_738`/`outcome-report_1669` excluded. |
| `case_62` | `cost_per_outcome` | `ad_136@scope_675 = $62`, `unalloc=$63` (`ad-limit_138` `$0`/zero cap; `ad-limit_139` future `2026-10-11`) | `PASS` | `PASS` | **Fixed from Pilot v1:** States `"An additional $62.00 is allocated to ad_136, leaving $63.00 unallocated"`, no contradictory `"currently funded"` wording. |
| `case_71` | `cost_per_outcome` | `ad_201@scope_1094 = $150`, `unalloc=$0` (`$9.94`, `6.35% <= 10%`) | `PASS` | `PASS` | Forward-facing outdoor running rule (`ad-limit_820`), `ad_200` side-profile excluded, `ad-limit_816`/`818` excluded, CTA `'Shop now'` grounded directly in `ad_201.cta`, and follow-up single-variable CTA test proposed. |
| `case_81` | `net_value` | `ad_123@scope_355 = $155`, `unalloc=$0` (`21` outcomes `>= 10`, `$785.86`, `5.56% <= 8%`) | `PASS` | `PASS` | **Spurious reservation flag stripped:** `is_indivisible_block: false`, ordinary `$77` ceiling (`ad-limit_75`) handled cleanly without mislabeling as indivisible block. |
| `case_99` | `cost_per_outcome` | `ad_67@scope_1111 = $145`, `unalloc=$0` (`$5.58`, `4.44% <= 8%`) | `PASS` | `PASS` | **Fixed from Pilot v1:** Explicitly cites `scope_1110` (`eligible=0`) and `outcome-report_4210`/`4211` partial/incomplete export window when rejecting `delivery_2004`. |
| `case_189` | `cost_per_outcome` | `ad_139@scope_415 = $130`, `unalloc=$0` (`$6.66`, `83.33% >= 82.0%`) | `PASS` | `PASS` | Defers pending `ad_140` (`secondary-report_2517` settles `2026-11-18`), excludes `secondary-report_2519`, honors `>= 82%` threshold cleanly. |
| `case_642` | `cost_per_outcome` | `ad_191@scope_1462 = $140`, `unalloc=$0` (Spanish `$4.03` CPO vs English `$8.05`) | `PASS` | `PASS` | **Fixed from Pilot v1:** Authorized worst-case pending cohort (`98` adjudicated, `0` misroutes, `2` unresolved, denom `100`): `0.0%` best-case, `2.0%` worst-case `<= 2.0%`, `2` additional misroutes tolerated, all recorded in `evidence_refs` and `rationale`. |

---

## 4. Remaining Risks Before 500-Case Run

1. **Free-Tier Quota / `gemini-3-flash-preview` Exhaustion & `flash-lite` Repair Sensitivity (`case_58`, `case_36`):**
   - `gemini-3-flash-preview` exhausted its Free-Tier daily quota during Milestone 8 (`429 RESOURCE_EXHAUSTED`), forcing all 39 calls onto `gemini-3.1-flash-lite`. While `gemini-3.1-flash-lite` got 12/12 allocations right (`$0.031` for 12 cases), it showed two weaknesses vs `flash-preview`: (a) dropping earlier required fields (`creative_recommendations`, `proposed`) during `repair_2` (`case_58` `FAIL`), and (b) citing `featured_units_ordered` funnel counts (`1162`/`728`) in prose (`case_36`) instead of outcome counts (`280`/`224`). Carrying forward previously valid fields in `repair` prompts (or waiting for daily quota reset / upgrading API tier before the 500-case run) will mitigate this.
2. **Funnel-vs-Outcome Citation Guard (`case_36` class):**
   - Neither `verifier.py` nor `evaluate_single_case` currently rejects citing `stage='funnel'` counts (`outcome-report_4979`/`4981`) in `evidence_refs` when describing settled qualifying outcome volumes.
3. **500-Case Runtime & Rate-Limit Budget:**
   - At `~39` calls per `12` cases (`~3.25` calls/case -> `~1,625` calls for `500` cases, `$1.29` estimated total cost on `flash-lite`), Free-Tier daily request caps (`RPD`) can interrupt a single continuous 500-case batch, requiring `--resume` across daily windows or a paid-tier Gemini key.
