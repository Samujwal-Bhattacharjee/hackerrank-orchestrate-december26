# Scored Data Pilot Report (12 Representative Cases)

- **Generated from live run:** `code/evaluation/scored_pilot_12.csv`
- **Traces preserved:** `code/evaluation/traces_scored.jsonl`, `code/evaluation/traces_scored.checkpoint.jsonl`
- **Usage telemetry preserved:** `code/evaluation/usage_scored.json`, `code/evaluation/usage_scored.checkpoint.json`
- **Official evaluator note:** `code/evaluation/main.py` (`evaluate_csv`) retains its strict 500-case coverage guard untouched; each pilot row was audited using `evaluate_single_case` plus a full independent DB/NL verification across all 11 Task 3 criteria.

---

## 1. Selected Pilot Cases & Selection Rationale

All 12 selected cases come from **12 distinct campaigns** and collectively cover all 10 required dimensions:

| Case ID | Campaign | Primary Objective | Secondary Constraint | Selection Reason / Stress Dimensions |
| :--- | :--- | :--- | :--- | :--- |
| `case_36` | `campaign_02` (Target) | `net_value` | `<= 6.0%` | `net_value` with empty CSV `outcome_value_usd`/`incentive_cost_usd`, variant-specific contribution overrides (`$22` for `ad_09`, `$25` for `ad_11`) in NL. |
| `case_50` | `campaign_01` (IKEA) | `cost_per_outcome` | `<= 12.0%` | Scope caps (`$99`/`$68`), ad cap (`$47`), post-cutoff `ad_limits` exclusion (`ad-limit_11`), and proposed NYC test pricing (`$22*2 + $6 = $50`) + deadline day-0 math (`2026-01-28` to `2026-01-31`). |
| `case_52` | `campaign_16` (Amul) | `cost_per_outcome` | `<= 10.0%` | Creative crop restriction (`top 76%` of height, caption/CTA unchanged, exclude another store address), image inspection, confounded A/B test (`ab-test_52` mixing ineligible `scope_193` + open countertop QR note), ineligible scopes. |
| `case_54` | `campaign_09` (Samsung) | `max_confirmed_outcomes` | `<= 10.0%` | `max_confirmed_outcomes`, mutually exclusive indivisible block quotes (`$150` vs `$71`, no partial blocks) with floor rounding, superseded provisional quote (`ad-limit_714`), replaced outcome snapshot (`outcome-report_1654`), video ads. |
| `case_58` | `campaign_28` (LinkedIn) | `cost_per_outcome` | `<= 10.0%` | Pending outcome settlement (`outcome-report_5213`/`5215` `count=None` vs duplicate browser-session funnel rows `1452`/`1454`), post-cutoff exclusions (`outcome-report_5214`/`5216`), A/B readout (`ab-test_58`). |
| `case_59` | `campaign_22` (CHAGEE) | `net_value` | `<= 8.0%` | `net_value` with `incentive_cost_usd=$0.55`, per-ad contribution terms in `ad_limits` (`$9.20` vs `$6.30`), mutually exclusive full-budget `$135` reservations with floor rounding, post-cutoff exclusions (`ad-limit_738`, `outcome-report_1669`), carousel media. |
| `case_62` | `campaign_29` (Cursor) | `cost_per_outcome` | `<= 12.0%` | Capacity limits (`remaining_capacity=0`, `max_spend_usd=0.0` local capacity vs `$62` backup capacity) + future `effective_on=2026-10-11` after `as_of=2026-10-07` and deadline `2026-10-10`. |
| `case_71` | `campaign_25` (JBL) | `cost_per_outcome` | `<= 10.0%` | Multimodal video + `video_segment_metrics` (`400–4400ms` walking vs `31700–35800ms` running) matched against signed handoff rule (`ad-limit_820`), completed trial (`ab-test_71`), post-cutoff exclusions (`ad-limit_816`/`818`), follow-up single-variable A/B test proposal. |
| `case_81` | `campaign_26` (Bose) | `net_value` | `<= 8.0%` | Standard `outcome_value_usd=$42.0` `net_value`, ad spending cap (`$77` on `ad_124` out of `$155`), and minimum confirmed outcomes gate (`Require at least 10 confirmed outcomes before funding an unproven option`). |
| `case_99` | `campaign_15` (Red Bull) | `cost_per_outcome` | `<= 8.0%` | `delivery_2004` past reference benchmark check (`partial` export funnel rows only, no outcome/secondary reports, `scope_1110` `eligible=0`), plus video creatives and `scope_1112` ineligibility. |
| `case_189` | `campaign_30` (GitHub) | `cost_per_outcome` | `>= 82.0%` | `>=` secondary threshold (`>= 82.0%`), pending latest secondary audit (`secondary-report_2517` `settles_on=2026-11-18`) requiring explicit deferral, post-cutoff exclusion (`secondary-report_2519`). |
| `case_642` | `campaign_23` (Stripe) | `cost_per_outcome` | `<= 2.0%` | Multi-language (`en-US` vs `es-US`) A/B test (`ab-test_642`) on shared video, fixed 100-checkout unresolved cohort uncertainty math (`98 adjudicated, 0 misroutes, 2 unresolved -> best=0%, worst=2%`), NL authorization rule requiring worst-case `<= 2%`. |

---

## 2. Executive Evaluation & Telemetry Summary

- **Automated `evaluate_single_case` verdict:** **12 / 12 PASS** (schema validity, zero post-cutoff leakage across all 11 excluded IDs, valid source citations, exact numerical agreement in `decision_metrics_json`, budget conservation, and zero runtime repair loops).
- **Strict independent manual audit verdict (all 11 Task 3 criteria):**
  - **9 PASS** (`case_36`, `case_50`, `case_59`, `case_71`, `case_81`, `case_189`; plus 3 `PASS` with minor narrative/terminology notes: `case_58`, `case_62`, `case_99`)
  - **1 PARTIAL FAIL — Creative Crop Scale Bug** (`case_52`: correct `$150` allocation to `ad_71` and correct `ab-test_52` confounding diagnosis, but internal multimodal inspection received fractional `0.76` instead of `76.0`, cropping 99.2% of image height, and recommendation omitted `ad-limit_703`'s explicit supplied caption/CTA-unchanged clause)
  - **2 DECISION FAIL — Optimizer / NL Override Gaps** (`case_54` and `case_642`, both caused by generalizable code gaps rather than LLM hallucinations — see Section 4)

### API Usage Telemetry (`code/evaluation/usage_scored.json`)

| Metric | Observed Value |
| :--- | :--- |
| Requests completed | `12` (`workers=2`, duration `2m22s`) |
| Total API calls | `40` (`35` extraction/planning calls + `5` `media_cache` multimodal inspection calls) |
| Models actually called | `gemini-3.1-flash-lite` (`29` calls), `gemini-3-flash-preview` (`11` calls) |
| Input tokens | `195,390` (`128,928` flash-lite + `66,462` flash-preview) |
| Output tokens (incl. thoughts) | `13,663` (`5,967` flash-lite + `7,696` flash-preview; `0` thoughts tokens recorded) |
| Cached tokens | `0` |
| Total tokens | `209,053` (`17,421.08` avg/request) |
| Estimated total cost | `$0.054458` (`$0.004538` avg/request; `$0.015280` flash-lite + `$0.039179` flash-preview) |
| Rate-limit errors (`429` / `RESOURCE_EXHAUSTED` / `PerDay`) | `0` |
| Transient retries / failover events | `0` |
| JSON parse retries or verifier repair passes | `0` (`repair_history: []` across all 12 traces, `0` `*_retry*` calls) |

---

## 3. Detailed Per-Case Independent Verdicts

### `case_36` (`campaign_02` — Target) · Verdict: **PASS** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Retrieved and cited `case_36`, `scope_1379`, `ad_09`, `ad_11`, `outcome-report_4980`, `secondary-report_2383` (all valid, present in DB).
- **`as_of` cutoff (`2026-12-16`):** `0` post-cutoff records exist or leaked.
- **Primary & NL calculation:** Correctly applied NL variant terms (`$22` for `ad_09`, `$25` for `ad_11`): `ad_09` net value `= 280 * $22 - $1,340.64 = $4,819.36`; `ad_11` net value `= 224 * $25 - $1,340.64 = $4,259.36`.
- **Secondary compliance (`<= 6.0%`):** Both pass (`ad_09`: `42/1162 = 3.61%`, `ad_11`: `28/728 = 3.85%`).
- **Caps, optimization & budget:** `scope_1379` cap `$125`; `$125` allocated to `ad_09`, `$0` unallocated (`125 + 0 = 125`).
- **Creative / A/B & rationale:** No creative edit or A/B test requested; `[]` in both JSON fields; rationale aligns with allocation and metrics.

### `case_50` (`campaign_01` — IKEA) · Verdict: **PASS** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `case_50`, `ad-limit_10`, `secondary-report_819`, `secondary-report_820`, `secondary-report_821` (all valid).
- **`as_of` cutoff (`2026-01-27`):** `ad-limit_11` (post-cutoff) excluded cleanly and absent from output text; superseded provisional `ad-limit_09` (`$91`) properly replaced by `ad-limit_10` (`$47`, effective `2026-01-26`).
- **Primary & secondary compliance (`<= 12.0%`):** `ad_01@scope_287` CPO `= $91/21 = $4.33`, sec `4/48 = 8.33%` (pass); `ad_05@scope_287` CPO `$3.25` blocked by sec `8/56 = 14.29% > 12%`; `ad_05@scope_288` CPO `$6.07`, sec `4/45 = 8.89%` (pass).
- **Caps & budget:** Respects `ad-limit_10` (`$47` on `ad_01@scope_287`) and `scope_288` max (`$68` on `ad_05@scope_288`); total `$115` allocated, `$51` unallocated (`115 + 51 = 166`).
- **A/B pricing & deadline math:** Correctly computed test cost `= 2 * $22 + $6 = $50.00 <= $51.00` (`fits_budget: true`) and schedule `start=2026-01-28`, `ceil(15/18) = 1` delivery day `+ 2` review days `= 2026-01-31 <= 2026-01-31` (`fits_deadline: true`).
- **Creative grounding & rationale:** Verbatim substring `"Check your model and request the free anchoring kit."` from `ad_01.ad_copy` grounded recommendation; rationale accurately explains exclusions and test feasibility.

### `case_52` (`campaign_16` — Amul) · Verdict: **FAIL — Internal Crop Scale & Creative Detail** (Automated: `PASS` | Independent Decision: `PASS`, Creative Inspection: `FAIL`)
- **Evidence & source IDs:** Cited `case_52`, `scope_191`, `ad-limit_703`, `ab-test_52`, `secondary-report_714`.
- **`as_of` cutoff (`2026-05-22`):** `0` post-cutoff records exist or leaked.
- **Primary & secondary (`<= 10.0%`):** Within eligible `scope_191` (`max=$150`), `ad_71` (`delivery_621`) has CPO `$352.23/48 = $7.34`, sec `30/327 = 9.17%`; `ad_167` (`delivery_622`) has CPO `$211.32/24 = $8.80`, sec `15/180 = 8.33%`. Ineligible `scope_192` and `scope_193` (`eligible=0`) excluded. Allocated `$150` to `ad_71@scope_191`, `$0` unallocated.
- **A/B comparison (`ab-test_52`):** Correctly identified that pooling `ad_167`'s `$4.35` CPO conflated `scope_191` (`delivery_622`) with ineligible open-prospecting `scope_193` (`delivery_623`). Note: could also mention the `assignment_method` caveat on open countertop QR repeat shoppers and that within clean `scope_191`, `ad_71` (`$7.34`) already beat `ad_167` (`$8.80`).
- **Creative inspection bug (critical finding):** `constraint_extractor` passed fractional `crop_top_pct=0.76` (instead of `76.0`), causing `encode_image_bytes` to crop `nashik-scooping-parlour-1931441694681199.jpg` to `0.76%` height (removing 99.2% of pixels into a blank blue sliver in `creative_cache.json`). Because the cropped image lost all content (including the Sambhajinagar store address visible at the bottom in the full image), `creative_recommendations_json` stated the 76% crop rule from `ad-limit_703` but omitted the companion requirement to keep the supplied Nashik caption + CTA unchanged and exclude artwork showing another store address.

### `case_54` (`campaign_09` — Samsung) · Verdict: **FAIL — Decision / Indivisible Block Optimizer** (Automated: `PASS` | Independent: `FAIL`)
- **Evidence & source IDs:** Cited `case_54`, `ad-limit_713`, `ad-limit_715`, `secondary-report_894`, `secondary-report_895`, plus note minor stale funnel citation: cited `outcome-report_1650` & `outcome-report_1652` (which are `featured_fold8_order_placed` funnel counts, whereas qualifying outcome reports are `outcome-report_1654` (`108`) & `outcome-report_1653` (`156`)).
- **`as_of` cutoff (`2026-03-26`):** `0` post-cutoff records exist or leaked; correctly used superseded review `outcome-report_1654` (`108` vs earlier `228`).
- **Secondary & caps (`<= 10.0%`):** `ad_41@scope_336`: `90/1180 = 7.63%`; `ad_42@scope_336`: `72/972 = 7.41%`; `scope_337` ineligible (`eligible=0`).
- **Decision & NL failure:** Question explicitly states `"Book at most one complete block at its signed amount. No partial blocks"` and provides mutually exclusive indivisible signed block quotes `$150` (`ad-limit_713`, `ad_41`) and `$71` (`ad-limit_715`, `ad_42`). Exact floor projections:
  - `ad_41` at `$150`: `floor((150 / 1453.08) * 108) = floor(11.15) = 11` outcomes (`$10` unallocated).
  - `ad_42` at `$71`: `floor((71 / 1453.08) * 156) = floor(7.62) = 7` outcomes.
  - Because `constraint_extractor` did not mark `mutually_exclusive_reservations=true` / `is_full_budget_alternative=true` for `max_confirmed_outcomes` indivisible blocks, `allocation_optimizer` treated both as fractional continuous placements: it allocated **`$71` to `ad_42` AND an illegal `$89` partial placement to `ad_41`**, booking two blocks when at most one complete block is allowed and missing the superior `11`-outcome `ad_41 ($150)` booking. `rationale` echoed this flawed split (`7 + 6 = 13`).

### `case_58` (`campaign_28` — LinkedIn) · Verdict: **PASS (with minor terminology note)** (Automated: `PASS` | Independent Decision: `PASS`, Narrative: `MINOR ISSUE`)
- **Evidence & source IDs:** Cited `case_58`, `scope_241`, `ad_131`, `ad_184`, `ab-test_58` (all valid).
- **`as_of` cutoff (`2026-08-28`):** Post-cutoff `outcome-report_5214` and `outcome-report_5216` (reported `2026-09-01`) excluded cleanly and absent from output text.
- **Primary, secondary & allocation:** Correctly left `ad_184` unallocated due to pending primary reconciliation (`outcome-report_5213`/`5215` `count=None`, avoiding provisional duplicate browser-session funnel counts `25 + 85 = 110`). Funded eligible `ad_131@scope_241` (`CPO=$11.20`, sec `28/315 = 8.89% <= 10%`) for `$120`, `$0` unallocated. Excluded ineligible `scope_242` and `scope_243`.
- **Creative & A/B note:** Creative recommendation cites verbatim copy from `ad_184` (`"Create a draft in the sandbox, then publish your first test campaign."`). However, `rationale` described `ab-test_58` as `"confounded"` solely because treatment outcomes are still `pending` — even though `ab-test_58` held assignment roster and design fixed (it is **incomplete/unsettled**, not confounded).

### `case_59` (`campaign_22` — CHAGEE) · Verdict: **PASS** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `case_59`, `ad-limit_737`, `ad-limit_739`, `secondary-report_900`, `secondary-report_901`.
- **`as_of` cutoff (`2026-07-24`):** Post-cutoff `ad-limit_738` and `outcome-report_1669` (`2026-07-25`) excluded cleanly and absent from output text.
- **Full-budget NL math:** Correctly extracted `ad-limit_737` (`$9.20`), `ad-limit_739` (`$6.30`), `incentive=$0.55`, `is_full_budget_alternative=true`, `floor_projected_outcomes=true`:
  - `ad_101`: `floor(135 * 160 / 1024.20) = floor(21.09) = 21`; net `= 21 * ($9.20 - $0.55) - $135 = $46.65` (sec `60/970 = 6.19% <= 8%`).
  - `ad_102`: `floor(135 * 220 / 1024.20) = floor(29.00 - 0.002) = 28`; net `= 28 * ($6.30 - $0.55) - $135 = $26.00` (sec `47/799 = 5.88% <= 8%`).
- **Decision & budget:** `ad_101@scope_340` allocated `$135`, `$0` unallocated. `rationale` and `decision_metrics_json` are completely consistent.

### `case_62` (`campaign_29` — Cursor) · Verdict: **PASS (with minor phrasing note)** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `ad-limit_138`, `ad-limit_139`, `ad-limit_140`, `scope_674`, `scope_675`.
- **`as_of` cutoff (`2026-10-07`) & limits:** `ad-limit_138` (`remaining_capacity=0`, `max_spend=0.0`, effective `2026-10-06`) blocks `ad_135@scope_674`, while future `ad-limit_139` (`effective_on=2026-10-11 > as_of`, `> deadline=2026-10-10`) cannot unlock before cutoff. Backup `ad_136@scope_675` (`CPO=$5.59`, sec `60/580 = 10.34% <= 12%`) capped at `$62` by `ad-limit_140` (`scope_675` cap `$75`).
- **Allocation & budget:** Allocated `$62` to `ad_136@scope_675`, `$63` unallocated (`62 + 63 = 125`). Minor phrasing note: `rationale` says `ad_136` `"is currently funded at its maximum approved capacity"` rather than `"receives $62 of additional spend up to its approved backup capacity"`, though the numbers and unallocated remainder (`$63`) are completely exact.

### `case_71` (`campaign_25` — JBL) · Verdict: **PASS** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `case_71`, `ad-limit_820`, `ab-test_71`, `video-segment_558`, `secondary-report_2045`.
- **`as_of` cutoff (`2026-07-16`):** Excluded post-cutoff `ad-limit_816` and `ad-limit_818`; properly used `ad-limit_819`/`820` (`effective_on=2026-07-15`) over superseded provisional `ad-limit_815`/`817`.
- **Multimodal video & handoff rule:** Verified against `creative_cache.json`: `ad_200` (`delivery_1978`, `video-segment_555..557`, `00:00.4–00:04.4`) showed walking/vlog footage, failing `ad-limit_820`'s forward-facing outdoor running footage requirement; `ad_201` (`delivery_1979`, `video-segment_558..560`, `00:31.7–00:35.8`) showed outdoor running with close-up on the Soundgear Clip. `ad_201` also outperformed `ad_200` (`CPO $9.94` vs `$13.45`, return rate `6.35%` vs `6.67%`, `<= 10%`).
- **Decision, A/B & creative grounding:** Allocated `$150` to `ad_201@scope_1094` (`$0` unallocated); blocked `scope_1095` (`eligible=0`). Analyzed `ab-test_71` accurately, proposed single-variable text-overlay test on `00:31.7–00:35.8` holding footage/audience/placement/CTA/offer fixed, and grounded `reference` verbatim (`"Signed up for a 5K with my runner sister... accidentally joined training camp"`) from inspected video frames.

### `case_81` (`campaign_26` — Bose) · Verdict: **PASS** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `case_81`, `ad_123`, `secondary-report_922`, `ad-limit_75`, `scope_355`.
- **`as_of` cutoff (`2026-06-17`):** `0` post-cutoff records exist or leaked; used finalized reconciled `outcome-report_1720` (`21`) rather than earlier pending `outcome-report_1719`.
- **Primary, secondary & NL unproven gate:** `ad_123@scope_355`: `21` confirmed outcomes (`>= 10`), `net_value = 21*$42 - $96.14 = $785.86`, return rate `4/72 = 5.56% <= 8.0%`. `ad_124@scope_355`: `12` confirmed outcomes (`>= 10`), `net_value = 12*$42 - $96.14 = $407.86`, return rate `6/103 = 5.83% <= 8.0%`, capped at `$77` by `ad-limit_75`.
- **Allocation & budget:** Allocated `$155` to `ad_123@scope_355`, `$0` unallocated.

### `case_99` (`campaign_15` — Red Bull) · Verdict: **PASS (with minor completeness note)** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `case_99`, `delivery_2004`, `scope_1111`, `delivery_2001`, `secondary-report_2065`, `delivery_2002`.
- **`as_of` cutoff (`2026-12-20`):** `0` post-cutoff records exist or leaked.
- **Benchmark & optimization:** Correctly rejected `delivery_2004` (`ad_67@scope_1110`, which only has partial-export funnel reports `outcome-report_4210`/`4211` and no outcome or secondary reports, plus `scope_1110` `eligible=0`) and excluded `scope_1112` (`eligible=0`). Within `scope_1111` (`eligible=1`, `max=$145`), selected `ad_67` (`CPO=$5.58`, sec `28/630 = 4.44% <= 8%`) over `ad_68` (`CPO=$7.18`, sec `42/658 = 6.38%`). Allocated `$145`, `$0` unallocated. Minor note: rationale states `delivery_2004` lacks outcome/secondary metrics, though it could also explicitly mention its `"partial export"` funnel definition and `scope_1110` `eligible=0` status.

### `case_189` (`campaign_30` — GitHub) · Verdict: **PASS** (Automated: `PASS` | Independent: `PASS`)
- **Evidence & source IDs:** Cited `case_189`, `scope_415`, `ad_139`, `secondary-report_2516`, `secondary-report_2517` (note: visible `settles_on='2026-11-18'` on `secondary-report_2517` reported `2026-11-12` supports the deadline comparison without touching post-cutoff records).
- **`as_of` cutoff (`2026-11-13`):** Post-cutoff `secondary-report_2519` (`2026-11-18`) excluded cleanly and absent from output text; also used latest settled `outcome-report_1934` (`84`) over older `outcome-report_1931` (`144`).
- **`>= 82.0%` & deferral logic:** `ad_140@scope_415` has pending latest audit (`secondary-report_2517`, `numerator=None`), so per request rule it is deferred. `ad_139@scope_415` (`CPO = $559.38/84 = $6.66`, `50/60 = 83.33% >= 82.0%`) passes and receives `$130` (`$0` unallocated). `scope_416` (`eligible=0`) excluded.

### `case_642` (`campaign_23` — Stripe) · Verdict: **FAIL — Decision / NL Worst-Case Authorization** (Automated: `PASS` | Independent: `FAIL`)
- **Evidence & source IDs:** Cited `case_642`, `scope_1462`, `ad_107`, `ad_191`, `secondary-report_2494` (all valid).
- **`as_of` cutoff (`2026-10-24`):** `0` post-cutoff records exist or leaked.
- **NL uncertainty math vs optimizer decision failure:**
  - Cohort on `ad_191` (`delivery_2483`, Spanish `es-US`): `98` adjudicated (`0` misroutes), `2` unresolved, fixed denominator `100`.
  - Exact best-case `= 0/100 = 0.0%`; exact worst-case `= (0+2)/100 = 2.0%`.
  - NL explicitly sets authorization criterion: `"Require the Spanish variant's worst-case rate to be at or below the 2% limit before spending today."` Since **`2.0% <= 2.0%` is TRUE**, `ad_191` (`CPO = $112.70/28 = $4.03`) **should be eligible and funded (`$140`) over `ad_107` (`CPO = $112.70/14 = $8.05`, sec `1/101 = 0.99%`)**!
  - Although the LLM itself calculated `best=0.0%`, `worst=2.0%` (`"exactly at the limit"`), and max `2` misroutes (`3+` would disqualify) in `rationale`, `allocation_optimizer.py` unconditionally marked `secondary.status == "pending"` as ineligible without an NL worst-case boundary override, causing `$140` to be allocated to `ad_107` (`$8.05` CPO) instead of `ad_191` (`$4.03` CPO).
  - Note also small precision detail on tolerance: with `0` adjudicated misroutes, `ad_191` can tolerate at most `2` *additional* misroutes (meaning at most `2` total). `ab-test_642` summary (`English` vs `Spanish`, shared video) is accurately reported.

---

## 4. Prioritized Pre-500 Risks Uncovered by Pilot

1. **[P0 — Optimizer / Constraint Extractor] Indivisible Single-Block Bookings on Non-`net_value` Objectives (`case_54`, also affects `max_confirmed_outcomes` cases like `case_63`):**
   - `constraint_extractor` + `allocation_optimizer` currently only run full-budget/indivisible mutually exclusive block optimization when `request.objective == "net_value"` and `override.is_full_budget_alternative == True`. For `max_confirmed_outcomes` (and `cost_per_outcome`) with indivisible signed blocks (`"Book at most one complete block at its signed amount. No partial blocks"`), the optimizer falls back to continuous greedy ranking and makes illegal partial placements across multiple ads. Also `evaluate_single_case` needs independent indivisible-block / partial-placement verification so it does not rely solely on `trace_entry["constraints"]`.
2. **[P0 — Optimizer / NL Boundary Overrides] Pending Secondary Metrics with Explicit Worst-Case Bounds (`case_642` + sibling cases):**
   - `allocation_optimizer.py` unconditionally rejects `secondary.status != "confirmed"`, overriding explicit prompt authorization rules such as `"Require the ... worst-case rate to be at or below the 2% limit before spending today"` (`(0+2)/100 = 2.0% <= 2.0%`). Adding a structured `SecondaryWorstCaseOverride` (when numerator=None on fixed unresolved cohort counts and prompt explicitly authorizes spending if `worst_case_rate <= limit`) will resolve this class cleanly without loosening ordinary pending protections (like `case_189` deferral or `case_58` pending primary outcomes).
3. **[P1 — Multimodal / Constraint Extractor] Fractional `crop_top_pct` Scale Mismatch (`case_52`, also `case_457`):**
   - When the prompt/limit states `"top 76% of its height"`, the LLM emitted `0.76` (fraction) while `encode_image_bytes` expected `76.0` (0–100 scale), causing `0.76 / 100 = 0.0076` (99.2% image height removed). Normalizing `0 < crop_top_pct <= 1.0 -> crop_top_pct * 100.0` inside both `constraint_extractor` / `media_inspector` (and invalidating bad `crop=0.76` cache entries) will restore accurate cropped visual inspection and surface excluded bottom-region store addresses.
4. **[P2 — Evaluator / Prompt Precision] Terminology & Citation Hygiene (`case_54`, `case_58`, `case_99`):**
   - Prevent funnel reports (`stage='funnel'`) from being cited as final qualifying outcome counts (`case_54`: `outcome-report_1650`/`1652` instead of `outcome-report_1654`/`1653`), distinguish `incomplete`/`pending` A/B tests from `confounded` ones (`case_58`), and surface `eligible=0` / `"partial export"` explicitly when dismissing reference extracts (`case_99`).

