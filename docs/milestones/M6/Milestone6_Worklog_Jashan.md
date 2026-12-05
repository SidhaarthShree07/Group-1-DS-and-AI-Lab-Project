# Milestone 6 Worklog — Jashan

**Branch:** `m6/jashan-credit-upload-docs`

## Deliverables Completed

1. **TA Point 2 — Credit Significance & Repeatability Analysis (`scripts/credit_significance.py`, `docs/tables/m6_credit_significance.csv`):**
   - Evaluated both disjoint 30,000-row Credit subsets (`subset1` and `subset2`, `2.6%` feature error share over 10 cleanable features, `SeriousDlqin2yrs` stripped prior to cleaning) across 10 training seeds (`42..51`) and 1,000 paired bootstrap resamples on the locked 30,000-row clean test split:
     - `subset1`: `hist_gb` `0.85637 -> 0.85837` (`+0.00200`, `50.09%` gap, CI `[+0.00082, +0.00311]` excludes 0 — small gain); `rf` `0.83689 -> 0.83658` (`-0.00031`, `WITHIN_NOISE`); `logreg` *(sensitivity check)* `0.70995 -> 0.70763` (`WITHIN_NOISE`).
     - `subset2` (`651` repairs applied, detection F1 `0.896`): `hist_gb` `0.86038 -> 0.86095` (`+0.00057`, `20.99%` gap, CI `[-0.00021, +0.00120]` includes 0 -> `WITHIN_NOISE`); `rf` `0.84068 -> 0.84065` (`-0.00003`, `WITHIN_NOISE`); `logreg` *(sensitivity check)* `0.71168 -> 0.67225` (`-0.03943`, CI `[-0.05042, -0.02726]`).
   - Verified via single-column ablation that the linear `logreg` drop on `subset2` (`-0.04429` alone) and `stress_5pct` (`-0.04375` alone) is caused by `NumberOfTime60-89DaysPastDueNotWorse` changing sentinel `98` / late counts to `0` (`25` rows on `subset2`, `114` rows on `5.5%`), whereas `DebtRatio`, `MonthlyIncome`, and `RevolvingUtilization` repairs alone change AUC by `~0.000`.
   - Conclusion: At the natural `2.6%` rate the gain is small and does not repeat: `hist_gb` shows it on `subset1` but not on `subset2`, and `rf` shows none. It is larger at `10.35%`, where `hist_gb` and `rf` beat the dirty table, but `hist_gb` does not beat simple median fill.

2. **TA Point 2b — Credit Error-Rate Stress Test & Cross-Tier Bootstrap (`scripts/credit_stress_test.py`, `docs/tables/m6_credit_stress.csv`, `docs/tables/m6_credit_trend_bootstrap.csv`):**
   - Constructed two enriched-error 30,000-row unique-borrower training subsets locked at `6.6833%` default rate (`NO` synthetic errors, `SeriousDlqin2yrs` excluded prior to cleaning): `stress_5pct` (`5.5%` feature error share, `16,500` errors, `1,149` repairs applied) and `stress_10pct` (`10.35%` feature error share, `31,061` errors, `1,718` repairs applied).
   - Evaluated `dirty`, `simple_reference` (median-filled empties for `hist_gb`; identical to `dirty` on `rf` and `logreg` because scikit-learn requires median imputation in both), and `clean` across 10 seeds + 1,000 paired bootstraps:
     - At `5.5%`: `hist_gb` gain (`+0.00103`, CI `[+0.00007, +0.00208]`) is the same as simple column-median fill (`+0.00113`; diff `-0.00011`, CI `[-0.00106, +0.00120]`); `rf` stays `WITHIN_NOISE` (`-0.00011`).
     - At `10.35%`: `hist_gb` (`+0.00216`, CI `[+0.00096, +0.00351]`) and `rf` (`+0.00191`, CI `[+0.00031, +0.00391]`) beat `dirty`, **but `hist_gb` does not beat column-median fill** (`+0.00071`, CI `[-0.00063, +0.00238]`, includes `0`).
   - Added 1,000-iteration cross-tier paired bootstrap across `(2.6%, 5.5%, 10.35%)` in `docs/tables/m6_credit_trend_bootstrap.csv`: a positive trend appears in only two of the four tree-model cases (`hist_gb` anchored on `subset2`: diff `+0.00174`, CI `[+0.00033, +0.00320]`; `rf` anchored on `subset1`: diff `+0.00247`, CI `[+0.00005, +0.00469]`), while the other two (`hist_gb` on `subset1`, `rf` on `subset2`) include `0`. (`m6_credit_trend_bootstrap.csv` scores the 10-seed ensemble giving `0.00109` at `5.5%` and `0.00224` at `10.35%` for `hist_gb`, whereas `m6_credit_stress.csv` reports the mean over seeds `0.00103` and `0.00216`.)

3. **Upload Handling (`src/service/upload_checks.py`, `tests/test_upload_checks.py`):**
   - Implemented `read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame` returning strict string-typed DataFrames (`dtype=str`) or clear user-facing `ValueError` messages (`21` unit tests passing).

4. **Demo Tables & Documentation (`app/web/public/demo/`, `THIRD_PARTY.md`, `docs/USER_GUIDE.md`, `docs/DATA_CARD.md`):**
   - Created 3 demo tables with public figures' names, no private data (`beers_demo.csv` + `beers.yaml`, `soccer_demo.csv` generated with Llama 3.1, see its licence, `billionaire_demo.csv`) and updated `THIRD_PARTY.md` (preserving `main`'s top table intact), `docs/USER_GUIDE.md` (`Safe mode` default, multi-format uploads converted to CSV via first sheet with data, optional `.yaml` upload, `20 MB` limit, blank-line row-number note, plain-text `P(error)`/`P_min(repair)`, non-refusing table checks + **Apply the repairs that passed the gate**, developer endpoints at end), `docs/DATA_CARD.md`, and `docs/milestones/M6/drafts/jashan.md`.

5. **Unit Tests & Verification (`tests/test_m6_jashan.py`):**
   - Verified `m6_credit_significance.csv`, `m6_credit_stress.csv`, `m6_credit_trend_bootstrap.csv`, curated demo CSVs/rules, updated UI/documentation wording, and privacy hygiene.
