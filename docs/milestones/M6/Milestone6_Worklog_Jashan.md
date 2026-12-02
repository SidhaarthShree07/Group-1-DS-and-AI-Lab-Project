# Milestone 6 Worklog — Jashan

**Branch:** `m6/jashan-credit-upload-docs`

## Deliverables Completed

1. **TA Point 2 — Credit Significance & Repeatability Analysis (`scripts/credit_significance.py`, `docs/tables/m6_credit_significance.csv`):**
   - Evaluated both disjoint 30,000-row Credit subsets (`subset1` and `subset2`, `2.6%` feature error share over 10 cleanable features, `SeriousDlqin2yrs` stripped prior to cleaning) across 10 training seeds (`42..51`) and 1,000 paired bootstrap resamples on the locked 30,000-row clean test split:
     - `subset1`: `hist_gb` `0.85637 -> 0.85837` (`+0.00200`, `50.09%` gap, CI `[+0.00082, +0.00311]` excludes 0 — small gain); `rf` `0.83689 -> 0.83658` (`-0.00031`, `WITHIN_NOISE`); `logreg` `0.70995 -> 0.70763` (`WITHIN_NOISE`).
     - `subset2` (`651` repairs applied, detection F1 `0.896`): `hist_gb` `0.86038 -> 0.86095` (`+0.00057`, `20.99%` gap, CI `[-0.00021, +0.00120]` includes 0 -> `WITHIN_NOISE`); `rf` `0.84068 -> 0.84065` (`-0.00003`, `WITHIN_NOISE`); `logreg` `0.71168 -> 0.67225` (`-0.03943`, CI `[-0.05042, -0.02726]` -> `REPEATABLE_DROP`).
   - Conclusion: At natural `2.6%` corruption, the Credit downstream ROC-AUC lift does not consistently clear run-to-run and split-to-split noise.

2. **TA Point 2b — Credit Error-Rate Stress Test (`scripts/credit_stress_test.py`, `docs/tables/m6_credit_stress.csv`):**
   - Constructed two enriched-error 30,000-row unique-borrower training subsets locked at `6.6833%` default rate (`NO` synthetic errors, `SeriousDlqin2yrs` excluded prior to cleaning): `stress_5pct` (`5.5%` feature error share, `16,500` errors, `1,149` repairs applied) and `stress_10pct` (`10.35%` feature error share, `31,061` errors, `1,718` repairs applied).
   - Ran complete GPU-cleaned evaluations vs `dirty`, `simple_reference` (median-filled empties), and `clean` across all 3 classifiers with 10 seeds + 1,000 paired bootstraps (zero `PENDING_GPU_RUN` rows):
     - At `5.5%`: `hist_gb` `0.85993 -> 0.86096` (`+0.00103`, CI `[+0.00007, +0.00208]`), indistinguishable from `simple_reference` (`0.86106`, CI `[-0.00106, +0.00120]`); `rf` stays `WITHIN_NOISE` (`-0.00011`).
     - At `10.35%`: `hist_gb` `0.85570 -> 0.85786` (`+0.00216`, `36.91%` gap, CI `[+0.00096, +0.00351]`) and `rf` `0.84020 -> 0.84211` (`+0.00191`, `19.71%` gap, CI `[+0.00031, +0.00391]`, significantly beating column-median imputation because numeric outliers are repaired).

3. **Upload Handling (`src/service/upload_checks.py`, `tests/test_upload_checks.py`):**
   - Implemented `read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame` returning strict string-typed DataFrames (`dtype=str`) or clear user-facing `ValueError` messages (`21` unit tests passing).

4. **Demo Tables & Documentation (`app/web/public/demo/`, `THIRD_PARTY.md`, `docs/USER_GUIDE.md`, `docs/DATA_CARD.md`):**
   - Created 3 zero-PII demo tables (`beers_demo.csv` + `beers.yaml`, `soccer_demo.csv`, `billionaire_demo.csv`) and updated `THIRD_PARTY.md`, `docs/USER_GUIDE.md`, `docs/DATA_CARD.md` (with `2.6%`, `5.5%`, `10.35%` feature error shares), and `docs/milestones/M6/drafts/jashan.md`.

5. **Unit Tests & Verification (`tests/test_m6_jashan.py`):**
   - Verified both `subset1` and `subset2` in `m6_credit_significance.csv`, complete non-pending `5.5%`/`10.35%` GPU stress results in `m6_credit_stress.csv`, curated demo CSVs/rules, and documentation privacy hygiene.
