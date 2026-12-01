# Milestone 6 Worklog — Jashan

**Branch:** `m6/jashan-credit-upload-docs`

## Deliverables Completed

1. **TA Point 2 — Credit Significance & Repeatability Analysis (`scripts/credit_significance.py`, `docs/tables/m6_credit_significance.csv`):**
   - Reused the locked M5 30,000-row Credit training subset (`credit_subset_rows.csv`), 30,000-row clean test set, preprocessing, and 3 classifiers (`hist_gb`, `rf`, `logreg`).
   - Ran 10 training seeds (`42..51`) + 1,000 paired bootstrap resamples on `dirty`, `contextguard_cleaned`, and `clean`.
   - Findings:
     - `hist_gb`: 10-seed mean ROC-AUC `0.85637` (dirty) $\to$ `0.85837` (cleaned, `50.09%` of `+0.00399` gap), positive on `10/10` seeds; 1,000-bootstrap 95% CI excludes `0.0` (`[+0.00082, +0.00311]` ensemble; `[+0.00075, +0.00454]` seed 42) — small but repeatable gain.
     - `rf`: 10-seed mean ROC-AUC `0.83689` (dirty) $\to$ `0.83658` (cleaned), 95% CI includes `0.0` (`[-0.00168, +0.00104]` ensemble; `[-0.00114, +0.00665]` seed 42) — **within run-to-run noise** (seed 42 happened to pair dirty's minimum with cleaned's maximum).
     - `logreg`: zero headroom (`0.70995` dirty vs `0.70973` clean), 95% CI includes `0.0` (`[-0.00839, +0.00460]`).
   - Built second disjoint 30,000-row subset (`data/unseen/credit/credit_subset2_rows.csv`, `7,806` errors = `2.3655%`, `6.6833%` default rate) with CLI support (`--subset-id`, `--train-rows`, `--cleaned-csv`).

2. **TA Point 2b — Credit Error-Rate Stress Test (`scripts/credit_stress_test.py`, `docs/tables/m6_credit_stress.csv`):**
   - Constructed two enriched-error 30,000-row training subsets using unique real borrowers (`NO` synthetic errors injected) locked at `6.6833%` default rate and disjoint from the 30,000 test set:
     - `stress_5pct`: `16,500` real errors (`5.00%` all cells / `5.50%` feature cells).
     - `stress_10pct`: `31,061` real errors (`9.41%` all cells / `10.35%` feature cells).
   - Evaluated `dirty`, `simple_reference` (median-filled empty cells), and `clean` baselines across all 3 classifiers with 10 seeds + 1,000 paired bootstraps; `contextguard_cleaned` rows cleanly marked `PENDING_GPU_RUN` until GPU predictions arrive.
   - Packaged `subset2`, `stress_5pct`, and `stress_10pct` into a GPU-ready Desktop zip archive.

3. **Upload Handling (`src/service/upload_checks.py`, `tests/test_upload_checks.py`):**
   - Implemented `read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame` returning strict string-typed DataFrames (`dtype=str`) or clear user-facing `ValueError` messages.
   - Verified 21 unit tests covering `.csv` extension enforcement, size limit, empty/whitespace/header-only rejection, UTF-8 (BOM & no-BOM), Windows-1252, Latin-1, binary payload rejection, `,`/`;`/`\t`/`|` delimiters, quoted fields/newlines, single-column rejection, and empty/duplicate header rejection.

4. **Demo Tables & Documentation (`app/web/public/demo/`, `THIRD_PARTY.md`, `docs/USER_GUIDE.md`, `docs/DATA_CARD.md`):**
   - Created 3 zero-PII demo tables (`beers_demo.csv` + `beers.yaml`, `soccer_demo.csv`, `billionaire_demo.csv`) and updated `THIRD_PARTY.md`.
   - Wrote end-user guide (`docs/USER_GUIDE.md`), comprehensive dataset card (`docs/DATA_CARD.md`), and M6 report draft (`docs/milestones/M6/drafts/jashan.md`).

5. **Unit Tests & Verification (`tests/test_m6_jashan.py`):**
   - Verified all M6 tables, stress-test invariants, curated demo CSV parsing + validation rules, and documentation privacy hygiene.
