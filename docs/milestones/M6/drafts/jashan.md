# Milestone 6 Section Draft — Credit Significance, Enriched-Error Stress Test, Upload Checks & Demo Tables

Every quantitative claim in this draft comes directly from a script in `scripts/` and a summary table in `docs/tables/`.

---

## 1. Credit Significance & Repeatability Analysis (TA Point 2)

Milestone 5 evaluated downstream Credit delinquency classification (`SeriousDlqin2yrs`, `6.68%` positive rate) with a single split and single training seed (`42`) on the locked 30,000-row Credit training subset (`credit_subset_rows.csv`), reporting ROC-AUC gains of `+0.0027` on `hist_gb` (`69.23%` of the `+0.0039` dirty-to-clean gap) and `+0.0026` on `rf` (`53.06%` of the `+0.0049` gap), while `logreg` dropped `-0.0023`. Because ContextGuard only auto-applied `589` repairs on Credit (leaving `14,773` low-confidence cells under `needs review`), Milestone 6 tests whether those small ROC-AUC shifts are genuine and repeatable or indistinguishable from run-to-run variance.

Using `scripts/credit_significance.py` (`docs/tables/m6_credit_significance.csv`), we trained all three classifiers across **10 distinct random seeds (`42..51`)** on the exact same `30,000` training rows (`dirty`, `contextguard_cleaned`, and `clean`) and performed **1,000 paired bootstrap resamples** on the locked `30,000` clean test rows (`n_train = 30,000`, `n_test = 30,000`):

| Classifier | Dirty Mean ± SD (Min–Max) | Cleaned Mean ± SD (Min–Max) | Clean Mean ± SD | 10-Seed Diff (`cleaned - dirty`) | 10-Seed Gap Closed | 1,000-Bootstrap 95% CI (Ensemble / Seed 42) | Includes 0? | Verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| **HistGradientBoosting (`hist_gb`)** | `0.85637 ± 0.00157` (`0.85448–0.85911`) | `0.85837 ± 0.00151` (`0.85570–0.86010`) | `0.86036 ± 0.00136` | `+0.00200 ± 0.00124` (`+0.00045` to `+0.00446`, 10/10 seeds > 0) | **50.09%** | `[+0.00082, +0.00311]` / `[+0.00075, +0.00454]` | **False** | **Small repeatable gain** |
| **Random Forest (`rf`)** | `0.83689 ± 0.00104` (`0.83620–0.83943`) | `0.83658 ± 0.00207` (`0.83372–0.83885`) | `0.84162 ± 0.00082` | `-0.00031 ± 0.00264` (`-0.00382` to `+0.00265`) | `-6.66%` (`N/A`) | `[-0.00168, +0.00104]` / `[-0.00114, +0.00665]` | **True** | **Within noise** |
| **Logistic Regression (`logreg`)** | `0.70995 ± 0.00000` | `0.70763 ± 0.00000` | `0.70973 ± 0.00000` | `-0.00232 ± 0.00000` | `N/A` (zero headroom) | `[-0.00839, +0.00460]` | **True** | **Within noise** |

### Honest Assessment of Credit Downstream Benefit
1. **Separate gap share from absolute ROC-AUC gain:** Across 10 seeds, the full dirty-to-clean headroom at Credit's natural `2.36%` error rate is tiny (`+0.00399` for `hist_gb`, `+0.00473` for `rf`, `-0.00022` for `logreg`). Even if cleaning captures half of that headroom, the absolute ROC-AUC lift is only `~0.002`.
2. **Random Forest (`rf`) single-seed gain was run-to-run noise:** Although `seed=42` showed `+0.0026` ROC-AUC (`0.8362 -> 0.8388`), that single run happened to pair `dirty`'s minimum seed (`0.83620`) with `cleaned`'s maximum seed (`0.83885`). Across 10 seeds, `cleaned` averages `0.83658` vs `dirty` `0.83689` (`-0.00031`), and both 1,000-bootstrap 95% confidence intervals include `0.0` (`[-0.00168, +0.00104]` ensemble; `[-0.00114, +0.00665]` seed 42). We therefore classify the `rf` difference honestly as **not distinguishable from run-to-run noise**.
3. **Gradient Boosting (`hist_gb`) shows a small, statistically distinguishable gain on `subset1`:** Across 10 seeds, `cleaned` improves mean ROC-AUC from `0.85637` to `0.85837` (`+0.00200`, closing `50.09%` of the 10-seed dirty-to-clean gap), stays positive on all `10/10` seeds (`min +0.00045`), and excludes `0.0` in both the 10-seed ensemble bootstrap (`[+0.00082, +0.00311]`) and seed-42 bootstrap (`[+0.00075, +0.00454]`). However, its absolute magnitude (`+0.0020` ROC-AUC) remains small because `Credit` has only `2.36%` natural errors.
4. **Logistic Regression (`logreg`) has zero headroom:** Clean training features (`0.70973`) do not outperform dirty features (`0.70995`), and the 95% CI includes `0.0` (`[-0.00839, +0.00460]`).
5. **Disjoint replication (`subset2`):** A second strictly disjoint 30,000-row training split (`data/unseen/credit/credit_subset2_rows.csv`, `7,806` error cells = `2.3655%` error rate, `6.6833%` default rate) has been generated and packaged for GPU inference so repeatability can be verified on completely separate borrowers.

---

## 2. Enriched-Error Credit Stress Test (TA Point 2b)

At Credit's natural `2.36%` error rate, `86.4%` (`33,655` of `38,936`) of errors are missing values (`MonthlyIncome`, `NumberOfDependents`) and only `5,281` are numeric outliers. To measure how downstream headroom and ContextGuard behave as error density increases—without injecting any synthetic errors—`scripts/credit_stress_test.py` selects unique real error-containing rows from the `120,000`-row non-test training pool while locking the default rate at `6.6833%` (`2,005 / 30,000`) and keeping the `30,000`-row clean test split fixed:

- **`stress_5pct` (`5.00%` error rate):** `30,000` unique rows, `16,500` real error cells (`5.00%` across all 11 columns; `5.50%` across the 10 feature columns).
- **`stress_10pct` (`9.41%` all-cell / `10.35%` feature-cell error rate):** `30,000` unique rows containing all `27,495` error-bearing rows in the non-test training pool (`31,061` real error cells, the maximum achievable without duplicating borrower records).

Every tier is evaluated across **10 seeds + 1,000 paired bootstraps** on four conditions: raw `dirty`, `simple_reference` (empty cells filled with training column median, outliers untouched), `clean` (oracle upper bound), and `contextguard_cleaned` (currently `PENDING_GPU_RUN` awaiting GPU execution on the exported stress subsets, recorded in `docs/tables/m6_credit_stress.csv`):

| Error Tier | Classifier | Dirty ROC-AUC | Median Ref (`simple_reference`) | ContextGuard Cleaned | Clean Oracle | Clean vs Dirty Headroom (95% CI) |
|---|---|---:|---:|---|---:|---|
| **5% (`5.00%`)** | `hist_gb` | `0.85993` | `0.86106` (`+0.00113`, `24.40%` gap) | `PENDING_GPU_RUN` | `0.86457` | `+0.00464` (`[+0.00274, +0.00714]`) |
| **5% (`5.00%`)** | `rf` | `0.83918` | `0.83918` (`+0.00000`) | `PENDING_GPU_RUN` | `0.84528` | `+0.00610` (`[+0.00252, +0.00776]`) |
| **5% (`5.00%`)** | `logreg` | `0.70970` | `0.70970` (`+0.00000`) | `PENDING_GPU_RUN` | `0.71218` | `+0.00248` (`[+0.00032, +0.00447]`) |
| **~10% (`9.41%`)** | `hist_gb` | `0.85570` | `0.85715` (`+0.00145`, `24.81%` gap) | `PENDING_GPU_RUN` | `0.86155` | `+0.00585` (`[+0.00301, +0.00937]`) |
| **~10% (`9.41%`)** | `rf` | `0.84020` | `0.84020` (`+0.00000`) | `PENDING_GPU_RUN` | `0.84989` | `+0.00969` (`[+0.00513, +0.01330]`) |
| **~10% (`9.41%`)** | `logreg` | `0.70555` | `0.70555` (`+0.00000`) | `PENDING_GPU_RUN` | `0.70370` | `-0.00185` (`[-0.00375, +0.00001]`) |

Two baseline findings already emerge before the GPU stress runs return:
1. Higher real error density widens the clean oracle headroom for tree models (`hist_gb`: `+0.00399` at `2.36%` $\to$ `+0.00464` at `5.00%` $\to$ `+0.00585` at `9.41%`; `rf`: `+0.00473` $\to$ `+0.00610` $\to$ `+0.00969`).
2. Simple column-median imputation (`simple_reference`) recovers `~24–25%` of `hist_gb`'s gap (`+0.00113` at 5%, `+0.00145` at 9.41%), leaving the remaining `~75%` of headroom dependent on repairing numeric outliers and non-median values cleanly. Once the GPU stress runs complete, passing `--cleaned-5pct-csv` and `--cleaned-10pct-csv` will directly measure whether ContextGuard beats `simple_reference`.

---

## 3. Upload Validation, Curated Demo Tables & Documentation

1. **Strict CSV Upload Parser (`src/service/upload_checks.py`):** Implements `read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame` returning an all-string DataFrame (`dtype=str`, no NaN coercion) or raising plain user-ready `ValueError` messages. Handles `.csv` extension validation, size limits, empty/whitespace/header-only payloads, UTF-8 (with/without BOM), Windows-1252, Latin-1 (rejecting binary/control payloads), delimiter auto-detection across comma, semicolon, tab, and pipe, RFC 4180 quoted fields (embedded delimiters, escaped quotes, newlines), single-column rejection, and empty/duplicate column headers. Verified by `21` unit tests in `tests/test_upload_checks.py`.
2. **Curated Demo Tables (`app/web/public/demo/`):** Packaged three small (~195–203 rows) zero-PII demo tables:
   - `beers_demo.csv` (`199 × 10`, `386` real errors) + `beers.yaml` (verifies `verified` + `needs review` repair states).
   - `soccer_demo.csv` (`203 × 10`, `154` real errors, no rule file — demonstrates `not verified` + `needs review`).
   - `billionaire_demo.csv` (`195 × 22`, `560` real errors, no rule file — demonstrates `not verified` + `needs review`).
3. **End-User & Dataset Documentation:** Authored `docs/USER_GUIDE.md`, `docs/DATA_CARD.md`, and demo provenance in `THIRD_PARTY.md`.
