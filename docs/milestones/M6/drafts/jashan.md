# Milestone 6 Section Draft — Credit Significance, Enriched-Error Stress Test, Upload Checks & Demo Tables

Every quantitative claim in this draft comes directly from a script in `scripts/` and a summary table in `docs/tables/`. Because `SeriousDlqin2yrs` is removed prior to running ContextGuard so the cleaner cannot alter targets, all Credit error shares are reported over the `300,000` cleanable feature cells (`30,000 rows × 10 features`): **`2.6%`** (`subset1`, `subset2`), **`5.5%`** (`stress_5pct`), and **`10.35%`** (`stress_10pct`).

---

## 1. Credit Significance & Repeatability Analysis (TA Point 2)

Milestone 5 evaluated downstream Credit delinquency classification (`SeriousDlqin2yrs`, `6.6833%` positive rate) with a single split and single training seed (`42`) on the primary 30,000-row Credit training subset (`subset1`), reporting single-seed lifts of `+0.0027` (`hist_gb`, `69.23%` gap) and `+0.0026` (`rf`, `53.06%` gap). Because ContextGuard only auto-applied `589` repairs on `subset1` (and `651` repairs on `subset2`, with `SeriousDlqin2yrs` excluded), Milestone 6 evaluates **10 training seeds (`42..51`)** plus **1,000 paired bootstrap resamples** on the locked `30,000` clean test rows across **both disjoint 30,000-row subsets** (`subset1` and `subset2`, `docs/tables/m6_credit_significance.csv`):

| Subset (`2.6%` error share) | Classifier | Dirty Mean ± SD | Cleaned Mean ± SD | Clean Oracle | 10-Seed Diff (`cleaned - dirty`) | 10-Seed Gap Closed | 1,000-Bootstrap 95% CI (Ensemble) | Includes 0? | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **`subset1`** | `hist_gb` | `0.85637 ± 0.00157` | `0.85837 ± 0.00151` | `0.86036` | `+0.00200 ± 0.00124` | `50.09%` | `[+0.00082, +0.00311]` | **False** | **Small repeatable gain** |
| **`subset1`** | `rf` | `0.83689 ± 0.00104` | `0.83658 ± 0.00207` | `0.84162` | `-0.00031 ± 0.00264` | `-6.66%` | `[-0.00168, +0.00104]` | **True** | **Within noise** |
| **`subset1`** | `logreg` | `0.70995 ± 0.00000` | `0.70763 ± 0.00000` | `0.70973` | `-0.00232 ± 0.00000` | `N/A` (zero headroom) | `[-0.00839, +0.00460]` | **True** | **Within noise** |
| **`subset2`** | `hist_gb` | `0.86038 ± 0.00118` | `0.86095 ± 0.00080` | `0.86309` | `+0.00057 ± 0.00138` | `20.99%` | `[-0.00021, +0.00120]` | **True** | **Within noise** |
| **`subset2`** | `rf` | `0.84068 ± 0.00142` | `0.84065 ± 0.00144` | `0.84596` | `-0.00003 ± 0.00224` | `-0.54%` | `[-0.00144, +0.00164]` | **True** | **Within noise** |
| **`subset2`** | `logreg` | `0.71168 ± 0.00000` | `0.67225 ± 0.00000` | `0.71550` | `-0.03943 ± 0.00000` | `N/A` | `[-0.05042, -0.02726]` | **False** | **Repeatable drop** |

### Honest Assessment of Natural-Rate (`2.6%`) Credit Downstream Benefit
1. **The downstream gain at `2.6%` error share is NOT reliably repeatable across disjoint data:** While `subset1` showed a small `+0.00200` ROC-AUC lift on `hist_gb` (`50.09%` of dirty-to-clean headroom, 95% CI `[+0.00082, +0.00311]`), repeating the exact protocol on the disjoint 30,000-row `subset2` (`651` repairs applied, detection F1 `0.896`) yields `+0.00057` on `hist_gb` (`20.99%` of headroom), whose 95% bootstrap CI `[-0.00021, +0.00120]` **includes `0.0`** (`WITHIN_NOISE`).
2. **Random Forest's M5 gain was single-seed noise:** On `rf`, single seed `42` in M5 paired `dirty`'s lowest seed (`0.83620`) with `cleaned`'s highest seed (`0.83885`). Across 10 seeds, `rf` is indistinguishable from zero on **both** disjoint splits (`-0.00031` on `subset1`; `-0.00003` on `subset2`), confirming that the M5 `rf` lift was run-to-run variance.
3. **Linear Logistic Regression is vulnerable to partial outlier repairs:** Without scaling guards, partial outlier truncation in features such as `DebtRatio` shifts `StandardScaler` variance relative to remaining dirty outliers, causing a repeatable `-0.03943` ROC-AUC drop on `subset2` (`[-0.05042, -0.02726]`).
4. **Separate gap share from absolute ROC-AUC:** Because the dirty-to-clean oracle ceiling at natural `2.6%` corruption is tiny (`+0.00399` on `subset1`, `+0.00271` on `subset2` for `hist_gb`), ContextGuard should not be claimed to provide a dependable downstream ML improvement on Credit at natural `2.6%` error density.

---

## 2. Enriched-Error Credit Stress Test (`5.5%` and `10.35%`, TA Point 2b)

To test how downstream performance and ContextGuard respond as real corruption rises—without injecting synthetic errors—`scripts/credit_stress_test.py` builds two 30,000-row unique-borrower training splits locked at `6.6833%` default prevalence (`docs/tables/m6_credit_stress.csv`):
- **`stress_5pct` (`5.5%` feature error share):** `16,500` real errors across `300,000` feature cells (`1,149` repairs applied by ContextGuard; detection F1 `0.919`).
- **`stress_10pct` (`10.35%` feature error share):** `31,061` real errors across `300,000` feature cells (`1,718` repairs applied; detection F1 `0.908`), containing all `27,495` error-bearing borrowers from the `120,000`-row training pool.

To avoid mixing withheld empty-cell imputation with ContextGuard's own repairs, `hist_gb` passes remaining `NaN`s natively for both `dirty` and `contextguard_cleaned`, while `simple_reference` explicitly fills empty cells with training column medians (leaving numeric outliers untouched). All metrics below reflect 10 seeds (`42..51`) and 1,000 paired bootstraps on the locked `30,000` clean test split:

| Error Tier | Classifier | Dirty Mean | Median Ref (`simple_reference`) | ContextGuard Cleaned | Clean Oracle | Diff vs Dirty (95% CI) | Diff vs Median Ref (95% CI) |
|---|---|---:|---:|---:|---:|---|---|
| **5.5%** | `hist_gb` | `0.85993` | `0.86106` (`24.40%` gap) | `0.86096` (`22.10%` gap) | `0.86457` | `+0.00103` (`[+0.00007, +0.00208]`) | `-0.00011` (`[-0.00106, +0.00120]`, incl. 0) |
| **5.5%** | `rf` | `0.83918` | `0.83918` (`0.00%`) | `0.83907` (`-1.80%`) | `0.84528` | `-0.00011` (`[-0.00200, +0.00120]`, incl. 0) | `-0.00011` (`[-0.00200, +0.00120]`, incl. 0) |
| **5.5%** | `logreg` | `0.70970` | `0.70970` (`N/A`) | `0.66874` (`N/A`) | `0.71218` | `-0.04096` (`[-0.05223, -0.02875]`) | `-0.04096` (`[-0.05223, -0.02875]`) |
| **10.35%** | `hist_gb` | `0.85570` | `0.85715` (`24.81%` gap) | `0.85786` (`36.91%` gap) | `0.86155` | **`+0.00216`** (`[+0.00096, +0.00351]`) | `+0.00071` (`[-0.00063, +0.00238]`, incl. 0) |
| **10.35%** | `rf` | `0.84020` | `0.84020` (`0.00%`) | **`0.84211`** (`19.71%` gap) | `0.84989` | **`+0.00191`** (`[+0.00031, +0.00391]`) | **`+0.00191`** (`[+0.00031, +0.00391]`, excl. 0) |
| **10.35%** | `logreg` | `0.70555` | `0.70555` (`N/A`) | `0.70435` (`N/A`) | `0.70370` | `-0.00120` (`[-0.00995, +0.00880]`, incl. 0) | `-0.00120` (`[-0.00995, +0.00880]`, incl. 0) |

### Stress Test Takeaways
1. **At `5.5%` error share, ContextGuard does not outperform simple median imputation:** For `hist_gb`, ContextGuard (`0.86096`, `+0.00103` over dirty) performs identically within bootstrap uncertainty to filling missing values with the training column median (`0.86106`, diff `-0.00011`, CI `[-0.00106, +0.00120]`), and `rf` remains within noise (`-0.00011`).
2. **At `10.35%` error share, downstream value emerges cleanly:** Dirty-to-clean headroom grows to `+0.00585` (`hist_gb`) and `+0.00969` (`rf`). Both tree ensembles show statistically nonzero improvements over `dirty` (`hist_gb`: `+0.00216`, `36.91%` gap, CI `[+0.00096, +0.00351]`; `rf`: `+0.00191`, `19.71%` gap, CI `[+0.00031, +0.00391]`). Crucially, on **`rf`**, ContextGuard significantly beats `simple_reference` (`+0.00191`, CI `[+0.00031, +0.00391]`) because column-median imputation cannot correct extreme non-missing numeric outliers, whereas ContextGuard detects and repairs them. Even there, absolute ROC-AUC gains remain modest (`~0.002`), confirming that downstream ML lifts only become measurable once error density reaches ~10% and outlier corruption is non-trivial.

---

## 3. Upload Validation, Curated Demo Tables & Documentation

1. **Strict CSV Upload Parser (`src/service/upload_checks.py`):** Implements `read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame` returning an all-string DataFrame (`dtype=str`, no NaN coercion) or raising plain user-ready `ValueError` messages. Handles `.csv` extension validation, size limits, empty/whitespace/header-only payloads, UTF-8 (with/without BOM), Windows-1252, Latin-1 (rejecting binary/control payloads), delimiter auto-detection across comma, semicolon, tab, and pipe, RFC 4180 quoted fields (embedded delimiters, escaped quotes, newlines), single-column rejection, and empty/duplicate column headers. Verified by `21` unit tests in `tests/test_upload_checks.py`.
2. **Curated Demo Tables (`app/web/public/demo/`):** Packaged three small (~195–203 rows) zero-PII demo tables:
   - `beers_demo.csv` (`199 × 10`, `386` real errors) + `beers.yaml` (verifies `verified` + `needs review` repair states).
   - `soccer_demo.csv` (`203 × 10`, `154` real errors, no rule file — demonstrates `not verified` + `needs review`).
   - `billionaire_demo.csv` (`195 × 22`, `560` real errors, no rule file — demonstrates `not verified` + `needs review`).
3. **End-User & Dataset Documentation:** Authored `docs/USER_GUIDE.md`, `docs/DATA_CARD.md`, and demo provenance in `THIRD_PARTY.md`.
