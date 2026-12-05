# ContextGuard Data Card

This Data Card documents every dataset used across ContextGuard's core benchmark validation/test splits, unseen-table evaluation, downstream Credit classification, and deployed web demo tables.

---

## 1. Core Benchmark Tables (Training, Validation & Test)

All core tables originate from the Raha benchmark (`github.com/BigDaMa/raha`, Apache-2.0) and follow the entity-grouped 70% train / 15% validation / 15% test split designed in Milestone 2 so no shared entity key spans across splits. Three core tables carry independent validation rules (`configs/validation/{hospital,flights,beers}.yaml`):

| Table | Rows × Data Cols | Error Cells (Raha) | Error Rate | Dominant Error Types | Validation Rules | Source & Licence |
|---|---:|---:|---:|---|---|---|
| **Hospital** | 1,000 × 19 | 509 | 2.68% | Rule violations (408), typos / pattern violations (101) | `hospital.yaml` (12 column rules, 3 FDs, 1 concat key) | US CMS Hospital Compare via Raha (`Apache-2.0`) |
| **Flights** | 2,376 × 6 | 4,920 | 34.51% | Missing/`Not Available` times (2,312), pattern (1,459), rule/FD conflicts (1,149) | `flights.yaml` (IATA flight pattern, clock-time format, `flight -> times` FD) | Deep-web flight sources via Raha (`Apache-2.0`) |
| **Beers** | 2,410 × 10 | 4,362 | 18.10% | Unit/pattern artifacts e.g. `12.0 oz` (3,077), missing values incl. `N/A` (1,132), rule violations (153) | `beers.yaml` (6 column specs, `brewery_id -> name/city/state` FD, unique `id`) | Craft Beers via Raha (`Apache-2.0`) |

*(Two additional core Raha tables without YAML rule files—`Rayyan` at 1,000 × 11 [8.62% errors] and `Movies` at 7,390 × 17 [6.11% errors]—are also part of the 70/15/15 core split; `Tax` [20,000-row sample] is used with format-artifact isolation.)*

---

## 2. Unseen Evaluation & Downstream Test Tables (Strict Holdout)

None of the six unseen tables was inspected to fit thresholds, select checkpoints, or engineer detectors or rules. Every error count matches Milestone 1 audit counts 100% (`docs/tables/m5_unseen_data_summary.csv`).

| Table | Role | Rows × Data Cols | Total Cells | Real Error Cells | Error Rate | Dominant Error Types | Ground Truth & Source |
|---|---|---:|---:|---:|---:|---|---|
| **Restaurant** | Unseen Eval | 12,007 × 11 | 132,077 | 633 | 0.48% | Pattern/format/spelling variants (633) | CleanML via TableEG release |
| **Marketing** | Unseen Eval | 8,993 × 14 | 125,902 | 26,815 | 21.30% | In-column valid category swaps (24,121), missing demographic blanks (2,694) | CleanML via TableEG release |
| **Soccer** | Unseen Eval | 1,999 × 10 | 19,990 | 796 | 3.98% | Entity name/stadium typos (597), numeric birthyear/season outliers (199) | BART via TableEG (`test_dataset/`) |
| **Billionaire** | Unseen Eval | 2,614 × 22 | 57,508 | 5,195 | 9.03% | Pattern/taxonomy swaps (3,049), missing values (1,386), rule breaks (742), other (18) | ZeroED benchmark (`ZeroED/data/`) |
| **German** | Unseen Eval | 5,000 × 9 | 45,000 | 18,678 | 41.51% | Missing address/region fields (12,087), abbreviations & spelling variants (6,292), rule errors (295) | Clean Me If You Can (`AddressTable`, DE slice, Zenodo / ODbL 1.0) |
| **Credit** | Downstream Test | 150,000 × 11 | 1,650,000 | 38,936 | 2.36% (all 11 cols) / 2.6% (10 features) | Missing values in `MonthlyIncome` & `NumberOfDependents` (33,655), extreme numeric outliers (5,281) | Kaggle *Give Me Some Credit* via TableEG |

#### M6 Credit 30,000-Row Subsets (Feature-Cell Error Shares Over 10 Cleanable Features)
Because the binary delinquency label `SeriousDlqin2yrs` is removed before running ContextGuard (so cleaning can never modify labels), Credit cleaning error shares are measured over the `300,000` feature cells (`30,000 rows × 10 features`), with default prevalence locked at `6.6833%` (`2,005 / 30,000`):

| Subset | Role | Feature Error Cells | Feature Error Share | Total Rows | Disjoint from Locked 30k Test? |
|---|---|---:|---:|---:|---|
| **`subset1`** (M5 natural) | Primary Credit downstream | 7,808 / 300,000 | **2.6%** (`2.60%`) | 30,000 | Yes |
| **`subset2`** (M6 replication) | Disjoint natural replication | 7,806 / 300,000 | **2.6%** (`2.60%`) | 30,000 | Yes (also disjoint from `subset1`) |
| **`stress_5pct`** | Enriched real-error tier 1 | 16,500 / 300,000 | **5.5%** (`5.50%`) | 30,000 | Yes (unique real borrowers) |
| **`stress_10pct`** | Enriched real-error tier 2 | 31,061 / 300,000 | **10.35%** (`10.35%`) | 30,000 | Yes (all 27,495 error rows in pool) |

---

## 3. Web Demo Tables (`app/web/public/demo/`)

Three small demo tables (~195–203 rows each) are bundled with the deployed UI so users can test all three repair states (`verified`, `not verified`, `needs review`) immediately without downloading raw datasets:

| Demo CSV | Rows × Cols | Real Error Cells | Error Rate | Accompanying Rule File | Repair States Demonstrated | Licence |
|---|---:|---:|---:|---|---|---|
| `beers_demo.csv` | 199 × 10 | 386 | 19.40% | `beers.yaml` (6 column rules, 2 relations) | **`verified`**, `needs review` | Apache-2.0 |
| `soccer_demo.csv` | 203 × 10 | 154 | 7.59% | None (unseen) | **`not verified`**, `needs review` | Generated with Llama 3.1, see its licence |
| `billionaire_demo.csv` | 195 × 22 | 560 | 13.05% | None (unseen) | **`not verified`**, `needs review` | ZeroED benchmark |

---

## 4. Ground-Truth Construction & Format-Artifact Filtering

- **Raha Normalization (`scripts/prepare_unseen_data.py::normalize_raha`):** Every dirty-vs-clean comparison applies Raha's 3-step canonicalization: (1) unescape HTML entities (`&amp;` -> `&`), (2) collapse whitespace runs (`[\t\n\r ]+` -> single space), and (3) strip leading/trailing whitespace.
- **Format-Artifact Isolation (`is_format_artifact`):** Numeric representation quirks (e.g., `1.0` vs `1.000000` or `45` vs `45.0`) are separated from genuine errors. On **Credit**, naive string equality flagged `350,404` discrepancies; filtering out **`315,466` floating-point format artifacts** isolated the exact **`38,936` real data errors** matching the Milestone 1 audit.
- **No Synthetic Errors on Unseen or Stress Subsets:** Both disjoint 30,000-row Credit subsets (`subset1` and `subset2`, `2.6%` feature error share) and the enriched-error stress subsets (`stress_5pct` at `5.5%` and `stress_10pct` at `10.35%` feature error share) are sampled exclusively from real Credit errors without injecting synthetic noise, and `SeriousDlqin2yrs` is removed prior to cleaning.

---

## 5. Privacy, Licensing & Ethical Safeguards

- **Raw Datasets Git-Ignored:** Large external benchmarks (`data/raw/`, `data/processed/`, `data/unseen/`) remain git-ignored and are never redistributed in source control. Only the three small demo CSVs (~195–203 rows) are committed under `app/web/public/demo/`.
- **Public Figures' Names, No Private Data in Demo Tables:** Demo CSVs were explicitly chosen to exclude residential street addresses (`German`), phone numbers (`Hospital`, `Restaurant`), and personal consumer credit profiles (`Credit`). `beers_demo.csv` contains public brewery/product data, `soccer_demo.csv` contains public club/stadium figures (generated with Llama 3.1, see its licence), and `billionaire_demo.csv` contains public figures' names, no private data.
- **ODbL 1.0 Isolation:** Derived artifacts from the German address slice remain strictly test-only under ODbL 1.0 with attribution to OpenStreetMap contributors (`THIRD_PARTY.md`).

---

## 6. Known Limitations & Edge Cases

1. **Ultra-Low Error Rates (`Restaurant` at 0.48%):** When less than 1% of cells are corrupted, even a low false-positive rate (a few hundred candidate flags across 132,077 cells) outnumbers true errors and collapses automatic precision (`0.009`). Ultra-low-error tables should use **Safe mode** (ContextGuard warns but does not refuse the table).
2. **Valid-Looking Category Swaps (`Marketing` at 21.30%):** ~90% of Marketing's 26,815 errors are valid demographic category values placed in the wrong row (e.g., valid age bracket swapped with another valid bracket). Because single-column statistics and pattern detectors look normal, no unsupervised detector flags them (recall bounded near ~10–13%).
3. **Missing-Value Dominance (`Credit` at 2.36%):** **86.4% (`33,655` of `38,936`)** of Credit errors are empty cells (`MonthlyIncome`, `NumberOfDependents`). Modern tree ensembles (`HistGradientBoosting`) handle missingness natively or via simple column-median imputation, leaving small dirty-to-clean headroom (~0.004 ROC-AUC) at the natural 2.36% error rate.
4. **Ambiguity of Empty Cells Across Benchmarks:** Some benchmarks label blanks as legitimate values (`Hospital` validation has 966 valid blanks vs 359 error blanks), whereas others (`Credit`, `Marketing`, `German`) treat missing entries as errors. Users must confirm missing-value policy during review.
