# Milestone 6 Section Draft — Credit Significance, Enriched-Error Stress Test, Upload Checks & Demo Tables

Every quantitative claim in this draft traces directly to a script in `scripts/` and a summary CSV in `docs/tables/`. Because `SeriousDlqin2yrs` (`6.6833%` positive rate) is excluded before running ContextGuard so cleaning cannot alter target labels, all Credit error shares are computed over the `300,000` cleanable feature cells (`30,000 rows × 10 features`): **`2.6%`** (`subset1`, `subset2`), **`5.5%`** (`stress_5pct`), and **`10.35%`** (`stress_10pct`). Tree ensembles (`hist_gb`, `rf`) are our primary classifiers across `10` training seeds (`42..51`) and `1,000` paired bootstrap resamples on the locked `30,000` clean test rows; unscaled linear `logreg` is included strictly as a sensitivity check.

---

## 1. Credit Downstream Story: Why Error Density Matters (TA Points 2 & 2b)

### 1.1 Room to gain grows with the error share
The upper bound on downstream cleaning value—the dirty-to-clean oracle ceiling (`clean - dirty`, `10`-seed mean ROC-AUC)—scales steadily as feature corruption increases across real Credit subsets (no synthetic errors injected):

- **`2.6%` natural rate (`subset1`, `589` context-dependent auto-repairs):** `hist_gb` oracle ceiling **`+0.00399`** (`0.85637 -> 0.86036`); `rf` oracle ceiling **`+0.00473`** (`0.83689 -> 0.84162`).
- **`2.6%` disjoint split (`subset2`, `651` repairs, detection F1 `0.896`):** `hist_gb` oracle ceiling **`+0.00271`** (`0.86038 -> 0.86309`); `rf` oracle ceiling **`+0.00528`** (`0.84068 -> 0.84596`).
- **`5.5%` enriched errors (`stress_5pct`, `16,500` error cells, `1,149` repairs, detection F1 `0.919`):** `hist_gb` oracle ceiling **`+0.00464`** (`0.85993 -> 0.86457`); `rf` oracle ceiling **`+0.00610`** (`0.83918 -> 0.84528`).
- **`10.35%` enriched errors (`stress_10pct`, `31,061` error cells, all `27,495` error-bearing borrowers in pool, `1,718` repairs, detection F1 `0.908`):** `hist_gb` oracle ceiling **`+0.00585`** (`0.85570 -> 0.86155`); `rf` oracle ceiling **`+0.00969`** (`0.84020 -> 0.84989`).

### 1.2 The gain shows up at the highest error share
#### Gain over dirty by error share (`10`-seed mean ROC-AUC, `95%` paired bootstrap CI on `10`-seed ensemble)

| Error Share (Split) | Classifier (Role) | Dirty Mean | Cleaned Mean | Clean Oracle | Gain vs Dirty (`%` Gap) | `95%` Paired Boot CI vs Dirty | Diff vs `simple_reference` (`95%` CI) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| `2.6%` (`subset1`) | `hist_gb` *(primary)* | `0.85637` | `0.85837` | `0.86036` | `+0.00200` (`50.09%`) | `[+0.00082, +0.00311]` | — | Small gain (`subset1` only) |
| `2.6%` (`subset2`) | `hist_gb` *(primary)* | `0.86038` | **`0.86095`** | `0.86309` | `+0.00057` (`20.99%`) | `[-0.00021, +0.00120]` | — | Within noise (incl. `0`) |
| `5.5%` (`stress_5pct`) | `hist_gb` *(primary)* | `0.85993` | `0.86096` | `0.86457` | `+0.00103` (`22.10%`) | `[+0.00007, +0.00208]` | `-0.00011` (`[-0.00106, +0.00120]`) | Matches median fill |
| `10.35%` (`stress_10pct`) | `hist_gb` *(primary)* | `0.85570` | `0.85786` | `0.86155` | **`+0.00216`** (`36.91%`) | **`[+0.00096, +0.00351]`** | `+0.00071` (`[-0.00063, +0.00238]`) | Beats `dirty`, not median fill |
| `2.6%` (`subset1`) | `rf` *(primary)* | `0.83689` | `0.83658` | `0.84162` | `-0.00031` (`-6.66%`) | `[-0.00168, +0.00104]` | `simple_reference = dirty` | Within noise (incl. `0`) |
| `2.6%` (`subset2`) | `rf` *(primary)* | `0.84068` | `0.84065` | `0.84596` | `-0.00003` (`-0.54%`) | `[-0.00144, +0.00164]` | `simple_reference = dirty` | Within noise (incl. `0`) |
| `5.5%` (`stress_5pct`) | `rf` *(primary)* | `0.83918` | `0.83907` | `0.84528` | `-0.00011` (`-1.80%`) | `[-0.00200, +0.00120]` | `simple_reference = dirty` | Within noise (incl. `0`) |
| `10.35%` (`stress_10pct`) | `rf` *(primary)* | `0.84020` | **`0.84211`** | `0.84989` | **`+0.00191`** (`19.71%`) | **`[+0.00031, +0.00391]`** | `simple_reference = dirty` | Beats `dirty` (excl. `0`) |
| `2.6%` (`subset1`) | `logreg` *(sensitivity)* | `0.70995` | `0.70763` | `0.70973` | `-0.00232` (`N/A`) | `[-0.00839, +0.00460]` | `simple_reference = dirty` | Within noise (zero oracle headroom) |
| `2.6%` (`subset2`) | `logreg` *(sensitivity)* | `0.71168` | `0.67225` | `0.71550` | `-0.03943` (`N/A`) | `[-0.05042, -0.02726]` | `simple_reference = dirty` | Sentinel `98 -> 0` sensitivity |
| `5.5%` (`stress_5pct`) | `logreg` *(sensitivity)* | `0.70970` | `0.66874` | `0.71218` | `-0.04096` (`N/A`) | `[-0.05223, -0.02875]` | `simple_reference = dirty` | Sentinel `98 -> 0` sensitivity |
| `10.35%` (`stress_10pct`) | `logreg` *(sensitivity)* | `0.70555` | `0.70435` | `0.70370` | `-0.00120` (`N/A`) | `[-0.00995, +0.00880]` | `simple_reference = dirty` | Within noise (oracle `-0.00185`) |

To test whether the downstream ROC-AUC lift shifts across error-share tiers (`2.6%`, `5.5%`, `10.35%`) on the identical `30,000`-row test set, `scripts/credit_stress_test.py` runs `1,000` **cross-tier paired bootstrap resamples** (`docs/tables/m6_credit_trend_bootstrap.csv`). **A positive trend appears in only two of the four tree-model cases** (`hist_gb` anchored on `subset2`, and `rf` anchored on `subset1`), while the other two (`hist_gb` anchored on `subset1`, and `rf` anchored on `subset2`) include `0`:

| Natural Anchor (`2.6%`) | Classifier | Ensemble Gain (`2.6%`) | Ensemble Gain (`5.5%`) | Ensemble Gain (`10.35%`) | `10.35% - 2.6%` Diff (`95%` Boot CI) | OLS Slope per `+1%` (`95%` Boot CI) | Includes `0`? |
|---|---|---:|---:|---:|---|---|---|
| `subset1` | `hist_gb` | `+0.00190` | `+0.00109` | `+0.00224` | `+0.00034` (`[-0.00134, +0.00205]`) | `+0.000064` (`[-0.000147, +0.000280]`) | **Yes** (`True`) |
| `subset2` | `hist_gb` | `+0.00048` | `+0.00109` | `+0.00224` | **`+0.00174`** (`[+0.00033, +0.00320]`) | **`+0.000225`** (`[+0.000043, +0.000420]`) | **No** (`False`) |
| `subset1` | `rf` | `-0.00033` | `-0.00034` | `+0.00220` | **`+0.00247`** (`[+0.00005, +0.00469]`) | **`+0.000339`** (`[+0.000028, +0.000642]`) | **No** (`False`) |
| `subset2` | `rf` | `+0.00008` | `-0.00034` | `+0.00220` | `+0.00206` (`[-0.00028, +0.00442]`) | `+0.000291` (`[-0.000004, +0.000599]`) | **Yes** (`True`) |

`docs/tables/m6_credit_trend_bootstrap.csv` uses the **10-seed ensemble** across resamples (`0.00109` at `5.5%` and `0.00224` at `10.35%` for `hist_gb`), whereas `docs/tables/m6_credit_stress.csv` uses the **mean over the 10 individual seeds** (`0.00103` at `5.5%` and `0.00216` at `10.35%`), which accounts for the slight numerical difference.

### 1.3 Say what it is not (honest scope limits & failure modes)
1. **No dependable gain at natural `2.6%` error density:** At the natural `2.6%` rate the gain is small and does not repeat: `hist_gb` shows it on `subset1` but not on `subset2`, and `rf` shows none. It is larger at `10.35%`, where `hist_gb` and `rf` beat the dirty table, but `hist_gb` does not beat simple median fill. Specifically, `hist_gb` clears `0` on `subset1` (`+0.00200`) but drops inside noise on disjoint `subset2` (`+0.00057`, CI `[-0.00021, +0.00120]`), while `rf` stays within noise on **both** `subset1` (`-0.00031`) and `subset2` (`-0.00003`), confirming Milestone 5's single-seed `42` `rf` lift was run-to-run variance.
2. **At `5.5%` and `10.35%`, ContextGuard does NOT beat simple column-median imputation on `hist_gb`:**
   - At `5.5%`, the `hist_gb` gain over `dirty` (`+0.00103`, CI `[+0.00007, +0.00208]`) is the same as simple column-median fill (`+0.00113`, CI `[+0.00007, +0.00194]`; diff vs `simple_reference` is `-0.00011`, CI `[-0.00106, +0.00120]`), and `rf` remains within noise (`-0.00011`).
   - At `10.35%`, `hist_gb` (`+0.00216`, CI `[+0.00096, +0.00351]`) and `rf` (`+0.00191`, CI `[+0.00031, +0.00391]`) beat `dirty`, **but `hist_gb` still does not beat column-median fill** (`+0.00071` vs `simple_reference`, 95% CI `[-0.00063, +0.00238]`, includes `0`).
   - For `rf` and `logreg`, `simple_reference` is identical to `dirty` because scikit-learn requires column-median imputation inside the baseline preprocessing pipeline in both conditions.
3. **`logreg` sensitivity check and exact root cause:** As a linear sensitivity check without special-code indicators, `logreg` drops by `-0.03943` on `subset2` and `-0.04096` on `5.5%`. Single-column ablation proves this comes from `NumberOfTime60-89DaysPastDueNotWorse`, where ContextGuard repairs sentinel code `98` (or rare late counts) to `0` in **`25` rows on `subset2`** (all dirty `98 -> 0`, vs ground truth `0` in `6` rows and `1..4` in `19` rows) and **`114` rows on `stress_5pct`** (`{98: 43, 1: 41, 2: 25, 3: 3, 4: 2} -> 0`, vs ground truth `{1: 53, 2: 39, 0: 12, 3: 6, 4: 4}`). Applying only that column's repairs reproduces `-0.04429` (`0.71168 -> 0.66738`) on `subset2` and `-0.04375` (`0.70970 -> 0.66595`) on `5.5%`, whereas applying repairs only to `RevolvingUtilization` (`-0.00000` / `+0.00021`), `DebtRatio` (`-0.00002` / `+0.00010`), or `MonthlyIncome` (`+0.00016` / `+0.00006`) leaves ROC-AUC unchanged (`~0.000`). Full tables are in `docs/tables/m6_credit_significance.csv`, `docs/tables/m6_credit_stress.csv`, and `docs/tables/m6_credit_trend_bootstrap.csv`.

---

## 2. Upload Validation, Curated Demo Tables & Documentation

1. **Strict CSV Upload Parser (`src/service/upload_checks.py`):** Implements `read_table(data: bytes, filename: str, max_bytes: int) -> pd.DataFrame` returning an all-string DataFrame (`dtype=str`, no NaN coercion) or raising plain user-ready `ValueError` messages. Enforces `.csv` extension validation (after the job API converts `.xlsx`, `.xlsm`, `.xls`, `.ods`, `.json`, `.jsonl`, `.ndjson`, or Parquet uploads to CSV using the first non-empty sheet for workbooks), `20 MB` upload size limit, empty/whitespace/header-only rejection, UTF-8 (with/without BOM), Windows-1252, and Latin-1 decoding (rejecting binary/control payloads), delimiter auto-detection across comma, semicolon, tab, and pipe, RFC 4180 quoted fields, single-column rejection, and empty/duplicate column headers. Note that blank lines inside a CSV are silently dropped by `read_table`, so result row indices can differ from physical file line numbers. Verified by `21` unit tests in `tests/test_upload_checks.py`.
2. **Curated Demo Tables (`app/web/public/demo/`):** Packaged three small (~195–203 rows) demo tables containing public figures' names, no private data:
   - `beers_demo.csv` (`199 × 10`, `386` real errors) + `beers.yaml` (demonstrates `verified` + `needs review` repair states).
   - `soccer_demo.csv` (`203 × 10`, `154` real errors; generated with Llama 3.1, see its licence; no rule file — demonstrates `not verified` + `needs review`).
   - `billionaire_demo.csv` (`195 × 22`, `560` real errors; no rule file — demonstrates `not verified` + `needs review`).
3. **End-User & Dataset Documentation:** Authored/updated `docs/USER_GUIDE.md` (`Safe mode` default, multi-format uploads converted to CSV via the first sheet with data, optional `.yaml` rule upload, `20 MB` limit, plain-text `P(error)` and `P_min(repair)`, non-refusing table checks with **Apply the repairs that passed the gate**, blank-line row-number note, and developer HTTP notes at the end), `docs/DATA_CARD.md`, and demo provenance appended below the preserved `main` table in `THIRD_PARTY.md`.
