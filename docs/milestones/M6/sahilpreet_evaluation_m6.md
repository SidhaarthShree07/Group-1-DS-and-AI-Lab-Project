# Milestone 6 Evaluation Update & TA Point 3: Conservative Mode and Detector Service

**Author:** Sahilpreet  
**Role:** Evaluation, Calibration, Gating & CPU Detector Service  
**Sources:** [`docs/tables/m5_final_rows.csv`](../../tables/m5_final_rows.csv), [`docs/tables/m5/x10_pass_rules_summary.csv`](../../tables/m5/x10_pass_rules_summary.csv), [`docs/tables/m5/x11_unseen_priors.csv`](../../tables/m5/x11_unseen_priors.csv), [`docs/tables/m5/x15_hallucination_groundedness.csv`](../../tables/m5/x15_hallucination_groundedness.csv), [`docs/tables/m6_conservative_mode.csv`](../../tables/m6_conservative_mode.csv), [`docs/tables/m6_service_timings.csv`](../../tables/m6_service_timings.csv)

---

## 1. Final Evaluation Numbers (Table-by-Table)

Every figure below is computed directly from the saved run outputs (`final_val`, `final_unseen_*`, and M4 test runs) with no table averages used as the headline.

### 1.1 Final M5 Pipeline Detection and Applied-Repair Quality

From [`docs/tables/m5_final_rows.csv`](../../tables/m5_final_rows.csv) (`final_pipeline`, `decision not keep` row; 20 labelled rows excluded on unseen test tables):

| Split | Table | Scored Cells | True Errors | Precision | Recall | F1 | Applied Repairs | Applied Wrong | Wrong % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | Hospital | 2,907 | 79 | 0.923 | 0.911 | 0.917 | 67 | 1 | 1.49% |
| Validation | Flights | 2,160 | 723 | 0.949 | 0.744 | 0.834 | 282 | 0 | 0.00% |
| Validation | Beers | 3,630 | 679 | 0.988 | 1.000 | 0.994 | 678 | 2 | 0.29% |
| Validation | Rayyan | 1,650 | 141 | 0.793 | 0.950 | 0.865 | 68 | 9 | 13.24% |
| Validation | Movies | 18,853 | 1,054 | 0.974 | 0.958 | 0.966 | 916 | 2 | 0.22% |
| Unseen Test | Soccer | 19,790 | 789 | 0.977 | 0.688 | 0.807 | 215 | 13 | 6.05% |
| Unseen Test | German | 44,817 | 18,599 | 0.976 | 0.649 | 0.780 | 5,451 | 82 | 1.50% |
| Unseen Test | Billionaire | 57,050 | 5,131 | 0.938 | 0.648 | 0.766 | 1,418 | 57 | 4.02% |
| Unseen Test | Marketing | 125,622 | 26,772 | 0.998 | 0.097 | 0.177 | 320 | 43 | 13.44% |

On **Restaurant** (all 132,077 cells, `m6_conservative_mode.csv` / `x11_unseen_priors.csv`), the table has a 0.48% error rate (0.42% among candidates); the pipeline applies 59 `"not verified"` repairs, of which **58 are wrong (98.31%)** and 1 is right, while withholding 268 flagged cells for review.

### 1.2 Threshold Calibration, EM Priors, and Hallucination Suppression

- **Threshold & Calibration Check (X10, [`x10_pass_rules_summary.csv`](../../tables/m5/x10_pass_rules_summary.csv)):** Lowering $t_1$ from `0.500` to `0.378` dropped mean test F1 from `0.7445` to `0.7357` (failing on Hospital, Movies, Rayyan); lowering repair confidence $t_2$ from `0.900` to `0.648` raised gate-level FRR from `3.40%` to `6.51%`. Both baselines (`t1 = 0.500`, `t2 = 0.900`) were kept, and temperature scaling `T = 0.826` passed (ECE improved on all 5 test tables).
- **Unsupervised EM Priors (X11, [`x11_unseen_priors.csv`](../../tables/m5/x11_unseen_priors.csv)):** Candidate-level EM priors (`estimate_prior_em`) recover prevalence shift without labels: German `0.9187` (true `0.8869`), Billionaire `0.5665` (true `0.5455`), Soccer `0.2183` (true `0.2970`), Marketing `0.2815` (true `0.4073`), and Restaurant `0.0494` (true `0.0042`, down 10× from the `0.50` default).
- **Hallucination & Groundedness (X15, [`x15_hallucination_groundedness.csv`](../../tables/m5/x15_hallucination_groundedness.csv)):** The confidence gate (`p_repair_min >= 0.90`) cuts gated hallucination rates to `0.00%` on Beers, Flights, Hospital, Movies, and Marketing (`0.24%` on German, `2.23%` on Billionaire, `4.61%` on Soccer, `13.24%` on Rayyan), and cuts clean-cell corruptions on German from `247` to `5` and Billionaire from `217` to `31`. On Restaurant, 46 of 59 gated repairs (`77.97%`) remain ungrounded and 58 clean cells are corrupted.

---

## 2. TA Point 3: Conservative Repair Modes and Label-Free Table Checks

Script: [`scripts/conservative_mode_replay.py`](../../../scripts/conservative_mode_replay.py) · Table: [`docs/tables/m6_conservative_mode.csv`](../../tables/m6_conservative_mode.csv)

### 2.1 Three Repair Modes in the Application

The state of a flagged cell does not depend on the mode. It is what the gate and the rules say about the repair: `verified` (a rule in `rules_path` confirms it), `not_verified` (it passed the gate and no rule covers the column) or `needs_review` (everything else, including flags without a repair). `finish` returns the same states in all three modes. The mode only decides what the job API applies:

1. **`review` (default for any new uploaded table):** nothing is applied automatically; every flagged cell (`p_error >= 0.5`) is shown with its state for a person to accept or reject.
2. **`verified`:** only `verified` repairs are applied, and only when the user supplies a validation YAML (`rules_path`); the rest wait for review.
3. **`automatic`:** `verified` repairs and `not_verified` repairs that passed the gate (`p_error >= 0.8`, `p_repair_min >= 0.9`, non-contested) are applied. The label-free table checks below only **warn**: when they fail, the results page shows the warning and holds the repairs back (except the ones a rule confirms) until the user chooses "Apply the repairs that passed the gate" or reviews them one by one. The decision stays with the user; ContextGuard does not refuse to process any table.

### 2.2 Thresholds Chosen on Core Validation Tables Only

On the five core validation splits (`final_val`: Hospital, Flights, Beers, Rayyan, Movies), the label-free checks take the following ranges:

| Check | Formula (dirty table + model probs only) | Validation Range (`final_val`) | Threshold Chosen on Validation |
|---|---|---|---:|
| **Estimated table error rate (`error_rate`)** | `em_cand_prior * n_candidates / n_cells` | `0.0257` (Hospital) to `0.2534` (Flights) | **`>= 0.020`** |
| **Candidate flag share (`flag_share`)** | `n_candidates / n_cells` (post D2 filter) | `0.1371` (Movies) to `0.2940` (Flights) | **`<= 0.350`** |
| **Column flag concentration (`col_concentration`)** | `max_col(candidates) / n_candidates` | `0.2677` (Flights) to `0.3601` (Beers) | **`<= 0.500`** |
| **In-column repair share (`repairs_in_column`)** | Share of proposed repairs in column's dirty values | `0.0852` (Movies) to `0.9649` (Flights) | **`>= 0.050`** |
| **Max column D2 fire rate (`d2_fire_rate`)** *(warning)* | `max_col(d2_flags / n_rows)` | `0.0444` (Flights) to `0.7764` (Movies) | Warn if `> 0.500` |

Note on `d2_fire_rate`: Movies (`0.7764`), German (`0.9534`), and Billionaire (`0.7816`) have high raw D2 rates in free-text/address/name columns, which the D2 fire-rate filter (`0.50`) already strips from candidates before inference. Accordingly, `d2_fire_rate > 0.500` surfaces an informational warning without blocking `automatic` mode.

### 2.3 Single Replay on the Unseen Tables (No New Model Calls)

| Split | Table | `error_rate_em` | `flag_share` | `col_conc` | `d2_fire_rate` | `repairs_in_col` | Checks Passed? | Auto Applied (Wrong / %) | Conservative Applied (Wrong) |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| Core Val | Hospital | 0.0257 | 0.1644 | 0.3201 | 0.0458 | 0.9487 | **Yes** | 67 (1 / 1.49%) | 67 (1) |
| Core Val | Flights | 0.2534 | 0.2940 | 0.2677 | 0.0444 | 0.9649 | **Yes** | 282 (0 / 0.00%) | 282 (0) |
| Core Val | Beers | 0.1905 | 0.2777 | 0.3601 | 0.2920 | 0.2590 | **Yes** | 678 (2 / 0.29%) | 678 (2) |
| Core Val | Rayyan | 0.0702 | 0.2673 | 0.2971 | 0.1400 | 0.0952 | **Yes** | 68 (9 / 13.24%) | 68 (9) |
| Core Val | Movies | 0.0559 | 0.1371 | 0.3273 | 0.7764 | 0.0852 | **Yes** | 916 (2 / 0.22%) | 916 (2) |
| Unseen | Soccer | 0.0243 | 0.1112 | 0.2516 | 0.2796 | 0.8007 | **Yes** | 217 (13 / 5.99%) | 217 (13) |
| Unseen | German | 0.2990 | 0.3254 | 0.2775 | 0.9534 | 0.9146 | **Yes** | 5,476 (82 / 1.50%) | 5,476 (82) |
| Unseen | Billionaire | 0.0663 | 0.1170 | 0.1343 | 0.7816 | 0.8343 | **Yes** | 1,435 (67 / 4.67%) | 1,435 (67) |
| Unseen | Marketing | **0.0199** | 0.0707 | **0.6438** | 0.0301 | 0.9866 | **No** | 320 (43 / 13.44%) | **0 (0)** |
| Unseen | Restaurant | **0.0007** | 0.0143 | 0.4324 | 1.0000 | 0.1791 | **No** | 59 (58 / 98.31%) | **0 (0)** |

**Conclusion:** The validation-chosen checks would have warned against automatic repair on both **Restaurant** (98.31% wrong, 58 of 59 repairs) and **Marketing** (13.44% wrong, 43 of 320 repairs; 64.4% of its flags sit in one column and the EM table error rate is `0.0199`, just under the `0.020` limit, so the concentration check is the stronger reason), and would have let **Soccer**, **German** and **Billionaire** pass. In the app a failed check is a warning, not a refusal: the table is still processed, the repairs wait until the user chooses to apply them, and the app still defaults to `review` for every newly uploaded table. The "Conservative Applied" column shows what would have been applied if the user had followed the warning.

---

## 3. Detector, Context, Gate, and Validator Service (`src/service/detector_stage.py`)

`prepare(df, table_name, rules_path=None)` and `finish(df, candidates, answers, mode, rules_path=None)` package the frozen M5 pipeline flags (`--m5-detectors --d2-fire-gate 0.5 --blank-context --evidence-threshold 0.5 --skip-missing-keys --weighted-majority --repair-conf 0.9 --contested-threshold 0.7`) for the Job API. Uploaded tables never auto-load shipped validation files by name; rules are loaded strictly from `rules_path` when supplied. In `finish`, validation always runs with `apply_unverified=True`, so `review`, `verified`, and `automatic` return the same cell states (`verified`, `not_verified`, `needs_review`) and the Job API decides which repairs to apply from the mode and state.

### M3 Subset Stage Timings (`docs/tables/m6_service_timings.csv`)

Measured on the 100-row M3 subset (`Hospital` 1,900 cells, `Flights` 600 cells, `Beers` 1,000 cells) via [`scripts/benchmark_detector_stage.py`](../../../scripts/benchmark_detector_stage.py):

| Table | Candidates | Flagged | Mode (`rules_path`) | Verified / Not Verified / Review | Detect (s) | Context (s) | Gate (s) | Validate (s) | Total CPU (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Hospital | 325 | 52 | `review` (`None`) | 0 / 47 / 5 | 0.5201 | 1.4299 | 0.1456 | 0.0042 | 2.0998 |
| Hospital | 325 | 52 | `verified` (`hospital.yaml`) | 47 / 0 / 5 | 0.5201 | 1.4299 | 0.1505 | 1.7176 | 3.8181 |
| Hospital | 325 | 52 | `automatic` (`None`) | 0 / 47 / 5 | 0.5201 | 1.4299 | 0.1465 | 0.0043 | 2.1008 |
| Flights | 199 | 182 | `review` (`None`) | 0 / 96 / 86 | 0.0576 | 0.1306 | 0.0148 | 0.0038 | 0.2068 |
| Flights | 199 | 182 | `verified` (`flights.yaml`) | 31 / 0 / 151 | 0.0576 | 0.1306 | 0.0146 | 0.7381 | 0.9409 |
| Flights | 199 | 182 | `automatic` (`None`) | 0 / 96 / 86 | 0.0576 | 0.1306 | 0.0155 | 0.0038 | 0.2075 |
| Beers | 300 | 192 | `review` (`None`) | 0 / 190 / 2 | 0.0989 | 0.0778 | 0.0337 | 0.0086 | 0.2190 |
| Beers | 300 | 192 | `verified` (`beers.yaml`) | 188 / 1 / 3 | 0.0989 | 0.0778 | 0.0338 | 0.9254 | 1.1359 |
| Beers | 300 | 192 | `automatic` (`None`) | 0 / 190 / 2 | 0.0989 | 0.0778 | 0.0353 | 0.0300 | 0.2420 |

---

## 4. Reproduction Commands

```bash
# Conservative-mode replay (validation threshold selection + unseen-table replay)
python scripts/conservative_mode_replay.py --runs-dir M4_run_outputs/m5_final --out docs/tables/m6_conservative_mode.csv

# M3 subset service stage benchmark
python scripts/benchmark_detector_stage.py --m3-dir M4_run_outputs/m4_e3_all_ft --out docs/tables/m6_service_timings.csv

# Automated tests for the detector service, mode routing, rules isolation, and table checks
python -m pytest tests/test_m6_detector_stage.py -v
```
