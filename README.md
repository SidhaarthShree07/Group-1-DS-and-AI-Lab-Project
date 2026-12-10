<div align="center">

# ContextGuard

**Find the wrong cells in a table, say what is wrong, and repair only what can be checked.**

A small language model that runs locally, fine-tuned for cell-level data cleaning, with an independent validation layer in front of every automatic repair.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12-3776AB.svg)
![Model](https://img.shields.io/badge/model-Gemma%204%20E4B--it%20%2B%20LoRA-orange.svg)
![Tests](https://img.shields.io/badge/tests-261-brightgreen.svg)
![Stage](https://img.shields.io/badge/stage-Milestone%206-informational.svg)

[Overview](#overview) ·
[Architecture](#architecture) ·
[Results](#results) ·
[Web app](#web-app) ·
[Quick start](#quick-start) ·
[Repository layout](#repository-layout) ·
[Design decisions](#design-decisions) ·
[Limitations](#limitations) ·
[Progress](#project-progress) ·
[Team](#team)

*DSAI Lab course project · IIT Madras BS in Data Science and Applications · Group 1*

</div>

---

## Overview

A well-formed value can still be wrong given the rest of its row. ContextGuard takes a CSV, flags suspicious cells, names the error type (missing value, pattern, rule violation, outlier), proposes a repair and attaches a confidence. Every repair is labelled by how it was checked: **verified** (an independent rule confirms it), **not verified** (the model repaired it and no rule covers the column) or **needs review** (withheld for a person). Every applied repair keeps its old value in a change log, so it can be reverted.

| | |
|---|---|
| **Model** | Gemma 4 E4B-it, fine-tuned with LoRA and merged; the final model averages the weights of three fine-tuned versions. Run locally, no hosted model. |
| **Model download** | [Hugging Face: Shree-007/contextguard-gemma-4-e4b-blend](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) (weights CC BY-NC 4.0, code Apache-2.0) |
| **Live app** | [contextguard-web.vercel.app](https://contextguard-web.vercel.app): use the access code from the team, or press **Try the demo** on the sign-in screen to watch a full run without one |
| **Unseen tables, mean F1 on five tables it never saw** | **0.507** (Raha and Baran with 20 labelled rows 0.454, dBoost 0.262, HoloClean 0.229) |
| **Repairs applied without a human, unseen tables** | wrong 1.5% to 13.4% of the time on four tables (Raha and Baran: 21% to 77%) |
| **Core test tables (M4 model)** | mean F1 **0.741**; applied repairs 975 right, 13 wrong |
| **Labels needed** | None from the table being cleaned |

<details>
<summary><b>Why not an existing cleaner?</b></summary>

Rule systems (NADEEF, HoloClean) need constraints written for every dataset. Statistical detectors flag rare values, but a rare value is often correct, and a wrong value that looks ordinary is missed. Learning-based cleaners (Raha, Baran) need labelled rows for every new table. Recent LLM-based cleaners mostly rely on large hosted models, detect without repairing, and report no calibrated confidence. ContextGuard asks whether a small, locally run, fine-tuned model that sees the row, the column's usual behaviour and cross-column evidence can detect, type and repair errors safely. The full problem statement is in [`docs/milestones/M1/`](docs/milestones/M1/).

</details>

## Architecture

![ContextGuard pipeline: detectors, context, model, gate, validation, and the three states of a repair](docs/figures/m6/pipeline.svg)

| Stage | What it does | Code |
|:--:|---|---|
| **1** | Cheap detectors choose the candidate cells (the M5 detector set). A cell flagged only by D2 is not sent when D2 flags more than half of its column. Only candidates reach the model, so cost grows with the number of candidates, not with the table size. | [`src/detectors/`](src/detectors/) |
| **2** | One prompt per candidate, built from the **dirty table only**: the row with the suspect cell marked, a column profile, dependency evidence and similar rows. For an empty cell the profile adds the column's closed value set and how full the row is. The same code builds the training and inference prompts. | [`src/profiling/context.py`](src/profiling/context.py) |
| **3** | The model answers in JSON (`is_error`, `error_type`, `evidence`, `repair`). The answer starts with a fixed prefix, so the first generated token is the decision and P(error) is read from it. | [`src/llm/infer.py`](src/llm/infer.py) |
| **4** | Flag at P ≥ 0.5. Repair at P ≥ 0.8, and only if the model is sure of the repair value (minimum token probability ≥ 0.9). Thresholds were fixed before the runs, not tuned. | `gate_decision` in [`scripts/run_pipeline.py`](scripts/run_pipeline.py) |
| **4b** | Every repair the gate accepts is checked against independent rules: format, range, permitted values, relations between columns and rows, and record consistency before and after. A confirmed repair is *verified*; in a column no rule covers it is applied as *not verified*; a rejected one *needs review*. Passing is consistency validation, not proof of correctness. | [`src/validation/repair_validator.py`](src/validation/repair_validator.py) · [`configs/validation/`](configs/validation/) |
| | Scoring of every cell at its natural error rate | [`src/evaluation/metrics.py`](src/evaluation/metrics.py) |

**Outputs of one run** (`outputs/runs/<run-id>/`, not committed; summary tables are copied to `docs/tables/`):

| File | Content |
|---|---|
| `predictions.jsonl` | one record per candidate cell: raw answer, parsed fields, P(error), decision |
| `change_log.csv` | old and new value of every applied repair |
| `validation_log.jsonl` | every check, its source, before/after result and outcome |
| `metrics.json`, `stage_times.csv`, `run.json` | scores, time per stage, arguments and library versions |

The final configuration is the option set in [`scripts/run_m5_final.sh`](scripts/run_m5_final.sh) (Milestone 5); the M4 configuration is kept in [`configs/m4_final_pipeline.yaml`](configs/m4_final_pipeline.yaml). Architecture and design decisions in depth: the [Milestone 3](docs/milestones/M3/Milestone3_Report.md), [Milestone 4](docs/milestones/M4/Milestone4_Report.md) and [Milestone 5](docs/milestones/M5/Milestone5_Report.md) reports.

## Results

### Unseen tables (Milestone 5, final pipeline)

The final pipeline was run once on each of five tables it never saw during training or model choice. Every method is scored on the same cells: Raha's 20 labelled rows are left out, and so are cells that differ only by a number format ([`docs/tables/m5_final_rows.csv`](docs/tables/m5_final_rows.csv), [`m5_baselines_unseen.csv`](docs/tables/m5_baselines_unseen.csv)).

| Table | Error rate | **ContextGuard** | Raha + Baran, 20 labels | dBoost | HoloClean | Applied repairs wrong |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| Soccer | 4.0% | **0.807** | 0.458 | 0.108 | 0.023 | 6.0% |
| Billionaire | 9.0% | **0.766** | 0.572 | 0.353 | 0.423 | 4.0% |
| German | 41.5% | 0.780 | **0.873** | 0.433 | 0.675 | 1.5% |
| Marketing | 21.3% | 0.177 | 0.366 | **0.413** | 0.027 | 13.4% |
| Restaurant | 0.5% | 0.006 | 0.000 | 0.002 | 0.000 | 98.3% |
| **Mean** | | **0.507** | 0.454 | 0.262 | 0.229 | |

Precision is above 0.93 on Soccer, Billionaire and German. Two tables show where the pipeline stops: on **Marketing** 90% of the errors are valid category values in the wrong row and no detector sends them to the model (recall 0.097); on **Restaurant** only 0.5% of cells are wrong, so a few false flags outweigh the errors. Restaurant scores 0.006 with the D2 filter and 0.021 without it, because the filter withholds 622 of its 633 errors. The unseen tables have no rule files, so every repair there is *not verified*.

**Choosing the final model** (validation splits of the five core tables, 29,200 cells): the weight average of the M4 model and two retrains has the best F1 (0.932), precision (0.950) and calibration (ECE 0.014) and the fewest false flags (129) of the four models; see the [M5 report](docs/milestones/M5/Milestone5_Report.md), Section 6.1.

**Downstream (Credit, 30,000 rows).** Milestone 6 tested whether training on the cleaned file beats training on the dirty one, with 10 training seeds and 1,000 paired bootstrap resamples on the same clean test split ([`docs/tables/m6_credit_significance.csv`](docs/tables/m6_credit_significance.csv), [`m6_credit_stress.csv`](docs/tables/m6_credit_stress.csv)). The gain grows with the error rate:

| Share of feature cells wrong | Gradient boosting, ROC-AUC gain | Random forest, ROC-AUC gain |
|:--:|:--:|:--:|
| 2.6% (natural, two disjoint subsets) | +0.0020 and +0.0006 | -0.0003 and -0.0000 (no gain) |
| 5.5% | +0.0010 | -0.0001 (no gain) |
| 10.35% | +0.0022 | **+0.0019** (95% interval +0.0003 to +0.0039) |

At the natural rate the gain is small and does not repeat; at 10.35% both models beat the dirty table. Gradient boosting handles empty cells itself, so a simple column-median fill matches it at 5.5% and is not beaten at 10.35%; for the random forest median filling does nothing. Logistic regression has no dirty-to-clean gap.

**Table checks (Milestone 6).** Before anything is applied automatically, four label-free checks look at the table (estimated error rate at least 0.020, flagged share at most 0.35, no more than half of the flags in one column, at least 5% of the repairs already seen in the column). Marketing and Restaurant fail them, which takes their wrong applied repairs from 101 (43 and 58) to 0; Soccer, German and Billionaire pass ([`docs/tables/m6_conservative_mode.csv`](docs/tables/m6_conservative_mode.csv)).

### Core test splits (Milestone 4 model)

Raha's 20 labelled rows are left out of scoring for every method ([`docs/tables/m4_test_vs_baselines.csv`](docs/tables/m4_test_vs_baselines.csv)).

| Table | **ContextGuard** | HoloClean | dBoost | Raha, 20 labels |
|---|:--:|:--:|:--:|:--:|
| Hospital | **0.886** | 0.842 | 0.350 | 0.350 |
| Flights | 0.852 | 0.087 | 0.566 | **0.898** |
| Beers | **0.972** | 0.106 | 0.537 | 0.903 |
| Rayyan | **0.493** | 0.000 | 0.299 | 0.014 |
| Movies | **0.503** | 0.000 | 0.422 | 0.000 |
| **Mean** | **0.741** | 0.207 | 0.435 | 0.433 |

Applied repairs on the same cells: Hospital 55 right / 0 wrong, Flights 325 / 13, Beers 595 / 0. Rayyan and Movies have no rule file, so their repairs go to review.

### What each step of the pipeline added (Milestone 4)

Validation subset, 3,500 cells.

| Configuration | Detection F1 | Gate repairs (right / wrong) |
|---|:--:|:--:|
| Base model, detectors D1–D6 | 0.570 | |
| Fine-tuned, detectors D1–D6 | 0.714 | 156 / 113 |
| + D7 format detector | 0.890 | 274 / 113 |
| + entity evidence in the prompt | 0.894 | 330 / 36 |
| **+ repair-confidence gate (final)** | **0.894** | **313 / 8** |

### Repair validation layer

On the fine-tuned run (validation subset) the layer turns **113 wrong gate repairs into 5** (false-repair rate 42.0% → 3.6%), at the cost of 21 correct repairs sent to review. It takes about 4 ms per repair. In the final pipeline the repair-confidence gate already removes most wrong repairs, so the layer removes fewer. Details: report Section 13 and [`docs/tables/m4_validation_comparison.csv`](docs/tables/m4_validation_comparison.csv).

### Training

Validation loss on one fixed sample of 1,024 examples: **1.2014** for the base model, **0.0430** for the final adapter (best step 1,200 of 1,722, about six hours). Training curves and the calibration diagram: [`docs/figures/m4/`](docs/figures/m4/). Sample outputs for every outcome: [`docs/milestones/M4/sample_outputs.md`](docs/milestones/M4/sample_outputs.md).

**Reports:** Milestone 6 [PDF](docs/milestones/M6/Milestone6_Report.pdf) · [Markdown](docs/milestones/M6/Milestone6_Report.md) · [Slides](docs/milestones/M6/slides/) · [Worklog](docs/milestones/M6/Milestone6_Worklog.md) — Milestone 5 [PDF](docs/milestones/M5/Milestone5_Report.pdf) · [Markdown](docs/milestones/M5/Milestone5_Report.md) · [Slides](docs/milestones/M5/slides/) · [Worklog](docs/milestones/M5/Milestone5_Worklog.md) — Milestone 4 [PDF](docs/milestones/M4/Milestone4_Report.pdf) · [Markdown](docs/milestones/M4/Milestone4_Report.md)

## Web app

Milestone 6 turns the pipeline into an app: upload a CSV, choose how repairs are applied, watch the run, then accept or reject each repair with its evidence and download the cleaned file, the change log and the review list.

| Part | Folder | |
|---|---|---|
| Front end | [`app/web/`](app/web/) | static site (Vite, no framework), deployed on Vercel; with no API address set it replays stored results for the demo tables |
| Job API | [`app/api/`](app/api/) | FastAPI; runs jobs one at a time on the model server; endpoints in [`app/web/API.md`](app/web/API.md) |

<table>
<tr>
<td width="50%"><img src="docs/figures/m6/app/03_upload_mode.jpg" alt="Upload a table and choose how repairs are applied"><br><sub><b>Upload</b> a table (or a demo table) and choose the mode.</sub></td>
<td width="50%"><img src="docs/figures/m6/app/04_run_model_stage.jpg" alt="The run: the model reads each candidate cell"><br><sub><b>Run:</b> six stages with live counts while the model reads each candidate.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/figures/m6/app/06_results_summary.jpg" alt="Results summary with cells checked, flagged, repairs proposed"><br><sub><b>Results:</b> what was checked, flagged and proposed, and the table checks.</sub></td>
<td width="50%"><img src="docs/figures/m6/app/07_flagged_cells.jpg" alt="Flagged cells with the evidence for each repair"><br><sub><b>Review:</b> every flagged cell with its evidence; accept, reject or type your own value.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/figures/m6/app/08_clean_run_game.jpg" alt="Clean Run, the waiting game"><br><sub><b>Clean Run:</b> a small game for long jobs.</sub></td>
<td width="50%"><img src="docs/figures/m6/app/01_home.jpg" alt="Home screen"><br><sub><b>Home</b> screen.</sub></td>
</tr>
</table>

**Try it:** open [contextguard-web.vercel.app](https://contextguard-web.vercel.app). Real runs need an access code, because they use the team's GPU. **Try the demo** on the sign-in screen needs no code: it loads the Beers table, plays about two minutes of the run in your browser (with a small waiting game), then lets you review and edit every flagged cell. The demo replays stored results; nothing is uploaded.

Three repair modes: **safe mode** (default, nothing is applied until the user accepts it), **verified only** (applies repairs a rule file confirms) and **automatic** (applies every repair that passes the gate). How to run both parts: [`app/web/README.md`](app/web/README.md) and [`app/api/README.md`](app/api/README.md).

**Documentation.** [User guide](docs/USER_GUIDE.md) (how to use the app), [overview](docs/overview.md), [technical document](docs/technical_doc.md), [API document](docs/api_doc.md), [model card](docs/model_card.md), [data card](docs/DATA_CARD.md), [licences](docs/licenses.md), [deployment note](docs/DEPLOYMENT_MODEL.md), the [Milestone 6 evaluation update](docs/evaluation_m6.md) and the [reproducibility guide](REPRODUCIBILITY.md), which explains how to rerun every number.

**Demo tables.** Three small tables (about 200 rows each: Beers with its rule file, Soccer, Billionaire) are in [`app/web/public/demo/`](app/web/public/demo/) so the app can be tried without uploading anything. Each has a `.results.json` with what the final pipeline found on it, which the front end replays when no job API is connected (the top bar then shows "Demo data"; `scripts/build_demo_results.py` builds these files from a pipeline run). Where each table comes from and under which licence: [`THIRD_PARTY.md`](THIRD_PARTY.md), [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

## Quick start

Python 3.12. The tests, the data build and the validation layer need no GPU. Training and inference need a CUDA GPU (training peaked at 30.5 GiB of memory, inference needs about 18 GiB).

```bash
git clone https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project.git
cd Group-1-DS-and-AI-Lab-Project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # the data tests skip until the data is built; the LoRA tests need PyTorch
```

The Gemma 4 weights come from the Hugging Face Hub (`google/gemma-4-E4B-it`) after accepting its licence. The trained adapter (about 140 MB) is not stored in git; pass its folder with `--adapter`. The final merged model (the weight average) is published at [Hugging Face](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) and can be downloaded with `hf download Shree-007/contextguard-gemma-4-e4b-blend`.

<details>
<summary><b>1 · Build the data</b> (Milestone 2)</summary>

One command downloads every public source at a pinned version (checked by SHA-256), builds the tables, splits, synthetic data and fine-tuning examples, and runs the leakage checks:

```bash
bash scripts/build_all.sh            # add --skip-download if data/raw/ is already filled
```

The one manual step is TableEG's annotation files, which exist only on [Google Drive](https://drive.google.com/drive/folders/10LdB9LGgymbI6W8D2936uRF6eFRL24xy). Put the two `TableEG-<date>-00N.zip` files, unchanged, into `data/raw/tableeg/`; `scripts/download_data.py` extracts what it needs.

A correct build ends with `Milestone 2 data build finished` and gives:

| Check | Expected |
|---|---|
| Records in `train.jsonl` / `val.jsonl` / `test.jsonl` | 55,091 / 9,341 / 9,547 |
| Core error cells | 18,414 (Hospital 509, Flights 4,920, Beers 4,362, Rayyan 948, Movies 7,675) |
| `python src/data/check_leakage.py` | 29 of 29 checks pass |

Details: [`docs/milestones/M2/Milestone2_Report.md`](docs/milestones/M2/Milestone2_Report.md).

</details>

<details>
<summary><b>2 · Train the adapter</b> (Milestone 4)</summary>

The full run: one epoch on all 55,091 examples, best checkpoint kept, early stopping with patience 3. Settings: [`configs/m4_f1_full.yaml`](configs/m4_f1_full.yaml).

```bash
python src/llm/train_lora.py --model <gemma-4-E4B-it> --out <run dir> \
    --n-train 0 --epochs 1 --patience 3 --eval-steps 200 --save-steps 200

bash scripts/run_m4_screening.sh                  # short hyper-parameter, seed and E5 runs
python scripts/eval_adapters.py --model <gemma-4-E4B-it> \
    --runs <run dirs> --out <csv>                 # every adapter on one fixed validation sample
```

</details>

<details>
<summary><b>3 · Run the pipeline</b> (final configuration, Milestone 5)</summary>

```bash
python scripts/blend_models.py <final> <M4 merged> <retrain A merged> <retrain B merged>   # the weight average
python scripts/run_pipeline.py --model <final> --blocks profile dependencies similar \
    --m5-detectors --blank-context --d2-fire-gate 0.5 --evidence-threshold 0.5 --skip-missing-keys \
    --weighted-majority --repair-conf 0.9 --validate --apply-unverified --contested-threshold 0.7 \
    --source data/unseen --tables soccer --split test --out outputs/runs/<run-id>

bash scripts/run_m5_final.sh <weights dir> <runs dir>   # validation splits, the five unseen tables and Credit
```

The Milestone 4 configuration, for the core test splits:

```bash
python scripts/run_pipeline.py --model <gemma-4-E4B-it> --adapter <run dir>/adapter \
    --d7-format-mix --d5-entity-consensus --evidence-threshold 0.5 --skip-missing-keys \
    --weighted-majority --repair-conf 0.9 --validate \
    --source data/splits/core --split test --out outputs/runs/<run-id>

python scripts/score_like_baselines.py outputs/runs/<run-id> \
    --source data/splits/core --split test --labelled data/labelled
```

The whole final evaluation, and the baselines:

```bash
MODEL=<gemma-4-E4B-it> ADAPTER=<run dir>/adapter bash scripts/run_m4_final_eval.sh
python scripts/run_baselines_full.py             # reads data/processed/baselines
```

</details>

<details>
<summary><b>4 · Re-run the validation layer on a finished run</b> (no GPU)</summary>

```bash
python scripts/validate_repairs.py <run dir> --source data/subsets/m3 --split val
```

Writes `validation_comparison.csv` (existing against enhanced pipeline), `validation_log.jsonl`, `change_log_validated.csv` and `review_list_validated.csv` into the run folder.

</details>

Every number in the Milestone 4 and 5 reports is in [`docs/tables/`](docs/tables/) (`m4_*.csv`, `m5_*.csv`); each report's Appendix B names the script that produced it.

## Repository layout

| Folder | What is in it |
|---|---|
| [`src/`](src/) | The ContextGuard code, one folder per stage (below) |
| [`app/`](app/) | The web app: front end (`web/`) and job API (`api/`) |
| [`scripts/`](scripts/) | Entry points: the pipeline, training and evaluation drivers, data build, audits |
| [`configs/`](configs/) | The frozen pipeline, one training config per run, and the validation rule files |
| [`tests/`](tests/) | pytest suite, 261 tests |
| [`docs/`](docs/) | Milestone reports, worklogs and slides (`milestones/`), every reported number (`tables/`), figures, the evaluation protocol (`protocol/`), qualitative examples (`examples/`) |
| [`data/`](data/) | Sources and licences, a 20-record sample. Raw, processed and split data are not in git |
| [`outputs/`](outputs/) | Model-comparison reports. Run outputs are not committed |
| [`models/`](models/) | Placeholder. Adapters are not stored in git |

**Inside `src/`**

| Folder | Stage | Content |
|---|:--:|---|
| [`detectors/`](src/detectors/) | 1 | D1–D7, the M5 detector set, D2 fire-rate filter, stage 0 rules |
| [`profiling/`](src/profiling/) | 2 | Prompt context, column profiles, dependencies |
| [`llm/`](src/llm/) | 3 | Fine-tuning examples, dataset loader, LoRA training, inference |
| [`validation/`](src/validation/) | 4b | Repair validation layer |
| [`evaluation/`](src/evaluation/) | scoring | Metrics, outcome scoring, calibration |
| [`data/`](src/data/) | data | Loaders, splits, synthetic data, leakage checks |

**Main scripts**

| Script | Use |
|---|---|
| [`run_pipeline.py`](scripts/run_pipeline.py) | The pipeline end to end |
| [`run_m5_final.sh`](scripts/run_m5_final.sh), [`blend_models.py`](scripts/blend_models.py) | The final model (weight average) and the final runs |
| [`run_m4_screening.sh`](scripts/run_m4_screening.sh), [`run_m4_variants.sh`](scripts/run_m4_variants.sh), [`run_m4_pipeline_runs.sh`](scripts/run_m4_pipeline_runs.sh) | Hyper-parameter runs, pipeline variants, experiment runs |
| [`run_m4_final_eval.sh`](scripts/run_m4_final_eval.sh) | Final evaluation on the test and validation splits |
| [`validate_repairs.py`](scripts/validate_repairs.py) | Validation layer on a finished run, with the before/after comparison |
| [`score_like_baselines.py`](scripts/score_like_baselines.py), [`run_baselines_full.py`](scripts/run_baselines_full.py) | Scoring on the baselines' cells, and the baselines |
| [`build_all.sh`](scripts/build_all.sh) | One-command data build |
| [`model_bakeoff/`](scripts/model_bakeoff/) | Milestone 1 model comparison |

Contribution rules and branch conventions: [`CONTRIBUTING.md`](CONTRIBUTING.md) · Changes per milestone: [`CHANGELOG.md`](CHANGELOG.md)

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| **Model** | Gemma 4 E4B-it (Apache-2.0, 7.9 B parameters loaded, 4.5 B effective) | Won the zero-shot comparison below on all three seeds, with the best score and the lowest false-repair rate. Small enough to run locally. In a short fine-tune (M5) Qwen 3 4B scored slightly higher F1 (0.907 against 0.898) but made more than twice as many wrong repairs (28 against 11). |
| **Final weights** | Equal average of the M4 model and two retrains | Best validation F1, precision and calibration of the four, and the fewest false flags; still one model of the same size and speed. |
| **Fine-tuning** | LoRA, rank 16, alpha 32, dropout 0.05, on the attention and MLP projections; 34.9 M trainable parameters (0.44%) | Memory and time. Settings around this one change the validation loss less than the spread between seeds (0.0023). |
| **Loss** | Cross-entropy on the answer tokens only | The prompt carries the data; only the answer is learned. |
| **Confidence** | P(error) from the first answer token, plus a separate confidence for the repair value | P(error) says the old value is wrong. It does not say the new one is right. |
| **Thresholds** | 0.5 / 0.8 on raw P(error), repair confidence 0.9, fixed in advance | Calibration and the EM prior estimate are reported as studies, not used in the gate: the EM prior lowered the unseen mean F1 (0.492 against 0.507). |
| **Candidate stage** | Cheap detectors first, then the model | Sending every cell costs 4.6× the model calls and lowers precision on Flights (0.90 → 0.73). |
| **Validation rules** | Written from domain sources, each naming its source; never learned from the table being cleaned | Rules mined from a dirty table can hold only because of which rows a split contains. Stage 0 (rules proposed by the model) added +0.45 points of candidate recall and was dropped. |

<details>
<summary><b>Zero-shot model comparison</b> (Milestone 1; three seeds, 1,500 cells each)</summary>

Score = 0.4 × detection macro-F1 + 0.3 × repair accuracy + 0.3 × AUROC, mean ± std over three sampling seeds.

| Model | Macro-F1 | AUROC | Repair accuracy | False-repair rate | Score |
|---|:--:|:--:|:--:|:--:|:--:|
| Qwen3-4B-Instruct-2507 | 0.585 ± 0.017 | 0.776 ± 0.013 | 0.271 ± 0.004 | 0.677 ± 0.010 | 0.548 ± 0.009 |
| Qwen3.5-9B | 0.642 ± 0.008 | 0.838 ± 0.001 | 0.317 ± 0.008 | 0.701 ± 0.003 | 0.603 ± 0.005 |
| **Gemma 4 E4B-it** | **0.698 ± 0.011** | **0.864 ± 0.004** | **0.357 ± 0.014** | **0.393 ± 0.022** | **0.645 ± 0.007** |

These are zero-shot numbers on a sample with one error cell in three. They are not comparable with the pipeline results above, which are scored at each table's natural error rate. Method and caveats: [`outputs/reports/model_bakeoff/README.md`](outputs/reports/model_bakeoff/README.md).

</details>

## Data

Ground truth follows Raha: a cell is an error when its dirty value differs from its clean value after unescaping HTML, collapsing whitespace and stripping.

| Role | Tables |
|---|---|
| Training | Hospital, Flights, Beers, Rayyan, Movies (Raha copies), plus Tax, Inpatient and Facilities |
| Unseen-table test | Restaurant, Marketing, Soccer, Billionaire, and an address slice of Clean Me If You Can |
| Downstream test | Credit (Kaggle "Give Me Some Credit"); Beers ABV as a second check |
| Augmentation | Synthetic errors on UCI Adult, Bike Sharing and Wine Quality |

The five core tables hold 18,414 verified error cells. The public TableEG copies of Beers and Movies had lost errors, so the Raha originals are used. 73,979 instruction–response examples are built from them, with entity-aware splits and 29 leakage checks. Sources, licences and audit details: [`data/README.md`](data/README.md). Raw data is never committed.

## Limitations

- **Very low error rates.** On Restaurant (0.5% of cells wrong) false flags outnumber the errors and 98.3% of applied repairs are wrong. On such a table use safe mode, or do not use ContextGuard.
- **Errors that look valid.** A real category value in the wrong row (most of Marketing's errors) is not sent to the model by any detector, so recall stays near the detectors' candidate recall (about 13% there).
- **Empty cells are a labelling policy.** Whether an empty cell is an error depends on how a table was labelled; the model leaves 941 of 966 legitimately empty cells alone in validation but will flag some on tables that treat blanks as normal.
- **Repairs need a reference.** Rule files exist for three core tables (Hospital, Flights, Beers). Without one, repairs are *not verified*; passing the rules means consistent, not correct.
- **Flights.** Raha with 20 labelled rows beats ContextGuard on the core test split (0.898 against 0.852).
- **The Credit gain depends on the error rate.** At the natural 2.6% rate it is small and does not repeat across subsets; it becomes clear at about 10% (see Results).
- **Single seeds and fixed thresholds.** Differences of about 0.01 F1 between models are within retraining variation; the gate is not tuned per table.

## Project progress

| | Milestone | Delivered | Status |
|:--:|---|---|:--:|
| 1 | Problem, data audit, model comparison | Audit of the benchmark tables, zero-shot comparison of three open models | ✅ |
| 2 | Training-ready data | 73,979 examples, entity-aware splits, 29 leakage checks, one-command rebuild | ✅ |
| 3 | Architecture and pipeline | Detectors, context builder, inference, gate, end-to-end run on a subset, LoRA smoke run | ✅ |
| 4 | **Training and evaluation** | Full LoRA training and hyper-parameter study, two new detectors, entity evidence, repair-confidence gate, repair validation layer, calibration study, baselines on the test splits | ✅ |
| 5 | **Unseen tables and downstream test** | Final model (weight average), M5 detectors and D2 filter, five unseen tables against three baselines, Credit downstream test, EM prior and calibration studies, Qwen pilot | ✅ |
| 6 | **Deployment and documentation** | Web app (front end and job API) with a no-code demo, model endpoint, model published on Hugging Face, significance of the Credit gain at three error rates, table checks before automatic repair, user, technical and model documents, reproducibility guide, final report | ✅ |

## Team

| Member | Area |
|---|---|
| **Sidhaarth Shree** ([@SidhaarthShree07](https://github.com/SidhaarthShree07)) | LLM, training, pipeline, validation layer, evaluation, integration, web app and job API, deployment, model release, repository owner |
| **Jashan** ([@jashantiwari044](https://github.com/jashantiwari044)) | Benchmark tables and splits; training records, hyper-parameter analysis, sample outputs; Credit significance and stress tests, upload checks, demo tables, user guide |
| **Sahilpreet** ([@23f3000115](https://github.com/23f3000115)) | External datasets; decision scoring, prior estimation, calibration study; detector stage service and table checks |
| **Aaradhya** ([@adhi1911](https://github.com/adhi1911)) | Detectors and baselines, candidate recall, missed-error analysis; model endpoint, deployment note, recall by error type |

Worklogs: [M1](docs/milestones/M1/Milestone1_Worklog.md) · [M2](docs/milestones/M2/Milestone2_Worklog.md) · [M3](docs/milestones/M3/Milestone3_Worklog.md) · [M4](docs/milestones/M4/Milestone4_Worklog.md) · [M5](docs/milestones/M5/Milestone5_Worklog.md) · [M6](docs/milestones/M6/Milestone6_Worklog.md)

## References

Full lists are in the milestone reports.

- Mahdavi et al. *Raha: A Configuration-Free Error Detection System.* SIGMOD 2019.
- Mahdavi and Abedjan. *Baran: Effective Error Correction via a Unified Context Representation and Transfer Learning.* PVLDB 13(11), 2020.
- Ni et al. *ZeroED: Hybrid Zero-shot Error Detection through Large Language Model Reasoning.* arXiv:2504.05345, 2025.
- Liu et al. *Towards Practical Benchmarking of Data Cleaning Techniques: On Generating Authentic Errors via Large Language Models (TableEG).* arXiv:2507.10934.
- Li et al. *CleanML: A Study for Evaluating the Impact of Data Cleaning on ML Classification Tasks.* ICDE 2021.
- Saerens et al. *Adjusting the Outputs of a Classifier to New a Priori Probabilities.* Neural Computation, 2002.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.

## License

Code is released under Apache-2.0 ([`LICENSE`](LICENSE)). The fine-tuned model weights are published separately on [Hugging Face](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) under CC BY-NC 4.0 (not for commercial use); Google's Gemma 4 E4B-it, which they are built on, stays under Apache-2.0. Third-party data, models and tools and their licences are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md). The Clean Me If You Can data is ODbL share-alike and TableEG states no licence. None of these raw files are redistributed here; the only exception is the three demo slices of about 200 rows each in `app/web/public/demo/`, which are shared with attribution as listed in `THIRD_PARTY.md`.
