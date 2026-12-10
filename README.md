<div align="center">

# ContextGuard

### Find the wrong cells in a table, say what is wrong, and repair only what can be checked.

A small language model that runs locally, fine-tuned for cell-level data cleaning, with an independent validation layer in front of every automatic repair.

[![Live app](https://img.shields.io/badge/live%20app-try%20the%20demo-2ea44f.svg)](https://contextguard-web.vercel.app)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-Hugging%20Face-FFD21E.svg)](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend)
[![License](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12-3776AB.svg)
![Tests](https://img.shields.io/badge/tests-261-brightgreen.svg)

[Overview](#overview) · [Demo](#demo) · [Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start) · [Documentation](#documentation) · [Team](#team)

*DSAI Lab course project · IIT Madras BS in Data Science and Applications · Group 1*

</div>

---

## Overview

A well-formed value can still be wrong given the rest of its row. ContextGuard takes a CSV, flags suspicious cells, names the error type (missing value, pattern, rule violation, outlier), proposes a repair and attaches a confidence.

Every repair is labelled by how it was checked, and every applied repair keeps its old value in a change log, so it can be reverted:

| State | Meaning |
|---|---|
| ✅ **Verified** | An independent rule confirms the repair |
| ⚠️ **Not verified** | The model repaired it and no rule covers the column |
| 🔎 **Needs review** | Withheld for a person to decide |

**Problem.** Rule systems (NADEEF, HoloClean) need constraints written for every dataset. Statistical detectors flag rare values, but a rare value is often correct. Learning-based cleaners (Raha, Baran) need labelled rows for every new table. LLM-based cleaners mostly rely on large hosted models. ContextGuard needs **no labels** from the table being cleaned and runs on one GPU.

### At a glance

| | |
|---|---|
| **Model** | Gemma 4 E4B-it, fine-tuned with LoRA and merged; the final model averages the weights of three fine-tuned versions |
| **Unseen tables** | mean F1 **0.507** on five tables it never saw (Raha + Baran with 20 labelled rows: 0.454, dBoost 0.262, HoloClean 0.229) |
| **Automatic repairs** | wrong 1.5% to 13.4% of the time on four unseen tables (Raha + Baran: 21% to 77%) |
| **Core test tables** | mean F1 **0.741**; applied repairs 975 right, 13 wrong |
| **Labels needed** | none |

## Demo

**Try it:** open **[contextguard-web.vercel.app](https://contextguard-web.vercel.app)** and press **Try the demo**. It needs no access code: it loads the Beers table, plays about two minutes of the run in your browser (with a small waiting game), then lets you review and edit every flagged cell. The demo replays stored results; nothing is uploaded. Real runs need an access code, because they use the team's GPU.

<table>
<tr>
<td width="50%"><img src="docs/figures/m6/app/03_upload_mode.jpg" alt="Upload a table and choose how repairs are applied"><br><sub><b>1 · Upload</b> a table (or a demo table) and choose the mode.</sub></td>
<td width="50%"><img src="docs/figures/m6/app/04_run_model_stage.jpg" alt="The run: the model reads each candidate cell"><br><sub><b>2 · Run:</b> six stages with live counts while the model reads each candidate.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/figures/m6/app/06_results_summary.jpg" alt="Results summary with cells checked, flagged and repairs proposed"><br><sub><b>3 · Results:</b> what was checked, flagged and proposed, and the table checks.</sub></td>
<td width="50%"><img src="docs/figures/m6/app/07_flagged_cells.jpg" alt="Flagged cells with the evidence for each repair"><br><sub><b>4 · Review:</b> every flagged cell with its evidence; accept, reject or type your own value.</sub></td>
</tr>
</table>

**Three repair modes:** **safe** (default, nothing is applied until you accept it), **verified only** (applies repairs a rule file confirms) and **automatic** (applies every repair that passes the gate). You download the cleaned table, the change log and the review list. See the [user guide](docs/USER_GUIDE.md).

## Architecture

![ContextGuard pipeline: detectors, context, model, gate, validation, and the three states of a repair](docs/figures/m6/pipeline.svg)

| Stage | What it does | Code |
|:--:|---|---|
| **1** | Cheap detectors choose the candidate cells, so cost grows with the number of candidates, not with the table size | [`src/detectors/`](src/detectors/) |
| **2** | One prompt per candidate, built from the dirty table only: the row with the suspect cell marked, a column profile, dependency evidence and similar rows | [`src/profiling/`](src/profiling/) |
| **3** | The model answers in JSON (`is_error`, `error_type`, `evidence`, `repair`); P(error) is read from the first generated token | [`src/llm/`](src/llm/) |
| **4** | Gate: flag at P ≥ 0.5, repair at P ≥ 0.8 and only if the repair value is also confident (≥ 0.9). Thresholds were fixed before the runs | [`scripts/run_pipeline.py`](scripts/run_pipeline.py) |
| **4b** | Independent rules (format, range, permitted values, relations between columns and rows) confirm, or reject, each accepted repair | [`src/validation/`](src/validation/) |

The web app wraps the pipeline: a static front end ([`app/web/`](app/web/), Vite, deployed on Vercel) calls a job API ([`app/api/`](app/api/), FastAPI) that runs jobs one at a time on the model server. Deployment diagram: [`docs/figures/m6/architecture_app.svg`](docs/figures/m6/architecture_app.svg).

**Model choice.** Gemma 4 E4B-it won the zero-shot comparison of three open models on all three seeds, with the best score and the lowest false-repair rate, and is small enough to run locally. Fine-tuning uses LoRA (rank 16, 34.9 M trainable parameters, 0.44%). The model card is [`docs/model_card.md`](docs/model_card.md); the weights are on [Hugging Face](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend).

## Results

### Unseen tables (final pipeline, scored on the same cells for every method)

| Table | Error rate | **ContextGuard** | Raha + Baran (20 labels) | dBoost | HoloClean | Applied repairs wrong |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| Soccer | 4.0% | **0.807** | 0.458 | 0.108 | 0.023 | 6.0% |
| Billionaire | 9.0% | **0.766** | 0.572 | 0.353 | 0.423 | 4.0% |
| German | 41.5% | 0.780 | **0.873** | 0.433 | 0.675 | 1.5% |
| Marketing | 21.3% | 0.177 | 0.366 | **0.413** | 0.027 | 13.4% |
| Restaurant | 0.5% | 0.006 | 0.000 | 0.002 | 0.000 | 98.3% |
| **Mean F1** | | **0.507** | 0.454 | 0.262 | 0.229 | |

Precision is above 0.93 on Soccer, Billionaire and German. Two tables show where the pipeline stops: on **Marketing** 90% of the errors are valid category values in the wrong row, which no detector sends to the model; on **Restaurant** only 0.5% of cells are wrong, so a few false flags outweigh the errors.

**Table checks before automatic repair.** Four label-free checks look at the table first. Marketing and Restaurant fail them, which takes their wrong applied repairs from 101 to 0; Soccer, German and Billionaire pass ([`docs/tables/m6_conservative_mode.csv`](docs/tables/m6_conservative_mode.csv)).

### Core test tables (Milestone 4 model)

| Table | **ContextGuard** | HoloClean | dBoost | Raha (20 labels) |
|---|:--:|:--:|:--:|:--:|
| Hospital | **0.886** | 0.842 | 0.350 | 0.350 |
| Flights | 0.852 | 0.087 | 0.566 | **0.898** |
| Beers | **0.972** | 0.106 | 0.537 | 0.903 |
| Rayyan | **0.493** | 0.000 | 0.299 | 0.014 |
| Movies | **0.503** | 0.000 | 0.422 | 0.000 |
| **Mean F1** | **0.741** | 0.207 | 0.435 | 0.433 |

### Does cleaning help a downstream model? (Credit, 30,000 rows)

Gain in ROC-AUC from training on the cleaned file instead of the dirty one (10 seeds, 1,000 paired bootstrap resamples):

| Share of feature cells wrong | Gradient boosting | Random forest |
|:--:|:--:|:--:|
| 2.6% (natural, two disjoint subsets) | +0.0020 and +0.0006 | no gain |
| 5.5% | +0.0010 | no gain |
| 10.35% | +0.0022 | **+0.0019** (95% interval +0.0003 to +0.0039) |

At the natural rate the gain is small and does not repeat; at about 10% both tree models beat the dirty table. A simple column-median fill matches gradient boosting at 5.5%.

Every number is in [`docs/tables/`](docs/tables/), and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) gives the command for each.

## Quick start

Python 3.12. The tests, the data build and the validation layer need no GPU; inference needs a CUDA GPU with about 18 GiB of memory.

```bash
git clone https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project.git
cd Group-1-DS-and-AI-Lab-Project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

**Run the web app locally** (replays stored results, no GPU or API needed):

```bash
cd app/web && npm install && npm run dev
```

**Run the pipeline on a table** (final configuration, `<final>` is the [published model](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend)):

```bash
python scripts/run_pipeline.py --model <final> --blocks profile dependencies similar \
    --m5-detectors --blank-context --d2-fire-gate 0.5 --evidence-threshold 0.5 --skip-missing-keys \
    --weighted-majority --repair-conf 0.9 --validate --apply-unverified --contested-threshold 0.7 \
    --source data/unseen --tables soccer --split test --out outputs/runs/<run-id>
```

Building the data, training the adapter and rerunning every reported number are covered step by step in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md); the job API and the front end have their own READMEs in [`app/api/`](app/api/README.md) and [`app/web/`](app/web/README.md).

## Data

Training uses Hospital, Flights, Beers, Rayyan and Movies (18,414 verified error cells, 73,979 instruction–response examples with entity-aware splits and 29 leakage checks). The final test uses five tables the model never saw: Restaurant, Marketing, Soccer, Billionaire and an address slice of Clean Me If You Can. Credit ("Give Me Some Credit") is the downstream test. Raw data is not in git; sources, licences and the error definition are in [`data/README.md`](data/README.md) and the [data card](docs/DATA_CARD.md).

## Limitations

- **Very low error rates.** On Restaurant (0.5% of cells wrong) 98.3% of applied repairs are wrong. On such a table use safe mode, or do not use ContextGuard.
- **Errors that look valid.** A real category value in the wrong row (most of Marketing's errors) is not sent to the model by any detector.
- **Repairs need a reference.** Rule files exist for three core tables. Without one, repairs are *not verified*; passing the rules means consistent, not correct.
- **Flights.** Raha with 20 labelled rows beats ContextGuard there (0.898 against 0.852).
- **The Credit gain depends on the error rate.** It is small at the natural 2.6% rate and clear at about 10%.
- **Fixed thresholds.** The gate is not tuned per table, and differences of about 0.01 F1 between models are within retraining variation.

## Documentation

| | |
|---|---|
| **Use** | [User guide](docs/USER_GUIDE.md) · [Overview](docs/overview.md) · [Model card](docs/model_card.md) · [Data card](docs/DATA_CARD.md) |
| **Build on it** | [Technical document](docs/technical_doc.md) · [API document](docs/api_doc.md) · [Deployment note](docs/DEPLOYMENT_MODEL.md) · [Reproducibility guide](REPRODUCIBILITY.md) |
| **Evaluation** | [Milestone 6 evaluation update](docs/evaluation_m6.md) · [`docs/tables/`](docs/tables/) |
| **Reports** | Milestone 6 [PDF](docs/milestones/M6/Milestone6_Report.pdf) · [Markdown](docs/milestones/M6/Milestone6_Report.md) · [Slides](docs/milestones/M6/slides/) — [M5](docs/milestones/M5/Milestone5_Report.md) · [M4](docs/milestones/M4/Milestone4_Report.md) · [M3](docs/milestones/M3/Milestone3_Report.md) · [M2](docs/milestones/M2/Milestone2_Report.md) · [M1](docs/milestones/M1/Milestone1_Report.md) |
| **Project** | [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Third-party licences](THIRD_PARTY.md) |

<details>
<summary><b>Repository layout</b></summary>

| Folder | What is in it |
|---|---|
| [`src/`](src/) | The ContextGuard code, one folder per stage: `detectors`, `profiling`, `llm`, `validation`, `evaluation`, `data` |
| [`app/`](app/) | The web app: front end (`web/`) and job API (`api/`) |
| [`scripts/`](scripts/) | Entry points: the pipeline, training and evaluation drivers, data build, analyses |
| [`configs/`](configs/) | The frozen pipeline, training configs and the validation rule files |
| [`tests/`](tests/) | pytest suite, 261 tests |
| [`docs/`](docs/) | Reports, worklogs and slides (`milestones/`), every reported number (`tables/`), figures |
| [`data/`](data/) | Sources, licences and a 20-record sample. Raw and processed data are not in git |

</details>

## Team

| Member | Area |
|---|---|
| **Sidhaarth Shree** ([@SidhaarthShree07](https://github.com/SidhaarthShree07)) | LLM, training, pipeline, validation layer, evaluation, web app and job API, deployment, model release |
| **Jashan** ([@jashantiwari044](https://github.com/jashantiwari044)) | Benchmark tables and splits, training records, Credit significance and stress tests, upload checks, demo tables, user guide |
| **Sahilpreet** ([@23f3000115](https://github.com/23f3000115)) | External datasets, scoring and calibration studies, detector stage service and table checks |
| **Aaradhya** ([@adhi1911](https://github.com/adhi1911)) | Detectors and baselines, candidate recall, model endpoint, deployment note, recall by error type, independent reproducibility check |

Worklogs: [M1](docs/milestones/M1/Milestone1_Worklog.md) · [M2](docs/milestones/M2/Milestone2_Worklog.md) · [M3](docs/milestones/M3/Milestone3_Worklog.md) · [M4](docs/milestones/M4/Milestone4_Worklog.md) · [M5](docs/milestones/M5/Milestone5_Worklog.md) · [M6](docs/milestones/M6/Milestone6_Worklog.md)

## References

- Mahdavi et al. *Raha: A Configuration-Free Error Detection System.* SIGMOD 2019.
- Mahdavi and Abedjan. *Baran: Effective Error Correction via a Unified Context Representation and Transfer Learning.* PVLDB 13(11), 2020.
- Ni et al. *ZeroED: Hybrid Zero-shot Error Detection through Large Language Model Reasoning.* arXiv:2504.05345, 2025.
- Liu et al. *Towards Practical Benchmarking of Data Cleaning Techniques: On Generating Authentic Errors via Large Language Models (TableEG).* arXiv:2507.10934.
- Li et al. *CleanML: A Study for Evaluating the Impact of Data Cleaning on ML Classification Tasks.* ICDE 2021.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.

Full lists are in the milestone reports.

## License

Code is released under **Apache-2.0** ([`LICENSE`](LICENSE)). The fine-tuned model weights are on [Hugging Face](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) under **CC BY-NC 4.0** (not for commercial use); Google's Gemma 4 E4B-it, which they are built on, stays under Apache-2.0. Third-party data, models and tools and their licences are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md). Raw benchmark data is not redistributed here; the only exception is the three demo slices of about 200 rows each in `app/web/public/demo/`, shared with attribution as listed there.
