# Technical documentation

Milestone 6 documentation, part B. Author: Sidhaarth Shree. Numbers are taken from the milestone reports and `docs/tables/`; this file does not introduce new ones.

Contents: [1 Environment](#1-environment-setup) · [2 Data](#2-data-pipeline) · [3 Model](#3-model-architecture) · [4 Training](#4-training-summary) · [5 Evaluation](#5-evaluation-summary) · [6 Inference](#6-inference-pipeline) · [7 Deployment](#7-deployment-details) · [8 Design](#8-system-design) · [9 Errors](#9-error-handling-and-monitoring) · [10 Reproducibility](#10-reproducibility-checklist) · [11 Limits](#11-known-limitations-and-maintenance)

## 1. Environment setup

| | |
|---|---|
| Python | 3.12 (reported results: 3.12.3) |
| Libraries | `requirements.txt` (torch 2.14.1, transformers 5.20.1, accelerate 1.15.0, pandas 3.0.6, scikit-learn 1.9.1, PyYAML 6.0.3, peft). `app/api/requirements.txt` adds FastAPI, uvicorn and python-multipart. |
| Front end | Node.js and npm; Vite (`app/web/package.json`) |
| Without a GPU | The tests, the data build, the detectors, the validation layer, the job API with its stand-in stages, and the web app. |
| With a CUDA GPU | Inference needs about 18 GiB of GPU memory (peak 16.8 GiB measured). Training peaked at 30.5 GiB. |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r app/api/requirements.txt
python -m pytest -q
```

The `peft` version used on the GPU machine was not recorded; use a release that supports Gemma 4. The base model `google/gemma-4-E4B-it` is downloaded from the Hugging Face Hub after accepting its licence; the fine-tuned merged weights are at `Shree-007/contextguard-gemma-4-e4b-blend`.

## 2. Data pipeline

Built in Milestone 2 with one command, `bash scripts/build_all.sh`. Every public source is downloaded at a pinned version and checked by SHA-256.

| Step | What happens | Code |
|---|---|---|
| Sources | Five benchmark tables (Hospital, Flights, Beers, Rayyan, Movies) from the Raha repository; Tax, Inpatient and Facilities for training; Restaurant, Marketing, Soccer, Billionaire and an address slice of Clean Me If You Can as unseen test tables; Credit as the downstream test; Adult, Bike Sharing and Wine Quality as clean tables for synthetic errors. | `scripts/download_data.py` |
| Ground truth | A cell is an error when its dirty value differs from its clean value after unescaping HTML, collapsing whitespace and stripping (the Raha rule). | `src/data/` |
| Splits | Entity-aware 70 / 15 / 15 splits, so no entity appears in two splits. | `src/data/` |
| Synthetic errors | Added only to clean training splits, 20% of the training set. | `src/data/` |
| Examples | 73,979 instruction-response examples (55,091 / 9,341 / 9,547 in train / val / test). | `src/llm/` |
| Checks | 29 leakage checks must pass. | `src/data/check_leakage.py` |

Raw, processed and split data are never committed. Sources, licences and audit details: [`data/README.md`](../data/README.md), [data card](DATA_CARD.md), [licences](licenses.md). The three demo tables of about 200 rows in `app/web/public/demo/` are the only data files in the repository.

## 3. Model architecture

| | |
|---|---|
| Base | Gemma 4 E4B-it (7.9 B parameters loaded, 4.5 B effective) |
| Adaptation | LoRA, rank 16, alpha 32, dropout 0.05, on the attention and MLP projections; 34.9 M trainable parameters (0.44%) |
| Final weights | Equal average of three fine-tuned versions (M4 model, retrain A, retrain B), merged, bfloat16 (`scripts/blend_models.py`) |
| Input | One prompt per candidate cell: the row with the suspect cell marked, a column profile, dependency evidence and similar rows. Built from the dirty table only (`src/profiling/context.py`). |
| Output | JSON `{"is_error", "error_type", "evidence", "repair"}`. The answer starts with a fixed prefix, so the first generated token is the decision and P(error) is read from it. |
| Decoding | Greedy |

The model sits inside a four-stage pipeline (cheap detectors, context builder, model, gate) followed by a rule-based validation layer. The architecture diagram, the stage table and the design decisions are in the [README](../README.md#architecture). Gate thresholds were fixed before the runs: flag at P(error) ≥ 0.5, repair at ≥ 0.8 and repair confidence ≥ 0.9, contested-vote threshold 0.7.

## 4. Training summary

Details in the [Milestone 4 report](milestones/M4/Milestone4_Report.md).

| | |
|---|---|
| Data | 55,091 training examples, one epoch |
| Optimiser and loss | AdamW, learning rate 2e-4, cosine schedule with 3% warm-up, 32 examples per optimiser step (4 × 8 accumulation), bf16, seed 42; cross-entropy on the answer tokens only (`configs/m4_f1_full.yaml`) |
| Run | Best checkpoint at step 1,200 of 1,722, about six hours; early stopping with patience 3 |
| Result | Validation loss on a fixed 1,024-example sample: 1.2014 (base model), 0.0430 (final adapter) |
| Hyper-parameter study | Learning rate, rank, batch size, schedule, weight decay, dropout, two further seeds (`configs/m4_h*.yaml`, `m4_s*.yaml`); settings around the chosen one change validation loss less than the spread between seeds (0.0023) |
| Retrains for the final weights | Retrain A (two epochs, four added error families) and B (as A, plus blank-context lines); see the [model card](model_card.md) |

## 5. Evaluation summary

Details in the [Milestone 5 report](milestones/M5/Milestone5_Report.md) and the M6 tables in `docs/tables/`.

| Setting | Result |
|---|---|
| Validation, five core tables (29,200 cells) | F1 0.932, precision 0.950, ECE 0.014 |
| Unseen tables, mean F1 over five tables | **0.507** (Raha and Baran with 20 labels 0.454, dBoost 0.262, HoloClean 0.229) |
| Unseen tables, per table | Soccer 0.807, Billionaire 0.766, German 0.780, Marketing 0.177, Restaurant 0.006 |
| Applied repairs wrong, unseen tables | 1.5% (German) to 13.4% (Marketing); 98.3% on Restaurant |
| Core test splits (M4 model) | mean F1 0.741; applied repairs 975 right, 13 wrong |

Two tables show where it stops. On Marketing most errors are valid category values in the wrong row, which no detector sends to the model. On Restaurant only 0.5% of cells are wrong, so a few false flags outweigh the errors. The table checks of conservative mode (section 8) are built to warn about exactly these cases.

## 6. Inference pipeline

![Data flow of one cleaning job](figures/m6/inference_flow.svg)

The service functions the job API calls (`src/service/detector_stage.py`):

```python
from src.service.detector_stage import prepare, finish

candidates = prepare(df, "soccer", rules_path=None)   # [{"id", "row", "column", "prompt"}, ...]
answers = {c["id"]: model_answer(c["prompt"]) for c in candidates}   # from POST /predict
result = finish(df, candidates, answers, mode="review", rules_path=None)
# result["cells"]  : row, column, new_value, state, p_error, p_repair_min, evidence
# result["checks"] : passed, error_rate, d2_fire_rate, d2_column, repairs_in_column
```

`state` depends only on what the gate and the rules say about a repair, never on the mode. The mode decides what is applied: `review` applies nothing, `verified` applies the repairs a rule confirms, `automatic` applies every repair that passed the gate.

Model endpoint request, as the job API sends it:

```bash
curl -X POST "$CG_MODEL_URL/predict" \
     -H "Authorization: Bearer $CG_MODEL_TOKEN" -H "Content-Type: application/json" \
     -d '{"prompts": [{"id": "r215:stadium", "prompt": "<prompt built by prepare>"}]}'
```

Each answer has `id, raw_text, is_error, error_type, evidence, repair, p_error, p_repair_min`. The whole pipeline can also be run from the command line with `scripts/run_pipeline.py` (README, Quick start, step 3).

## 7. Deployment details

| | |
|---|---|
| Front end | Vercel, root directory `app/web`, preset Vite, environment variable `VITE_API_URL`. It is a static site that calls the job API from the browser. |
| Job API | `uvicorn app.api.main:app` on the machine that holds the model endpoint, behind HTTPS, `CG_STAGES=real`, `CG_ALLOWED_ORIGINS` set to the Vercel address, access codes in `CG_ACCESS_FILE`. Kept alive by that machine's process manager. |
| Model | Merged weights served behind `POST /predict` and `GET /health` with a bearer token. One job runs at a time because the jobs share one GPU model. |
| Fallback | With `VITE_API_URL` empty the front end replays stored results of the demo tables (Beers with its rule file, Soccer, Billionaire). The top bar says "Demo data". |

Run it locally: [`app/api/README.md`](../app/api/README.md) and [`app/web/README.md`](../app/web/README.md). Endpoints and examples: [api_doc.md](api_doc.md). Step-by-step use: [user guide](USER_GUIDE.md).

## 8. System design

- **Modularity.** Detectors, context builder, model, gate and validator are separate modules with the same interfaces for the command-line pipeline and the service. The web front end only knows the job API contract; the job API only knows `prepare`, `finish` and the model endpoint, so each can be replaced or tested alone. The test suite plugs a fake detector module and a fake model endpoint into the real path (`tests/test_job_api.py`).
- **Cost.** Only candidate cells reach the model, so cost grows with the number of candidates, not with the table size. Sending every cell would cost 4.6 times as many model calls and lower precision.
- **Scalability.** One worker, one GPU model, a queue with a time estimate (`queue_position`, `eta_seconds`) and a limit on jobs per person. This fits a course demo and a few users. More throughput means more model endpoints behind the same job API; nothing in the contract prevents it.
- **Confidence and verification.** P(error) says the old value is wrong, a separate repair confidence says the new value is right, and the validator labels the result. Passing the validator means consistent with the rules, not proven correct.
- **The user decides.** The default mode applies nothing. Label-free table checks (estimated error rate, share of cells flagged, concentration of flags in one column, repairs in one column) are shown as a warning when a table looks unsuitable for automatic repair. They never refuse a table. If they fail in automatic mode, only repairs a rule confirms are applied and the results page offers "Apply the repairs that passed the gate". The thresholds were chosen on the validation tables only.
- **Safety of rules.** Validation rules are written from domain sources and never learned from the table being cleaned; uploaded tables do not pick up shipped rule files by name, only a rule file the user supplies.
- **Access.** Optional access codes; only SHA-256 hashes are stored; each person sees only their own jobs; uploads and results are deleted after `CG_JOB_TTL_HOURS` (24 by default).

## 9. Error handling and monitoring

| Situation | What happens |
|---|---|
| Bad file (unsupported type, empty, too large, bad encoding, duplicate headers, unreadable or password-protected Excel) | HTTP 400 with a plain message shown on the upload screen |
| Unknown or expired job, or another person's job | 404; the front end asks for a new upload |
| Decisions sent before a job finishes | 409; the decision is undone with the message |
| Model endpoint down or timing out | The job fails with a plain message; the front end shows it (503 on health) |
| Too many active jobs for one person | 429 |
| Server stops during a job | On restart the job is marked failed |
| Wrong or missing access code | 401 |
| Detector stage or model not connected | With `CG_STAGES=auto` the stand-in runs and every response is flagged `standin`, shown as "Stand-in stages"; with `CG_STAGES=real` the job fails instead |

Monitoring: `GET /health` reports the job API and the model endpoint's own health; `stage_seconds` per job and the model's measured speed feed the time estimate; every pipeline run writes `stage_times.csv`, `run.json` and a change log.

## 10. Reproducibility checklist

- [ ] Python 3.12 and the pinned versions in `requirements.txt`.
- [ ] `bash scripts/build_all.sh` ends with `Milestone 2 data build finished`; `python src/data/check_leakage.py` passes 29 of 29 checks.
- [ ] Record counts 55,091 / 9,341 / 9,547 and 18,414 core error cells.
- [ ] Base model `google/gemma-4-E4B-it`; training config `configs/m4_f1_full.yaml`; seeds in `configs/m4_s1_seed7.yaml` and `m4_s2_seed123.yaml` (main run: the seed in `m4_f1_full.yaml`).
- [ ] Final weights: `python scripts/blend_models.py <final> <M4 merged> <retrain A merged> <retrain B merged>`, or download `Shree-007/contextguard-gemma-4-e4b-blend`.
- [ ] Final run: `bash scripts/run_m5_final.sh <weights dir> <runs dir>`; greedy decoding, so a run repeats exactly.
- [ ] Every number in the reports is in `docs/tables/` (`m4_*.csv`, `m5_*.csv`, `m6_*.csv`); each report's appendix names the script that produced it.
- [ ] Validation rule files: `configs/validation/`. Frozen M4 settings: `configs/m4_final_pipeline.yaml`.
- [ ] Demo results: `python scripts/build_demo_results.py <runs dir>` rebuilds the `.results.json` files from pipeline runs.
- [ ] Tests: `python -m pytest -q` (the data tests skip until the data is built; the LoRA tests need PyTorch).

## 11. Known limitations and maintenance

Limitations (full list in the [README](../README.md#limitations)):

- Very low error rates: on Restaurant most applied repairs are wrong. Use safe mode there.
- Errors that look valid are not sent to the model by any detector (Marketing recall 0.097).
- Whether an empty cell is an error depends on how a table was labelled.
- Without a rule file, repairs are *not verified*.
- One job at a time, and the model needs about 18 GiB of GPU memory; the model endpoint must be online for real jobs.
- Single seeds and fixed thresholds; differences of about 0.01 F1 are within retraining variation.

Possible extensions: rule files for more tables, a second model endpoint for throughput, per-table thresholds, and more error families in training.

Retraining or updating the model: build the data (section 2), train with `src/llm/train_lora.py` and a config from `configs/`, merge, average with `scripts/blend_models.py`, re-run `scripts/run_m5_final.sh`, then publish the weights and point `CG_MODEL_URL` at the new endpoint. Any change of the model means re-checking the gate thresholds on the validation tables.

Maintainer: Sidhaarth Shree ([@SidhaarthShree07](https://github.com/SidhaarthShree07)). Team and worklogs: [README](../README.md#team).
