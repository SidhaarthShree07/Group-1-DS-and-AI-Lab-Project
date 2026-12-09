# Reproducibility

How to rebuild every result in the ContextGuard reports, from an empty folder to the final tables, and a record of the independent check of these steps.

Every number in the reports is stored in [`docs/tables/`](docs/tables/), and each report's appendix names the script that wrote it. A result counts as reproduced when the script writes the same table again.

---

## 1. What you need

| Item | Needed for | Notes |
|---|---|---|
| Python 3.12, `pip install -r requirements.txt` | everything | versions are pinned in `requirements.txt` |
| No GPU | tests, data build, baselines, scoring, replays, Credit significance, the web app in demo mode | a laptop is enough |
| One CUDA GPU with about 18 GiB free | inference (pipeline runs, the job API's model) | peak 16.8 GiB measured for the final model |
| One CUDA GPU with about 31 GiB free | training the adapters | peak 30.5 GiB measured |
| Hugging Face account that has accepted the Gemma licence | base model `google/gemma-4-E4B-it` | the final model is published as [`Shree-007/contextguard-gemma-4-e4b-blend`](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) |
| Node.js 20+ | the web app only | `app/web` |

Operating system: tested on Linux (GPU runs) and macOS (CPU steps and the app). Docker is not used.

```bash
git clone https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project.git
cd Group-1-DS-and-AI-Lab-Project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The data tests skip until the data is built, and the LoRA tests skip without PyTorch. Every other test must pass.

---

## 2. Data (Milestone 2), CPU

```bash
bash scripts/build_all.sh
```

This one command downloads every public source at a pinned version, with each file checked against its SHA-256. It then builds the tables, splits, synthetic errors and fine-tuning examples, and runs the leakage checks. There is one manual step. TableEG's annotation files exist only on Google Drive (link in the README): put the two `TableEG-<date>-00N.zip` files, unchanged, into `data/raw/tableeg/` before running the build.

| Check | Expected |
|---|---|
| Last line of the build | `Milestone 2 data build finished` |
| `train.jsonl` / `val.jsonl` / `test.jsonl` | 55,091 / 9,341 / 9,547 records |
| Core error cells | 18,414 |
| `python src/data/check_leakage.py` | 29 of 29 checks pass |
| Two builds in a row | byte-identical example files |

The unseen tables (Soccer, German, Billionaire, Marketing, Restaurant) and Credit come from `scripts/prepare_unseen_data.py`. Their sources and licences are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md) and [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

---

## 3. Model (Milestones 4 and 5), GPU

Skip this section if you use the published final model.

```bash
# the M4 adapter: one epoch, best checkpoint, early stopping with patience 3 (about 6 h)
python src/llm/train_lora.py --model <gemma-4-E4B-it> --out <run dir> \
    --n-train 0 --epochs 1 --patience 3 --eval-steps 200 --save-steps 200
# the final model: equal-weight average of the M4 model and the two M5 retrains
python scripts/blend_models.py <final> <M4 merged> <retrain A merged> <retrain B merged>
```

Settings are in `configs/m4_f1_full.yaml`, and the seeds of the repeat runs are in `configs/m4_s1_seed7.yaml` and `configs/m4_s2_seed123.yaml`. Training on a different GPU can change the last digits of the loss. The selection rule in the reports (adopt a model only if validation F1 does not drop) is what decides which model is kept.

---

## 4. Final pipeline runs (Milestone 5), GPU

```bash
bash scripts/run_m5_final.sh <weights dir> <runs dir>
```

This runs the final pipeline on the five core validation splits, the five unseen tables and the Credit subset. Decoding is greedy (`do_sample=False`), so the same model on the same table gives the same answers. With 0.231 s per model call, the full set takes a few hours.

Scoring needs no GPU:

```bash
python scripts/score_m5_final_runs.py --runs <runs dir> --unseen data/unseen        # docs/tables/m5_final_rows.csv
python scripts/rescore_m5_baselines.py --raw <baseline runs dir> --unseen data/unseen   # docs/tables/m5_baselines_unseen.csv
```

| Result | Table | Expected |
|---|---|---|
| Validation F1, five core tables | `m5_final_rows.csv` | 0.932 |
| Unseen F1: Soccer / Billionaire / German / Marketing / Restaurant | `m5_final_rows.csv` | 0.807 / 0.766 / 0.780 / 0.177 / 0.006 |
| Mean unseen F1: ContextGuard / Raha + Baran / dBoost / HoloClean | `m5_baselines_unseen.csv` | 0.507 / 0.454 / 0.262 / 0.229 |

---

## 5. Milestone 6 results, CPU

These scripts read the run folders from section 4 and the cleaned Credit files the pipeline wrote there. They make no new model calls. Pass the paths explicitly. The defaults point to the folders the team used, which are not part of the repository.

```bash
# conservative mode: thresholds from the core validation runs, one replay on the unseen runs
python scripts/conservative_mode_replay.py --runs-dir <runs dir> --out docs/tables/m6_conservative_mode.csv

# recall by error type, ContextGuard and the three baselines on the same cells
python scripts/recall_by_error_type.py --final <runs dir> --unseen data/unseen --out docs/tables

# Credit: 10 seeds and 1,000 paired bootstrap resamples, two disjoint 30,000-row subsets
python scripts/credit_significance.py --subset-id all \
    --subset2-cleaned-csv <runs dir>/credit_subset2_cleaned_by_contextguard.csv

# Credit stress test at 5.5% and 10.35% feature errors, and the cross-tier trend
python scripts/credit_stress_test.py \
    --subset1-cleaned-csv <runs dir>/credit_cleaned_by_contextguard.csv \
    --subset2-cleaned-csv <runs dir>/credit_subset2_cleaned_by_contextguard.csv \
    --cleaned-5pct-csv <runs dir>/credit_stress_5pct_cleaned_by_contextguard.csv \
    --cleaned-10pct-csv <runs dir>/credit_stress_10pct_cleaned_by_contextguard.csv

# time per stage of the detector service
python scripts/benchmark_detector_stage.py --m3-dir <M3 subset run> --out docs/tables/m6_service_timings.csv
```

| Result | Table | Expected |
|---|---|---|
| Checks stop automatic repair on Marketing and Restaurant only | `m6_conservative_mode.csv` | `pass` is False for those two, True for the other eight |
| Credit, gradient boosting, gain over dirty at 2.6% errors | `m6_credit_significance.csv` | subset 1 +0.00200, subset 2 +0.00057 (interval includes 0) |
| Credit, gradient boosting, gain over dirty at 10.35% errors | `m6_credit_stress.csv` | +0.00216, 95% interval [+0.00096, +0.00351] |
| Recall on "valid value, wrong for this row", all five tables | `m6_recall_by_error_type.csv` | 0.0056 |

The 5.5% and 10.35% Credit subsets are rebuilt by `credit_stress_test.py --rebuild-subsets` from a fixed seed. Cleaning them needs one GPU run each, with the same pipeline settings as section 4.

---

## 6. The web app and job API

The web app runs without a GPU or a backend. With no API address set, it replays stored results for the three demo tables:

```bash
cd app/web && npm ci && npm run dev            # http://localhost:5173
```

With the job API and a model endpoint:

```bash
pip install -r app/api/requirements.txt
python app/api/make_code.py <name> --file <access file>   # shows a new access code once, stores only its hash
CG_MODEL_URL=<model endpoint> CG_MODEL_TOKEN=<token> CG_ACCESS_FILE=<access file> \
  CG_ALLOWED_ORIGINS=http://localhost:5173 uvicorn app.api.main:app --port 8000
cd app/web && VITE_API_URL=http://localhost:8000 npm run dev
```

Every setting is an environment variable, listed in `app/api/settings.py` and [`app/api/README.md`](app/api/README.md). The repository holds no address, token or server name. `python scripts/build_demo_results.py <runs dir>` rebuilds the demo replay files from pipeline runs. The API tests (`tests/test_job_api.py`, `tests/test_api_security.py`) run without a model.

---

## 7. Independent verification

A team member who did not assemble the repository clones it fresh, follows this file and the README, and records the outcome below. Each row is filled in by the person who ran it.

| Step | Run by | Date | Machine (CPU or GPU, OS) | Reproduced? | Deviations and fixes |
|---|---|---|---|---|---|
| 1. Install and tests | pending | | | | |
| 2. Data build and leakage checks | pending | | | | |
| 4. Scoring of the final runs | pending | | | | |
| 5. Conservative-mode replay and Credit significance | pending | | | | |
| 6. Web app in demo mode | pending | | | | |
| 4. One GPU pipeline run (Soccer) with the published model | pending | | | | |

Any difference found is fixed in the repository or explained in the last column. The check is finished when no row says pending.
