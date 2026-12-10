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
python3.12 -m venv .venv && source .venv/bin/activate     # on Ubuntu: sudo apt install python3.12-venv first
python --version                                            # must say 3.12; if the venv failed, pip would install into the system Python
pip install -r requirements.txt
pip install -r app/api/requirements.txt                     # FastAPI and the table readers; the API tests stop without it
python -m pytest -q
```

The data tests skip until the data is built, and the LoRA tests skip without PyTorch. Every other test must pass: on a CPU-only machine the result is 252 passed and 9 skipped.

---

## 2. Data (Milestone 2), CPU

```bash
bash scripts/build_all.sh
```

This one command downloads every public source at a pinned version, with each file checked against its SHA-256. It then builds the tables, splits, synthetic errors and fine-tuning examples, and runs the leakage checks. There is one manual step. TableEG's annotation files exist only on Google Drive (link in the README). The folder holds no zip files: press **Download all** in a browser, and Google makes the two `TableEG-<date>-00N.zip` files. Put them, unchanged, into `data/raw/tableeg/` before running the build. Allow about 25 minutes; the download script has no timeout, so an unreachable address can add several minutes.

| Check | Expected |
|---|---|
| Last line of the build | `Milestone 2 data build finished` |
| `train.jsonl` / `val.jsonl` / `test.jsonl` | 55,091 / 9,341 / 9,547 records |
| Core error cells | 18,414 |
| `python src/data/check_leakage.py` | 29 of 29 checks pass |
| Two builds in a row | byte-identical example files |

The build adds an `abstain` field (always false) to the example files, so `data/sample/m2_examples_sample.jsonl` and the SHA-256 values in the Milestone 2 handover notes differ from before. Without that field all three files give exactly the Milestone 2 hashes.

The unseen tables (Soccer, German, Billionaire, Marketing, Restaurant) and Credit come from `scripts/prepare_unseen_data.py`. It reads a `TableEG/` folder at the top of the repository (`TableEG/source/...` and `TableEG/test_dataset/exp_1/...`), which is the unpacked TableEG release, so unpack it there first. Their sources and licences are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md) and [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

---

## 3. Model (Milestones 4 and 5), GPU

Skip this section if you use the published final model. Note that `scripts/run_m5_final.sh` (section 4) always starts with the blend command shown below, which needs the three fine-tuned checkpoints; with the published model, comment that line out and pass the published folder as the model.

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

This runs the final pipeline on the five core validation splits, the five unseen tables and the Credit subset. The script expects the Credit subset in `data/unseen_credit30k` (its fourth argument), which `prepare_unseen_data.py` does not create. The model needs about 16.3 GiB, but the pipeline reserves only half of the card by default, so on a 24 GB card add `--memory-fraction 0.9` to the options (not tested on a 24 GB card). Decoding is greedy (`do_sample=False`), so the same model on the same table gives the same answers. With 0.231 s per model call, the full set takes a few hours.

Scoring needs no GPU. `score_m5_final_runs.py` expects the runs under `<runs dir>/final_pipeline/` (and the earlier runs under `<runs dir>/as_run/`), but `run_m5_final.sh` writes `final_val`, `final_unseen_*` and the Credit run directly into `<runs dir>`: move them into `<runs dir>/final_pipeline/` first, or the scorer stops with `FileNotFoundError`. The scripts write into `docs/tables/` by default; pass `--out <new folder>` and compare, because a missing run folder would otherwise replace a published table with a shorter one.

```bash
python scripts/score_m5_final_runs.py --runs <runs dir> --unseen data/unseen        # docs/tables/m5_final_rows.csv
python scripts/rescore_m5_baselines.py --raw <baseline runs dir> --unseen data/unseen   # compares with the published baseline tables
```

`rescore_m5_baselines.py` does not write a table: it re-scores the baseline outputs, prints every difference from the published `m5_baselines_*.csv` files and exits with 1 if there is one (225 rows, no differences when reproduced).

| Result | Table | Expected |
|---|---|---|
| Validation F1, five core tables | `m5_final_rows.csv` | 0.932 (all five tables pooled, flag rule `is_error`; the mean of the five tables is 0.914) |
| Unseen F1: Soccer / Billionaire / German / Marketing / Restaurant | `m5_final_rows.csv` | 0.807 / 0.766 / 0.780 / 0.177 / 0.006 (flag rule "decision not keep") |
| Mean unseen F1: ContextGuard / Raha + Baran / dBoost / HoloClean | `m5_baselines_unseen.csv` | 0.507 / 0.454 / 0.262 / 0.229 |

The run folders of the final runs and the baseline outputs are not part of the repository, so this step can be repeated only by someone who has them or who reruns section 4.

---

## 5. Milestone 6 results, CPU

These scripts read the run folders from section 4 and the cleaned Credit files the pipeline wrote there. They make no new model calls. Pass the paths explicitly. The defaults point to the folders the team used, which are not part of the repository. The recall script also needs `--baselines <baseline runs dir>`, because its default folder does not exist in a clone.

```bash
# conservative mode: thresholds from the core validation runs, one replay on the unseen runs
python scripts/conservative_mode_replay.py --runs-dir <runs dir> --out docs/tables/m6_conservative_mode.csv

# recall by error type, ContextGuard and the three baselines on the same cells
python scripts/recall_by_error_type.py --final <runs dir> --unseen data/unseen --out docs/tables

# Credit: put the row list of the first subset where the scripts look for it, and the first subset's cleaned file next to it
mkdir -p data/unseen/credit && cp data/credit/credit_subset_rows.csv data/unseen/credit/
cp <runs dir>/credit_cleaned_by_contextguard.csv data/unseen/credit/

# Credit: 10 seeds and 1,000 paired bootstrap resamples, two disjoint 30,000-row subsets
python scripts/credit_significance.py --subset-id all \
    --subset2-cleaned-csv <runs dir>/credit_subset2_cleaned_by_contextguard.csv --out-csv <new folder>/m6_credit_significance.csv

# Credit stress test at 5.5% and 10.35% feature errors, and the cross-tier trend
python scripts/credit_stress_test.py \
    --subset1-cleaned-csv <runs dir>/credit_cleaned_by_contextguard.csv \
    --subset2-cleaned-csv <runs dir>/credit_subset2_cleaned_by_contextguard.csv \
    --cleaned-5pct-csv <runs dir>/credit_stress_5pct_cleaned_by_contextguard.csv \
    --cleaned-10pct-csv <runs dir>/credit_stress_10pct_cleaned_by_contextguard.csv \
    --out-csv <new folder>/m6_credit_stress.csv --trend-csv <new folder>/m6_credit_trend_bootstrap.csv

# time per stage of the detector service
python scripts/benchmark_detector_stage.py --m3-dir <M3 subset run> --out docs/tables/m6_service_timings.csv
```

| Result | Table | Expected |
|---|---|---|
| Checks stop automatic repair on Marketing and Restaurant only | `m6_conservative_mode.csv` | `all_checks_passed` is False for those two, True for the other eight (`pass_d2_fire_check` alone is also False for Movies, German and Billionaire: that check only warns) |
| Credit, gradient boosting, gain over dirty at 2.6% errors | `m6_credit_significance.csv` | subset 1 +0.00200, subset 2 +0.00057 (interval includes 0) |
| Credit, gradient boosting, gain over dirty at 10.35% errors | `m6_credit_stress.csv` | +0.00216, 95% interval [+0.00096, +0.00351] |
| Recall on "valid value, wrong for this row", all five tables | `m6_recall_by_error_type.csv` | 0.0056 |

**Credit inputs.** The Credit table comes from the Kaggle "Give Me Some Credit" data (through TableEG), which the Kaggle rules do not allow us to redistribute. The repository therefore holds only the row numbers of the first 30,000-row subset, [`data/credit/credit_subset_rows.csv`](data/credit/credit_subset_rows.csv) (no values), and the scripts rebuild the second subset and the two stress subsets from it with fixed seeds. The four `*_cleaned_by_contextguard.csv` files contain Credit values, so they are not published either: produce them with the Credit run of section 4, or the ContextGuard rows of the stress test stay `PENDING_GPU_RUN` (without them the stress test still runs, in about 19 minutes). The scripts write into `docs/tables/` by default, so pass `--out-csv` and `--trend-csv` to a new folder and compare.

**Small differences between machines.** Credit significance reproduced byte for byte on one machine. On the stress test, a few rows move in the fourth or fifth decimal of the mean AUC depending on the machine and library versions: on the independent check machine the random forest rows differed by up to 0.0004 (dirty at 10.35%: 0.83976 against 0.84020 published); on the machine that produced the files used for the rerun in section 7, four gradient boosting rows differed by up to 0.00003 and the random forest rows were identical. Two runs on one machine agree to about 0.000001. The conclusions do not change, but at 10.35% the published random forest gain is +0.00191 with a lower limit of +0.00031, so do not lean on the exact digits of that result.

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

| Step | Run by | Date | Machine (CPU or GPU, OS) | Reproduced? | Deviations and fixes | After the fixes |
|---|---|---|---|---|---|---|
| 1. Install and tests | Aaradhya | 10 Dec 2026 | CPU, Ubuntu 24.04, Python 3.12.3 | Yes, after one extra install | Pytest stopped at `No module named 'fastapi'`; fixed in section 1. After the install: 252 passed, 9 skipped | **Yes** |
| 2. Data build and leakage checks | Aaradhya | 10 Dec 2026 | CPU, Ubuntu 24.04 | Yes | Records 55,091 / 9,341 / 9,547, 18,414 core error cells and 29 of 29 checks match; every `docs/tables` file unchanged; a second build gave byte-identical example files. Two steps the guide lacked (the Drive zips, the `TableEG/` folder) are now in section 2 | **Yes** |
| 4. Scoring of the final runs | Aaradhya | 10 Dec 2026 | CPU, Ubuntu 24.04 | Partly | 9 of 10 tables: all 460 rows equal; baselines: 225 rows, 0 differences. The Restaurant run folder was not available, so its 24 rows were not rebuilt. The run-folder layout is now in section 4 | **Yes**, given the run folders of a section 4 run (they hold full table contents, so they are not published) |
| 5. Conservative-mode replay | Aaradhya; rerun by Sidhaarth | 10 Dec 2026 | CPU, Ubuntu 24.04; CPU, macOS | Partly (9 of 10 tables) | Aaradhya: 9 of 10 tables equal in every column. Sidhaarth reran all 10 tables with the full run folders, Restaurant included: byte-identical to `m6_conservative_mode.csv` | **Yes** |
| 5. Credit significance and stress test | Aaradhya; rerun by Sidhaarth | 10 Dec 2026 | CPU, Ubuntu 24.04; CPU, macOS | No (inputs missing) | Aaradhya: `credit_subset_rows.csv` was missing; stress test without ContextGuard rows: 12 gradient boosting and logistic regression rows equal, 6 random forest rows within 0.0004. The row list is now in the repository. Sidhaarth reran both scripts with the cleaned files: significance byte-identical (18 rows); stress test 20 of 24 rows identical, 4 gradient boosting rows within 0.00003 in mean AUC, ContextGuard gains unchanged (10.35%: random forest +0.00191 [+0.00031, +0.00391], gradient boosting +0.00218 against +0.00216 published) | **Yes**, with the cleaned files from a Credit run (not published: Kaggle rules) |
| 5. Recall by error type | Aaradhya | 10 Dec 2026 | CPU, Ubuntu 24.04 | Yes | `m6_recall_by_error_type.csv` byte-identical. The command needs `--baselines`, now in section 5 | **Yes** |
| 6. Web app in demo mode | Aaradhya | 10 Dec 2026 | CPU, Ubuntu 24.04 | Yes | Soccer demo run to the end locally, Beers on the public site; review table and the three downloads work | **Yes** |
| 4. One GPU pipeline run (Soccer) with the published model | Sidhaarth | 9 Dec 2026 | GPU, Linux | Yes | Soccer run end to end through the job API with the final model, about 67 s. Aaradhya's replay of the stored decisions against a running endpoint: 63 of 64 sampled equal, the other at P(error) 0.500 | **Yes** |

Any difference found is fixed in the repository or explained in the last column. The check is finished when no row says pending.

**Open items.** The full run folders of the final runs, the cleaned Credit files and the baseline outputs are not published, because they hold full contents of the benchmark tables and Kaggle's rules do not allow redistributing Credit; they are produced by sections 4 and 5. The independent check re-derived the data build, nine of the ten tables of final-run scores, all 225 baseline rows, the recall table and the conservative-mode checks; the remaining items were rerun by Sidhaarth with the full files, as shown in the last column.
