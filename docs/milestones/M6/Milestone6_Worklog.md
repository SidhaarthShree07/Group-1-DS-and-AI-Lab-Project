# Milestone 6 worklog

Each member fills in their own section: what they did, hours, and links to the files or pull requests they produced. Links are relative to this file.

---

## Sidhaarth — Web app, job API, deployment, model release, reproducibility, report and slides
**Dates:** 27 Nov – 10 Dec 2026 · **Hours:** 36

**Planning and reviews.** Wrote the Milestone 6 plan and the task split. Reviewed and merged the team's pull requests after checking them against the real runs: [Sahilpreet's detector stage](https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project/pull/23), [Jashan's Credit, upload and documentation work](https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project/pull/24) and [Aaradhya's model endpoint and deployment note](https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project/pull/25).

**Web app.** Built the front end: upload, the three repair modes (safe mode by default), the animated run with its six stages, a small waiting game for long jobs, the results screen with the evidence for every cell, accept, reject and typed values, and the downloads (cleaned table, change log, review list). With no API address it replays stored results for the demo tables. The sign-in screen has a **Try the demo** button that needs no access code: it loads the Beers table, plays about two minutes of the run with live counts and the game, then opens the review and edit screen. The sign-in screen also works on phones and short windows. The front end was written with an AI assistant from one main prompt plus about twenty follow-up fix chats; the API, the deployment and the version control were not (see the AI-use section of the report).

**Job API.** FastAPI service with access-code sign-in, a queue that runs one job at a time, conversion of other table formats to CSV, optional rule files, the three modes, the three repair states, decisions per cell, the summary and the three downloads. The model stage calls the model endpoint with a bearer token. Wired Sahilpreet's label-free table checks into the job: when they fail in automatic mode the repairs wait, and the person can apply the ones that passed the gate with one button. Marketing and Restaurant fail the checks, which takes their wrong applied repairs from 101 (43 and 58) to 0.

**Deployment.** Deployed the web app on Vercel and the job API behind a fixed HTTPS address, with the model on a GPU machine. Added the access-code gate, the lockout against guessing, and a content-security policy that lets the page call only the API address.

**Credit runs.** Ran the three Credit GPU runs Jashan needed (the second disjoint subset and the 5.5% and 10.35% error-rate subsets, with the label column dropped before cleaning) and handed him the cleaned files.

**Model release.** Published the final merged model with its model card and licence notices on Hugging Face ([Shree-007/contextguard-gemma-4-e4b-blend](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend)): CC BY-NC 4.0 for our changes, and Gemma 4 E4B-it stays Apache-2.0. The card links back to this repository, and the README links to the model.

**Security review.** Reviewed the committed and uncommitted code for bugs that could harm a laptop or a server (uploads, paths, headers and CORS, access-code storage, address handling behind a tunnel) and fixed what it found. Checked every file that goes to GitHub for private details.

**Reproducibility and documentation.** Wrote [`REPRODUCIBILITY.md`](../../../REPRODUCIBILITY.md): how to rerun every number from a clean checkout. Updated it with the results of Aaradhya's independent check and reran the conservative-mode and Credit steps myself with the full files. Wrote the overview, technical and model documents ([`docs/overview.md`](../../overview.md), [`docs/technical_doc.md`](../../technical_doc.md), [`docs/model_card.md`](../../model_card.md), [`docs/licenses.md`](../../licenses.md)), the pipeline and deployment diagrams ([`docs/figures/m6/`](../../figures/m6/)) and the README update.

**Report and slides.** Wrote the Milestone 6 report and the 14 slides (PPTX and PDF), with screenshots of the live app.

Files: [`app/web/`](../../../app/web/), [`app/api/`](../../../app/api/), [`REPRODUCIBILITY.md`](../../../REPRODUCIBILITY.md), [`scripts/build_demo_results.py`](../../../scripts/build_demo_results.py), [`scripts/setup_api_vm.sh`](../../../scripts/setup_api_vm.sh), [`tests/test_job_api.py`](../../../tests/test_job_api.py), [`tests/test_api_security.py`](../../../tests/test_api_security.py), [`tests/test_convert.py`](../../../tests/test_convert.py), [report](Milestone6_Report.md), [slides](slides/).

---

## Aaradhya — Model endpoint, VM setup, recall by error type, independent reproducibility check
**Dates:** 7 – 10 Dec 2026 · **Hours:** 3

**Model endpoint.** Wrote the HTTP service that runs the final model for the job API (`GET /health`, `POST /predict`, bearer token, one GPU call at a time), its tests, a restart script and a script that replays stored answers against a running endpoint. Replay on Soccer: 63 of 64 sampled decisions equal to the stored run; the other one sits at P(error) 0.500.

**Deployment.** One-command setup for a cloud GPU VM and the deployment notes.

**Recall by error type (course-team point 1).** Recall by error type and table for ContextGuard and the three baselines on the same cells.

**Independent reproducibility check.** Followed `REPRODUCIBILITY.md` from a fresh clone on a CPU machine. These match the published numbers: the data build (55,091 / 9,341 / 9,547 records, 18,414 core error cells, 29 of 29 leakage checks), the final-run scores of nine of the ten tables, all 225 baseline rows, the recall table (byte-identical), the conservative-mode checks of nine of the ten tables, and the gradient boosting and logistic regression rows of the Credit stress test. The random forest rows of the stress test moved by up to 0.0004 in mean AUC on his machine. Not re-derived by him: Restaurant, the ContextGuard gains on Credit and the Soccer GPU run, because their inputs are not published or need a GPU. The steps the guide was missing are now in it.

Files: [`src/service/model_server.py`](../../../src/service/model_server.py), [`scripts/run_model_server.sh`](../../../scripts/run_model_server.sh), [`scripts/check_model_server.py`](../../../scripts/check_model_server.py), [`tests/test_m6_model_server.py`](../../../tests/test_m6_model_server.py), [`scripts/setup_vm.sh`](../../../scripts/setup_vm.sh), [`docs/DEPLOYMENT_MODEL.md`](../../DEPLOYMENT_MODEL.md), [`scripts/recall_by_error_type.py`](../../../scripts/recall_by_error_type.py), [`docs/tables/m6_recall_by_error_type.csv`](../../tables/m6_recall_by_error_type.csv).

---

## Jashan — Credit significance and stress tests, upload checks, demo tables, documentation
**Dates:** 30 Nov – 10 Dec 2026 · **Hours:** 20

**Credit significance (course-team point 2).** Tested the Credit downstream result on two disjoint 30,000-row subsets, each with 10 training seeds (42 to 51) and 1,000 paired bootstrap resamples on the same clean test split ([`scripts/credit_significance.py`](../../../scripts/credit_significance.py), [`docs/tables/m6_credit_significance.csv`](../../tables/m6_credit_significance.csv)). At the natural 2.6% error rate:
- Subset 1: gradient boosting gains +0.00200 in ROC-AUC (interval [+0.00082, +0.00311], excludes 0); the random forest and logistic regression changes are within noise.
- Subset 2 (651 repairs applied): gradient boosting gains +0.00057 (interval includes 0), so the gain does not repeat; the random forest is within noise.
- A single-column ablation showed that the drop of the linear model on subset 2 comes from one column, `NumberOfTime60-89DaysPastDueNotWorse`, where the code 98 is changed to 0; the other repaired columns change the AUC by about 0.

**Stress test at higher error rates (course-team point 2b).** Built two 30,000-row training subsets with a fixed default rate of 6.68% and 5.5% and 10.35% of the feature cells wrong, cleaned them with ContextGuard (1,149 and 1,718 repairs applied), and compared the dirty file, a simple column-median fill and the clean file over 10 seeds and 1,000 bootstrap resamples ([`scripts/credit_stress_test.py`](../../../scripts/credit_stress_test.py), [`docs/tables/m6_credit_stress.csv`](../../tables/m6_credit_stress.csv)):
- At 5.5%: gradient boosting gains +0.00103, the same as median fill (+0.00113); the random forest stays within noise.
- At 10.35%: gradient boosting gains +0.00216 and the random forest +0.00191 (interval [+0.00031, +0.00391]); gradient boosting does not beat median fill.
- A paired bootstrap across the three error rates ([`docs/tables/m6_credit_trend_bootstrap.csv`](../../tables/m6_credit_trend_bootstrap.csv)) shows a positive trend in two of the four tree-model cases.

**Upload checks.** `read_table` returns a table with every cell as text, or a plain message for the user, for CSV and the other supported formats; 21 unit tests ([`src/service/upload_checks.py`](../../../src/service/upload_checks.py), [`tests/test_upload_checks.py`](../../../tests/test_upload_checks.py)).

**Demo tables.** Three small demo tables with public names and no private data: `beers_demo.csv` with its rule file `beers.yaml`, `soccer_demo.csv` and `billionaire_demo.csv` ([`app/web/public/demo/`](../../../app/web/public/demo/)), and their entries in [`THIRD_PARTY.md`](../../../THIRD_PARTY.md).

**Documentation and tests.** The user guide ([`docs/USER_GUIDE.md`](../../USER_GUIDE.md)), the data card ([`docs/DATA_CARD.md`](../../DATA_CARD.md)), revised after review. Tests check that the published tables match the numbers in the text, that the demo tables and rule file are as described, and that the documents contain no local paths ([`tests/test_m6_jashan.py`](../../../tests/test_m6_jashan.py)).

---

## Sahilpreet — Detector and validator service, conservative mode, evaluation update
**Dates:** 3 – 4 Dec 2026 · **Hours:** 11

**Detector, context, gate and validator service.** Implemented `prepare` and `finish` for the job API with the frozen Milestone 5 pipeline settings. `finish` returns the same three repair states (`verified`, `not_verified`, `needs_review`) in all three modes; the rules come only from the rule file the user uploads, and the job API decides what is applied ([`src/service/detector_stage.py`](../../../src/service/detector_stage.py)).

**Conservative mode and table checks (course-team point 3).** Chose label-free table checks on the five core validation tables only (estimated error rate at least 0.020, flagged share at most 0.350, no more than half of the flags in one column, at least 5% of the repairs already seen in the column, plus a warning when D2 fires on more than half of a column) and replayed them once on the five unseen runs ([`scripts/conservative_mode_replay.py`](../../../scripts/conservative_mode_replay.py), [`docs/tables/m6_conservative_mode.csv`](../../tables/m6_conservative_mode.csv)). Restaurant (98.31% of repairs wrong, 58 of 59) and Marketing (13.44% wrong, 43 of 320) fail the checks; Soccer, German and Billionaire pass. In the app the checks warn and the user decides.

**Timings and tests.** Measured the CPU time per stage of the service in all three modes on Hospital, Flights and Beers ([`scripts/benchmark_detector_stage.py`](../../../scripts/benchmark_detector_stage.py), [`docs/tables/m6_service_timings.csv`](../../tables/m6_service_timings.csv)) and wrote the service tests ([`tests/test_m6_detector_stage.py`](../../../tests/test_m6_detector_stage.py)).

**Evaluation update.** Collected the final table-level numbers of Milestones 5 and 6 and the findings on the table checks, with the scripts and tables that reproduce them ([`docs/evaluation_m6.md`](../../evaluation_m6.md)).
