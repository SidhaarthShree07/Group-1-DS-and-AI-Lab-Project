# ContextGuard: Milestone 6 Report
## Deployment, Documentation and Final Results

Group 1, DSAI Lab. 10 December 2026. Every number in this report comes from a run file or a table in `docs/tables/`.

---

## 1. Introduction

ContextGuard finds wrong cells in a table and proposes repairs. Cheap detectors pick the suspicious cells. A fine-tuned Gemma 4 E4B-it model then reads each one with its row, its column and related rows. A gate and a validation layer decide which repairs can be trusted. Milestones 1 to 5 built and evaluated this pipeline. Milestone 6 makes it usable by someone who is not on the team:

- **Deployment.** A web app where a user uploads a table, chooses how repairs are applied, watches the run, reviews each flagged cell with its evidence, and downloads the cleaned table, a change log and a review list.
- **Documentation.** README, user guide, technical documentation, API documentation, model card, data card, and a reproducibility guide with an independent-check record.
- **Final results.** The Milestone 5 results completed with the analysis the course team asked for after Milestone 5: where ContextGuard can be relied on, whether the Credit gain is real, and whether automatic repair needs a more conservative mode (Section 9 maps each point to its answer).

---

## 2. System overview

<p><img src="../../figures/m6/pipeline.svg" alt="ContextGuard pipeline"></p>

*Figure 1. The pipeline: six stages, three states, and the mode that decides what is applied. No labels are used at run time.*

| Stage | What it does | Where |
|---|---|---|
| Read | Converts the upload to CSV text (CSV, Excel, ODS, JSON, Parquet) and checks encoding, delimiter, size and empty columns | `app/api/convert.py`, `src/service/upload_checks.py` |
| Detect | Six cheap detectors flag candidate cells; a cell flagged only by the pattern detector D2, in a column where D2 fires on more than half the cells, is dropped | `src/detectors/`, `src/service/detector_stage.py` |
| Context | Builds one prompt per candidate: the row, a column profile, dependent columns and similar rows | `src/profiling/context.py` |
| Model | The final model answers two questions per cell: is it wrong, and what should it be. It returns P(error) and a confidence for every token of the repair | model endpoint, `POST /predict` |
| Gate | Flags a cell at P(error) of 0.5 or more; proposes the repair at 0.8 or more, if the weakest repair token is at least 0.9 and the column is not contested | `src/service/detector_stage.py` |
| Validate | Checks each repair against the user's rule file, if one is given, and runs the label-free table checks (Section 7) | `src/validation/` |

Each flagged cell ends in one of three states. The state does not depend on the repair mode:

| State | Meaning |
|---|---|
| **Verified** | A rule in the user's rule file confirms the repair, independently of the model |
| **Not verified** | The repair passed the gate, but no rule covers the column |
| **Needs review** | The model was not sure enough, or no repair was proposed; the cell is held for a person |

The **mode** only decides which repairs are applied without a click:

| Mode | Applied without a click | Rule file |
|---|---|---|
| Safe mode (default) | nothing | optional; marks repairs as verified so they can be accepted together |
| Verified only | verified repairs | needed |
| Automatic | verified and not-verified repairs, unless the table checks fail; then only verified ones | optional |

---

## 3. Deployment

<p><img src="../../figures/m6/architecture_app.svg" alt="Deployment architecture"></p>

*Figure 2. The deployed parts in three zones. Only the job API talks to the model endpoint.*

| Part | Technology | Role |
|---|---|---|
| Web app | Vite, plain JavaScript, static site on Vercel | upload, run screen, results, review, downloads; replays stored results when no API is connected |
| Job API | FastAPI, one worker, jobs on disk | runs a job end to end, one at a time; stores cells, decisions and summaries; builds the downloads |
| Model endpoint | the final merged model, bfloat16, loaded once | `POST /predict` (batches of prompts), `GET /health`; needs a bearer token |
| Public address | Cloudflare tunnel in front of the job API | HTTPS for the web app; the API itself listens only on the local machine |

**Running a job.** The web app posts the file, the mode and the optional rule file. The API answers with a job id at once and runs the job in the background. The web app polls the job and shows each stage as it happens: rows read, candidates, and live counts of flagged, proposed and held cells while the model runs. When the job is done, the web app pages through the flagged cells by state and sends each accept or reject decision. A user may also type their own value for a cell. That value goes into the cleaned table and is kept in the change log next to the model's proposal.

**Security.** The API is reachable from the internet, so it was built to be safe by default:

- Every request needs a personal access code. The server stores only a scrypt hash of each code, so a copied access file reveals no code.
- After five wrong codes from one address the address is locked out for 15 minutes, and many wrong codes from anywhere slow every new attempt.
- Each person sees only their own jobs. Jobs and uploads are deleted after a fixed time.
- Uploads are limited to 20 MB and checked against zip bombs. Rule files are read with a safe YAML loader.
- CORS allows only the web app's address. Security headers are set on every answer. The API documentation pages are switched off when access codes are on.
- A job that runs longer than one hour is stopped.
- The repository holds no address, token, server name or hardware detail; every setting is an environment variable.

The model runs on the team's GPU machine. Each GPU run waits until a team member approves it, and runs under a memory cap, a time limit and no network access. The scripts that connect the API to that machine are kept out of the public repository, because they describe the machine and its access checks. They are not needed to reproduce any result: the pipeline runs on any GPU with the published model, and the web app runs in demo mode with no GPU (`REPRODUCIBILITY.md`).

**Tests.** The job API and its security features are covered by 29 tests (`tests/test_job_api.py`, `tests/test_api_security.py`, `tests/test_convert.py`), all passing. The detector service and the upload checks have their own tests (`tests/test_m6_detector_stage.py`, `tests/test_upload_checks.py`, `tests/test_m6_jashan.py`).

---

## 4. The web app

<p><img src="../../figures/m6/app/01_home.jpg" alt="Home page"></p>

*Figure 3. Home page. The dots form a table; amber dots are the wrong cells.*

<p><img src="../../figures/m6/app/02_how_it_works.jpg" alt="How it works"></p>

*Figure 4. "How it works" explains the three states with one example each.*

<p><img src="../../figures/m6/app/03_upload_mode.jpg" alt="Upload and mode"></p>

*Figure 5. A table and its rule file are attached and the mode is chosen. The note under the rule file changes with the mode (here demo mode, Beers table).*

<p><img src="../../figures/m6/app/04_run_model_stage.jpg" alt="Run screen, model stage"></p>

*Figure 6. The run screen while the model works (Beers demo, safe mode, 486 candidates). The counts at the bottom grow as answers arrive.*

<p><img src="../../figures/m6/app/05_run_finished.jpg" alt="Run finished"></p>

*Figure 7. The finished run: 396 cells flagged, 384 repairs verified by the rule file, 12 held for review. Nothing is applied in safe mode.*

<p><img src="../../figures/m6/app/06_results_summary.jpg" alt="Results summary"></p>

*Figure 8. The results page (soccer test table, verified-only mode): the four counts, the label-free table checks, flagged cells per column and time per stage.*

<p><img src="../../figures/m6/app/07_flagged_cells.jpg" alt="Flagged cells and evidence"></p>

*Figure 9. Flagged cells. Each row shows the old and proposed values with the changed characters marked, the state and P(error). The panel on the right shows the evidence, the whole row and the accept and reject buttons.*

**Downloads.**

| File | Contents |
|---|---|
| Cleaned table | the uploaded table with every accepted or applied repair (or the user's own value) |
| Change log | every flagged cell: old value, model value, user value, final value, state, P(error), weakest token, decision, evidence |
| Review list | the cells still waiting for a decision |

**Acceptance test (9 December 2026).** Five runs through the deployed app, on tables with known errors. The soccer tables are 300 rows from the unseen Soccer split, each with an answer key. Soccer B was uploaded as an Excel file.

| Table | Mode | Rule file | Flagged | Planted errors found | Repairs proposed |
|---|---|---|---|---|---|
| Soccer A (CSV) | Safe | none | 121 | 73 of 108 | 38 |
| Soccer A (CSV) | Verified only | yes | 121 | 73 of 108 | 32 (5 verified) |
| Soccer B (Excel) | Safe | none | 113 | 66 of 112 | 22 |
| Soccer B (Excel) | Automatic | none | 113 | 66 of 112 | 22 |
| Beers demo | Safe | yes | 396 | – | 384 verified, 12 held |

The model's answers were identical in the two Soccer A runs; the mode and the rule file changed only the states and what was applied. For all five jobs the three downloads were rebuilt and checked against the decisions: same shape as the upload, the expected number of changed cells, and the user's own value where one was typed. Two of the five verified birth-year repairs were wrong although inside the allowed range (for example 1995 for a player born in 1978). A range rule cannot catch a wrong value that is still in range. Section 10 lists this limit.

---

## 5. Documentation

| Document | For whom | Contents |
|---|---|---|
| [`README.md`](../../../README.md) | everyone | overview, results, quick start, web app, repository layout, limitations |
| [`REPRODUCIBILITY.md`](../../../REPRODUCIBILITY.md) | anyone checking results | every result with the command and table that produce it, hardware needs, the independent-check record |
| [`docs/USER_GUIDE.md`](../../USER_GUIDE.md) | users of the app | upload formats, modes, states, rule files, downloads |
| [`docs/technical_doc.md`](../../technical_doc.md) | developers | environment, data pipeline, model, training, inference, deployment, error handling |
| [`docs/api_doc.md`](../../api_doc.md), [`app/web/API.md`](../../../app/web/API.md) | developers | every endpoint with requests, answers and error codes |
| [`docs/model_card.md`](../../model_card.md) | users of the model | intended use, training data, results per table, limits, licence |
| [`docs/DATA_CARD.md`](../../DATA_CARD.md) | users of the data | sources, licences, error types, demo tables |
| [`docs/overview.md`](../../overview.md) | first-time readers | one-page map of the project |
| [`docs/DEPLOYMENT_MODEL.md`](../../DEPLOYMENT_MODEL.md) | whoever runs the model | requirements, setup and checks for the GPU model endpoint |
| [`docs/evaluation_m6.md`](../../evaluation_m6.md) | reviewers | final per-table numbers of Milestones 5 and 6, the conservative-mode findings and the service timings |

---

## 6. Final results on the unseen tables

The final pipeline was run once on five tables it never saw during training or model choice. Every method is scored on the same cells (Raha's 20 labelled rows are left out). Source: `docs/tables/m5_final_rows.csv`, `m5_baselines_unseen.csv`.

| Table | Error rate | ContextGuard F1 | Precision | Recall | Raha + Baran (20 labels) | dBoost | HoloClean | Wrong applied repairs |
|---|---|---|---|---|---|---|---|---|
| Soccer | 4.0% | **0.807** | 0.977 | 0.688 | 0.458 | 0.108 | 0.023 | 6.0% |
| Billionaire | 9.0% | **0.766** | 0.938 | 0.648 | 0.572 | 0.353 | 0.423 | 4.0% |
| German | 41.5% | 0.780 | 0.976 | 0.649 | **0.873** | 0.433 | 0.675 | 1.5% |
| Marketing | 21.3% | 0.177 | 0.998 | 0.097 | 0.366 | **0.413** | 0.027 | 13.4% |
| Restaurant | 0.5% | 0.006 | – | – | 0.000 | 0.002 | 0.000 | 98.3% |

ContextGuard has the best F1 on Soccer and Billionaire. Raha with 20 labels is better on German, and dBoost is better on Marketing. Restaurant defeats every method. We do not use the mean F1 as the headline, because it hides these differences.

### 6.1 Recall by error type

To see why the results differ, every error was given a type and a kind, and recall was measured for ContextGuard and the baselines on the same cells (`docs/tables/m6_recall_by_error_type.csv`, all five unseen tables together).

| Kind of error | Errors | ContextGuard | Sent to the model | dBoost | Raha + Baran |
|---|---|---|---|---|---|
| Missing value | 16,701 | **0.933** | 1.000 | 0.514 | 0.912 |
| Typo (1 to 3 edits) | 3,880 | 0.358 | 0.405 | 0.344 | 0.406 |
| Truncated | 1,004 | 0.046 | 0.077 | 0.147 | 0.138 |
| Valid value, wrong for this row | 24,557 | 0.006 | 0.026 | **0.558** | 0.297 |

Two findings stand out:

- **Missing values and typos the detectors send on are handled well.** On Soccer, 66% of typos are found, against 12% for dBoost and 20% for Raha.
- **A valid value in the wrong row is almost never found.** Only 2.6% of these errors are even sent to the model. They are 88% of Marketing's errors, which explains its recall of 0.097. A value that is valid for the column does not look unusual to any cheap detector, so the model never sees it. dBoost catches many of them because it models the joint distribution of values in a row.

### 6.2 Where ContextGuard can be relied on

| Situation | Evidence | Use ContextGuard? |
|---|---|---|
| Typos, broken formats and missing values in names, places, codes and dates | Soccer, Billionaire, German: precision 0.94 to 0.98, wrong applied repairs 1.5% to 6.0% | Yes, in any mode |
| Errors that are valid values placed in the wrong row | Marketing: recall 0.097 | No; a row-level model such as dBoost finds more |
| Tables with very few errors | Restaurant: 0.5% of cells wrong, 58 of 59 applied repairs wrong | Only in safe mode; the table checks stop automatic repair |
| A rule file is available | Verified repairs are confirmed by the rules, not the model | Yes; verified only is the safest automatic mode |

---

## 7. Conservative mode

Automatic repair is risky on tables like Marketing (13.4% of applied repairs wrong) and Restaurant (98.3%). We added label-free table checks that run before anything is applied. Their thresholds were chosen on the five core validation tables only and written down before they were applied to the unseen tables. They were then replayed once on the stored unseen runs, with no new model calls (`scripts/conservative_mode_replay.py`, `docs/tables/m6_conservative_mode.csv`).

| Check (no labels used) | Range on validation | Threshold |
|---|---|---|
| Estimated table error rate (EM estimate) | 0.026 to 0.253 | at least 0.020 |
| Share of cells that are candidates | 0.137 to 0.294 | at most 0.350 |
| Share of candidates in the busiest column | 0.268 to 0.360 | at most 0.500 |
| Share of proposed repairs already present in their column | 0.085 to 0.965 | at least 0.050 |

| Table | Checks passed? | Applied without checks (wrong) | Applied with checks (wrong) |
|---|---|---|---|
| Soccer | yes | 217 (13) | 217 (13) |
| German | yes | 5,476 (82) | 5,476 (82) |
| Billionaire | yes | 1,435 (67) | 1,435 (67) |
| Marketing | **no** | 320 (43) | **0** |
| Restaurant | **no** | 59 (58) | **0** |

The checks stop automatic repair on exactly the two tables where it went wrong, and leave the other three unchanged. On Restaurant the estimated error rate is 0.07%. On Marketing 64% of the candidates sit in one column. In the app the checks do not refuse the run. They hold back the not-verified repairs and show a warning. The user can still apply the repairs that passed the gate, or review them one by one (Figure 8 shows a run where the checks passed).

---

## 8. Downstream test: Credit

In Milestone 5, training a credit-default classifier on the cleaned Credit table raised ROC-AUC by about 0.003. The question was whether that gain is larger than run-to-run variation. Each classifier was trained with 10 seeds on the dirty, cleaned and clean tables. The gain was tested with 1,000 paired bootstrap resamples of the test set, on two disjoint 30,000-row subsets. Two subsets with more feature errors (5.5% and 10.35%) were added as a stress test (`scripts/credit_significance.py`, `scripts/credit_stress_test.py`; `docs/tables/m6_credit_significance.csv`, `m6_credit_stress.csv`).

| Feature errors | Subset | Gradient boosting: gain over dirty (95% interval) | Random forest: gain over dirty (95% interval) |
|---|---|---|---|
| 2.6% (natural) | 1 | +0.00200 (+0.00082 to +0.00311) | −0.00031 (−0.00168 to +0.00104) |
| 2.6% (natural) | 2 | +0.00057 (−0.00021 to +0.00120) | −0.00003 (−0.00144 to +0.00164) |
| 5.5% | stress | +0.00103 (+0.00007 to +0.00208) | −0.00011 (−0.00200 to +0.00120) |
| 10.35% | stress | **+0.00216 (+0.00096 to +0.00351)** | **+0.00191 (+0.00031 to +0.00391)** |

- **At the natural error rate the gain is not dependable.** It is outside noise on one subset for gradient boosting, inside noise on the other, and inside noise on both for the random forest.
- **At 10.35% feature errors both tree models gain, and the intervals exclude zero.** The room to gain also grows with the error rate. The clean-data ceiling for the random forest rises from +0.005 to +0.010.
- **Simple median imputation does as well for gradient boosting.** At 5.5% and 10.35%, ContextGuard's gain is not distinguishable from filling empty cells with the column median (difference +0.00071 at 10.35%, interval −0.00063 to +0.00238).
- **Logistic regression is hurt on two subsets.** The cause is one column: a sentinel value 98 ("unknown") was repaired to 0. This is a domain convention that a cleaning model cannot know without being told; a rule file can protect such columns.

So on Credit, cleaning helps a downstream model only when errors are frequent, and even then not more than a simple baseline for gradient boosting. We state this as it is.

---

## 9. Response to the Milestone 5 review

| Point raised | Answer | Section |
|---|---|---|
| Explain the uneven results on the unseen tables: where ContextGuard can and cannot be relied on; give Restaurant and Marketing more weight | Recall by error type: missing values and typos are handled well; valid values in the wrong row are almost never found (Marketing); very clean tables defeat every method (Restaurant). A table of when to use it | 6, 6.1, 6.2 |
| Separate the share of the Credit gap closed from the actual ROC-AUC gain; is it meaningful and repeatable? | 10 seeds, paired bootstrap, two subsets, stress test: not dependable at the natural rate; real at 10.35% errors but not better than median fill for gradient boosting | 8 |
| Risk of automatic repair on hard tables; is a conservative mode needed? | Safe mode is the default. Label-free table checks, chosen on validation, stop automatic repair on Marketing and Restaurant only | 2, 7 |
| Balanced conclusions backed by table-level results, not averages | Results are reported table by table; the mean is no longer the headline; limits are stated | 6, 10, 12 |

---

## 10. Limitations

- **Valid values in the wrong row** are almost never detected, because no cheap detector sends them to the model (recall 0.006 over 24,557 such errors).
- **Very clean tables.** When fewer than about 2% of cells are wrong, false flags outnumber real errors. The table checks stop automatic repair, but the review list is still mostly noise.
- **Range rules cannot catch wrong values inside the range.** A verified birth year can still be the wrong year.
- **Domain conventions** such as sentinel codes are unknown to the model unless a rule file protects the column.
- **One GPU job at a time.** The deployed app runs jobs in a queue. About 0.23 s per candidate cell, so a table with 500 candidates takes about 2 to 4 minutes.
- **English, Latin-script tables only** were used in training and testing.

## 11. Future work

- A row-level detector, so that valid values in the wrong row reach the model.
- Rule suggestions from the data, so that more repairs can be verified without a hand-written rule file.
- Batching several users' jobs on one model to shorten the wait.

## 12. Conclusion

ContextGuard is now a working app: a user uploads a table, sees which cells are wrong and why, and decides what is applied. On the unseen tables it is the best of the four methods on Soccer and Billionaire, with precision above 0.93, and close to the best on German. It is weak on errors that are valid values in the wrong row, and on very clean tables. The deployed app handles the second risk: safe mode is the default, and the table checks stop automatic repair on both tables where it failed. The Credit study shows that cleaning helps a downstream model only when errors are frequent.

---

## Appendix A. Scripts and tables

| Result | Script | Table |
|---|---|---|
| Unseen tables, final pipeline | `scripts/run_m5_final.sh`, `scripts/score_m5_final_runs.py` | `m5_final_rows.csv` |
| Baselines on the same cells | `scripts/rescore_m5_baselines.py` | `m5_baselines_unseen.csv` |
| Recall by error type | `scripts/recall_by_error_type.py` | `m6_recall_by_error_type.csv` |
| Conservative mode | `scripts/conservative_mode_replay.py` | `m6_conservative_mode.csv` |
| Credit significance | `scripts/credit_significance.py` | `m6_credit_significance.csv` |
| Credit stress test and trend | `scripts/credit_stress_test.py` | `m6_credit_stress.csv`, `m6_credit_trend_bootstrap.csv` |
| Time per stage of the detector service | `scripts/benchmark_detector_stage.py` | `m6_service_timings.csv` |
| Demo results in the web app | `scripts/build_demo_results.py` | `app/web/public/demo/*.results.json` |

## Appendix B. Job API endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | API, detector stage and model status |
| `GET /me` | the signed-in person and the upload limit |
| `POST /jobs` | upload a table (and optional rule file) with a mode; returns a job id |
| `GET /jobs` | the person's jobs |
| `GET /jobs/{id}` | status, stage, live counts, timings, summary |
| `GET /jobs/{id}/cells?state=&page=` | flagged cells, paged, by state |
| `POST /jobs/{id}/decisions` | accept or reject cells, or accept with the user's own value |
| `GET /jobs/{id}/summary` | counts, table checks, flagged cells per column |
| `GET /jobs/{id}/download?file=` | cleaned table, change log or review list (CSV) |

---

## AI usage disclosure

Follows the course's "Policy on Fair and Responsible use of AI & LLMs".

### 1. AI tools used

**Tool name:** Claude (Anthropic)

**Purpose of use:**

- **Documentation formatting.** Claude turned our own Markdown files into the submitted formats: the report Markdown (`Milestone6_Report.md`) into the report PDF, and the slide text into the PowerPoint deck and its PDF copy.
- **Web front end.** Claude built the web front end in `app/web` (layout, styles, animations and the client for our job API) from our design brief. After the first version, about 20 follow-up conversations fixed issues we found while testing (for example the stage progress bar, per-tab counts on the results page, and keeping a user's typed value). Claude was used only for the front end. It did not write the deployment, the model, the training or evaluation code, or the version control.
- Other use was minor (small debugging and wording suggestions).

**Shared chat link / conversation file:** No public share link is available; the conversation logs can be provided on request.

**Contribution and validation:** The design of the app, its pages and its behaviour were decided by us, and the content of the report and the slides is our own. We tested the front end against our job API in every mode, compared every number shown in the app with the run files, and checked every PDF page and slide against the Markdown source.

### 2. Significant prompts and responses

**1. Web front end**

<div class="prompt">
<div class="prompt-label">Prompt</div>
<p><b>Build the web front end for ContextGuard</b>, our system that finds wrong cells in a table and proposes repairs.</p>
<p><b>Stack.</b> Vite with plain JavaScript and no framework, deployed as a static site on Vercel. All calls to the backend go through one client file that follows our job API contract (<code>API.md</code>). When no API address is set, the app replays the stored results of our three demo tables, so it works without a backend.</p>
<p><b>Pages.</b></p>
<ol>
<li><b>Home</b>: the name, one line on what it does, and a "Clean a table" button.</li>
<li><b>How it works</b>: the three repair states (verified, not verified, needs review) with one example each, and where the system holds up and where it does not.</li>
<li><b>Upload</b>: drop a CSV, Excel, JSON or Parquet file or pick a demo table, attach an optional rule file, and choose a mode: safe mode (default), verified only or automatic.</li>
<li><b>Run</b>: the six stages (read, detect, context, model, gate, validate), each with its own animation, progress, an ETA, and live counts.</li>
<li><b>Results</b>: four headline counts, the table checks, flagged cells per column, time per stage, and the list of flagged cells by state. Each cell opens a detail panel with its evidence and accept and reject buttons. Then the three downloads.</li>
<li><b>My jobs</b>: earlier runs, to reopen.</li>
</ol>
<p><b>Look.</b> Dark moss background, the table drawn as a field of dots with the wrong cells in amber, Geist Light headings with mono labels, quiet motion. Readable contrast, keyboard access, and a layout that works on a laptop screen.</p>
<p><b>Rules.</b> Show only numbers that come from our runs; never invent results. Plain words in every label and message.</p>
</div>

- *Response used:* the first version of `app/web`, then fixes over about 20 follow-up conversations.
- *Action taken:* we ran every page against the job API in all three modes, compared the counts with the job files and the downloads with the decisions, and changed the design where it did not match our brief.

**2. Report PDF**

- *Prompt:* "Use this Markdown file and make the report PDF from it."
- *Response used:* a formatted PDF of `Milestone6_Report.md`.
- *Action taken:* we checked the PDF page by page against the Markdown.

**3. Slide deck**

- *Prompt:* "Use this slide text and make the deck. Keep our style."
- *Response used:* a deck built from our slide text, in our original style.
- *Action taken:* we checked each slide against the slide text.

### 3. Team accountability declaration

We confirm that:

- All AI-generated content used in the project has been reviewed and validated by the team.
- Project decisions, experimental results and conclusions are supported by the team's own reasoning and evidence.
- Every team member understands their contributions and can explain and defend their work independently.

Each member confirms this declaration with the report sign-off below.

---

## Team sign-off

We confirm that we have read the final version of this report, that the sections we own are accurate, that every number in them comes from a script in the repository, and that the report is ready for submission.

| Name | GitHub | Sections owned | Review date | Confirmation |
|---|---|---|---|---|
| Sidhaarth Shree | SidhaarthShree07 | 1 to 6, 9 to 12, appendices | 10 Dec 2026 | Confirmed |
| Jashan | jashantiwari044 | 8 (Credit), upload checks, demo tables, user guide, data card | 10 Dec 2026 | Confirmed |
| Sahilpreet | 23f3000115 | 7 (conservative mode), detector service | 10 Dec 2026 | Confirmed |
| Aaradhya | adhi1911 | 6.1 (recall by error type), model endpoint | 10 Dec 2026 | Confirmed |

Each name is entered with a date after that member confirmed in writing.
