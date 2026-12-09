# Overview

Milestone 6 documentation, part A. Author: Sidhaarth Shree.

The other parts: [technical documentation](technical_doc.md) · [user guide](USER_GUIDE.md) · [API documentation](api_doc.md) · [licences](licenses.md) · [data card](DATA_CARD.md) · [model card](model_card.md).

## Purpose

A table can hold a value that looks fine on its own and is still wrong given the rest of its row. Rule systems need constraints written for every dataset, statistical detectors flag rare values (which are often correct) and miss wrong values that look ordinary, and learning-based cleaners need labelled rows for every new table.

ContextGuard finds wrong cells in a CSV, names the error type (missing value, pattern, rule violation, outlier), proposes a repair with a confidence, and labels every repair by how it was checked. It needs no labels from the table being cleaned and uses a small model that runs on our own hardware. The goal of Milestone 6 is to turn the research pipeline into something a person can use: a web app and a job API, with the documentation to run, reproduce and extend it.

## Architecture

![Deployed architecture: user, web app, job API, prepare, model endpoint, finish](figures/m6/architecture_app.svg)

Data flow of one job:

1. The browser uploads a table (CSV, Excel, JSON or Parquet; anything but CSV is converted to CSV first) and optionally a rule file, with a repair mode. The job API checks the file and queues the job.
2. **prepare** (`src/service/detector_stage.py`) runs the cheap detectors and builds one prompt per candidate cell from the dirty table only.
3. The job API sends the prompts to the **model endpoint** in batches and collects the answers (decision, error type, evidence, repair, P(error), weakest repair token).
4. **finish** applies the gate (flag at P(error) ≥ 0.5, repair at ≥ 0.8 with repair confidence ≥ 0.9), the independent validator, and the label-free table checks. Each flagged cell gets a state: *verified*, *not verified* or *needs review*.
5. The browser polls the job, shows the cells with their evidence, records the user's accept and reject decisions, and downloads the cleaned file, the change log and the review list.

The model pipeline itself (stages 1 to 4b) is described in the [README](../README.md#architecture) and in the Milestone 3 to 5 reports.

## Deployed components

| Component | What it is | Where it runs |
|---|---|---|
| Web app | Static Vite site (`app/web`). Without a job API address it replays stored results for three demo tables and shows "Demo data" in the top bar. | Vercel |
| Job API | FastAPI service (`app/api`): uploads, one worker with a queue, access codes, results, downloads. Endpoints in [api_doc.md](api_doc.md). | The machine that serves the model, behind HTTPS |
| Model endpoint | The final model behind `POST /predict` and `GET /health`, bearer-token protected. | A GPU machine (about 18 GiB of GPU memory) |
| Model weights | Published on [Hugging Face](https://huggingface.co/Shree-007/contextguard-gemma-4-e4b-blend) under CC BY-NC 4.0. | Hugging Face Hub |

Addresses and tokens are set through environment variables and are never stored in the repository. Because the model needs a GPU that is not always on, the web app can also run without any server: the three demo tables replay what the final pipeline found on them, clearly labelled as stored results.

## Where to start

| You want to | Read |
|---|---|
| Try the app | [user guide](USER_GUIDE.md); Quick Start in the [README](../README.md#quick-start) |
| Reproduce a result | [technical documentation, section 10](technical_doc.md#10-reproducibility-checklist) |
| Call the API | [api_doc.md](api_doc.md) |
| Check what may be reused | [licenses.md](licenses.md) |
| Know the limits | [technical documentation, section 11](technical_doc.md#11-known-limitations-and-maintenance) |
