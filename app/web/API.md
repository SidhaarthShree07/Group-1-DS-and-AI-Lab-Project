# Job API as the web front end uses it

This is the contract from the M6 plan, written out with the exact fields the front end reads. Items marked **added** are not in the 30 Nov draft; the front end works without them, but shows less.

All responses are JSON unless stated. Errors return an HTTP status and `{"error": "<plain message>"}`; the message is shown to the user as it is, so write it for a person.

| Status | When | Front end |
|---|---|---|
| 400 | bad file: not a CSV, empty, too large | shows the message on the upload screen |
| 404 | unknown job | stops the run, asks for a new upload |
| 409 | decisions on a job that is not finished | undoes the decision, shows the message |
| 503 | model endpoint down | stops the run, shows the message |

**Access codes (added).** When the server has access codes, every request except `/health` carries the header `X-Access-Code`. A missing or wrong code gets 401; each person sees only their own jobs (someone else's job is a 404). Only SHA-256 hashes of the codes are stored on the server. Status 429 means the person already has the maximum number of jobs waiting or running.

The browser calls the job API directly, so the server must allow CORS from the front end's address (methods `GET, POST`, header `Content-Type`) and expose `Content-Disposition` on downloads.

## GET /me (added)

`{"name": "Asha", "open": false, "max_upload_mb": 20}` — `open` is true when the server has no access codes.

## GET /jobs (added)

`{"jobs": [<the GET /jobs/{id} object of each of the caller's jobs, newest first>]}` — the "My jobs" page.

## POST /jobs

Multipart form:

| Field | Type | Notes |
|---|---|---|
| `file` | file | the table: CSV, TSV, Excel (.xlsx, .xls), ODS, JSON, JSON Lines or Parquet. Anything but CSV and TSV is converted to CSV by the server (`app/api/convert.py`); the job's `warnings` say so. |
| `mode` | `review` \| `verified` \| `automatic` | |
| `table_name` | string, optional | file name without `.csv` |
| `rules` | file, optional | **added**: a rule file in the format of `configs/validation/*.yaml` |

Response: `{"job_id": "a1b2c3"}`

## GET /jobs/{job_id}

Polled every second (`VITE_POLL_MS`).

```json
{
  "job_id": "a1b2c3",
  "status": "model",
  "progress": 0.62,
  "mode": "review",
  "stage_seconds": {"read": 0.6, "detect": 4.1, "context": 2.3},
  "warnings": [],
  "counts": {"rows": 4752, "cells_checked": 33264, "candidates": 2904, "flagged": 712, "proposed": 0, "held": 0, "verified": 0},
  "examples": {
    "model": {"cell": "row 215 · stadium · \"Anfeild\"", "column": "23 values · Anfield in 37 rows", "same_row": "Liverpool · Liverpool", "is_error": "yes · p_error 0.97", "repair": "\"Anfield\"", "weakest": "0.99"},
    "gate": [{"cell": "row 215 · stadium", "p_error": 0.97, "p_repair_min": 0.99, "proposed": true}]
  },
  "error": null
}
```

- `status`: `queued`, `detecting`, `model`, `gate`, `done`, `failed`. The run screen maps them to its six stages: queued is Read; detecting is Detect and Context; model is Model; gate is Gate and Validate.
- `stage_seconds` keys: `read`, `detect`, `context`, `model`, `gate`, `validate` (**added**: the draft says only "per stage"). Missing keys are fine.
- `counts` (**added**): the live numbers under the run. Without it the counters stay at "–" until the job is done.
- `examples` (**added**): one real cell for the model stage's side panels and up to two cells for the gate gauges. Without it those panels are not shown.
- `error` (**added**): a plain message when `status` is `failed`.
- `queue_position` (**added**): jobs ahead of this one (0 while it runs; null when finished). The GPU runs one job at a time.
- `eta_seconds` (**added**): estimated seconds until this job is done, including the jobs ahead; null when finished. Before the model starts it is the number of candidates times a per-cell time, then the model's measured speed.
- `file_name`, `created` (**added**): for the "My jobs" list.
- `stages` (**added**): `real`, or `standin` while the detector stage or the model is not connected; the front end then shows "Stand-in stages". The summary carries the same flag as `standin: true`.

## GET /health (added)

`{"status": "ok" | "degraded", "stages": "real" | "standin" | "unavailable", "note": "...", "model": {...}}` — `model` is the model endpoint's own `/health` answer, or `{"status": "down"}`.

## GET /jobs/{job_id}/cells?state=&page=&page_size=

```json
{
  "cells": [{
    "row": 215, "column": "stadium", "old_value": "Anfeild", "new_value": "Anfield",
    "state": "verified", "p_error": 0.97, "p_repair_min": 0.99,
    "evidence": "Liverpool play home games at Anfield in 37 other rows.",
    "decision": "pending",
    "row_values": {"match_date": "2016-08-20", "home_team": "Liverpool", "stadium": "Anfeild"}
  }],
  "total": 1186, "page": 1, "page_size": 50
}
```

- `state`: `verified`, `not_verified`, `needs_review`.
- `decision`: `pending`, `accepted`, `rejected`, and **added** `applied` for repairs the mode applied on its own (verified only or automatic). The front end shows these as "Applied by mode" with an Undo.
- `row_values` (**added**): the rest of the row, shown under the evidence. Optional.
- `total` (**added**): needed for "Load more".

## POST /jobs/{job_id}/decisions

Body: `{"decisions": [{"row": 215, "column": "stadium", "decision": "accepted"}]}` — `decision` can also be `rejected` or `pending` (Undo). An accepted decision may carry `"value"` (up to 2000 characters): the user's own fix, used instead of the model's repair. The cell then has `user_value`; `rejected` or `pending` drops it. The change log has `new_value` (the model's), `user_value` and `final_value` (what the cleaned CSV holds).

Response: `{"saved": 1}`

## GET /jobs/{job_id}/summary

```json
{
  "job_id": "a1b2c3", "file_name": "soccer.csv", "mode": "review", "rules_file": "soccer_rules.yaml",
  "rows": 4752, "columns": 7, "cells_checked": 33264, "candidates": 2904, "flagged": 1186,
  "repaired": 941, "verified": 388, "not_verified": 553, "needs_review": 245,
  "per_column": {"stadium": 312, "city": 268},
  "stage_seconds": {"read": 0.6, "detect": 4.1, "context": 2.3, "model": 38.6, "gate": 0.4, "validate": 1.0},
  "total_seconds": 47.0,
  "checks": {"passed": true, "error_rate": 0.036, "d2_fire_rate": 0.21, "d2_column": "stadium", "repairs_in_column": 0.93}
}
```

`checks` are the label-free table checks asked for by the course team (conservative mode). `passed: false` turns the panel to a warning. In automatic mode a failed check holds the repairs back until the person chooses: only the repairs a rule confirms are applied, the summary carries `"held_by_checks": true` and a warning says so, and the results page offers "Apply the repairs that passed the gate" (it accepts them with `POST /jobs/{id}/decisions`). The checks warn; the decision stays with the user. The `state` of a cell (verified, not_verified, needs_review) is the same in every mode; the mode only decides which repairs are applied.

## GET /jobs/{job_id}/download?file=cleaned|changes|review

Returns `text/csv` with `Content-Disposition: attachment; filename="soccer_cleaned.csv"`. The cleaned file applies `accepted` and `applied` repairs only.
