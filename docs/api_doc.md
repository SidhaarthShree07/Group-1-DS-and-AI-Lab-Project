# API documentation

Milestone 6 documentation, part D. Author: Sidhaarth Shree.

Two HTTP services make up the deployed system: the **job API** (what the web app and any client calls) and the **model endpoint** (what the job API calls). The complete field-level contract of the job API is in [`app/web/API.md`](../app/web/API.md); this page gives the short version with requests you can run.

## Base URLs

| Service | Base URL |
|---|---|
| Job API | `https://<job API address>` (set as `VITE_API_URL` in the front end). Locally: `http://localhost:8000`, with interactive docs at `/docs`. |
| Model endpoint | `https://<model endpoint address>` (set as `CG_MODEL_URL` in the job API) |

The real addresses are not published in this repository; the person running the demo shares them. Both are called over HTTPS in the deployed setup.

## Job API

**Authentication.** When the server has access codes, every request except `GET /health` carries `X-Access-Code: <code>`. A missing or wrong code gets 401. Each person sees only their own jobs. Without codes the API is open (own machine only).

| Method and path | Purpose |
|---|---|
| `GET /health` | Health check: `{"status": "ok" \| "degraded", "stages": "real" \| "standin" \| "unavailable", "note", "model": {...}}` |
| `GET /me` | `{"name", "open", "max_upload_mb"}` |
| `POST /jobs` | Upload a table and start a job. `file` is a CSV, or a TSV, Excel (`.xlsx`, `.xls`), ODS, JSON, JSON Lines or Parquet file, which the server converts to CSV first (an Excel file with several sheets uses the first sheet that has data; the job's `warnings` say so). Form fields: `file`, `mode` (`review` \| `verified` \| `automatic`), optional `table_name`, optional `rules` (rule file). Returns `{"job_id"}`. |
| `GET /jobs` | The caller's jobs, newest first |
| `GET /jobs/{id}` | Status, progress, live counts, timings, queue position and time estimate |
| `GET /jobs/{id}/cells?state=&page=&page_size=` | The flagged cells with old value, proposed value, state, confidence, evidence, decision |
| `POST /jobs/{id}/decisions` | Body `{"decisions": [{"row", "column", "decision", "value"?}]}`; `decision` is `accepted`, `rejected` or `pending`; an accepted decision may carry the user's own `value` |
| `GET /jobs/{id}/summary` | Counts per state, per column, stage seconds, table checks |
| `GET /jobs/{id}/download?file=cleaned\|changes\|review` | CSV download |

### Example requests

```bash
API=http://localhost:8000
CODE=<your access code>        # omit the header when the API is open

curl "$API/health"

curl -X POST "$API/jobs" -H "X-Access-Code: $CODE" \
     -F file=@soccer_demo.csv -F mode=review -F table_name=soccer_demo
# {"job_id": "a1b2c3"}

curl "$API/jobs/a1b2c3" -H "X-Access-Code: $CODE"            # poll until "status": "done"

curl "$API/jobs/a1b2c3/cells?state=verified&page=1&page_size=50" -H "X-Access-Code: $CODE"

curl -X POST "$API/jobs/a1b2c3/decisions" -H "X-Access-Code: $CODE" -H "Content-Type: application/json" \
     -d '{"decisions": [{"row": 215, "column": "stadium", "decision": "accepted"}]}'
# {"saved": 1}

curl -OJ "$API/jobs/a1b2c3/download?file=cleaned" -H "X-Access-Code: $CODE"
```

### Response format

`GET /jobs/{id}`

| Key | Meaning |
|---|---|
| `status` | `queued`, `detecting`, `model`, `gate`, `done`, `failed` |
| `progress` | 0 to 1 |
| `counts` | `rows`, `cells_checked`, `candidates`, `flagged`, `proposed`, `held`, `verified` |
| `stage_seconds` | seconds per stage (`read`, `detect`, `context`, `model`, `gate`, `validate`); missing keys are fine |
| `queue_position`, `eta_seconds` | jobs ahead (0 while running) and estimated seconds to finish; null when done |
| `error` | plain message when `status` is `failed` |
| `stages` | `real`, or `standin` when the detector stage or model is not connected (never report stand-in results) |

`GET /jobs/{id}/cells`: each cell has `row`, `column`, `old_value`, `new_value`, `state` (`verified`, `not_verified`, `needs_review`), `p_error`, `p_repair_min`, `evidence`, `decision` (`pending`, `accepted`, `rejected`, `applied`) and `row_values`. `state` is the same in every mode; the mode only decides which repairs are `applied` on their own.

`GET /jobs/{id}/summary`: `repaired`, `verified`, `not_verified`, `needs_review`, `per_column`, `total_seconds`, and `checks` (`passed`, `error_rate`, `d2_fire_rate`, `d2_column`, `repairs_in_column`). The checks only warn. If they fail in automatic mode the summary carries `"held_by_checks": true`, only rule-confirmed repairs are applied, and the person can apply the rest from the results page.

### Errors

Every error returns an HTTP status and `{"error": "<message for a person>"}`.

| Status | When |
|---|---|
| 400 | bad file: unsupported type, empty, too large, unreadable encoding, duplicate headers |
| 401 | missing or wrong access code |
| 404 | unknown job, or someone else's job |
| 409 | decisions sent before the job finished |
| 429 | the person already has the maximum number of jobs waiting or running |
| 503 | model endpoint down |

## Model endpoint

Called by the job API, not by the browser.

| Method and path | Purpose |
|---|---|
| `GET /health` | The endpoint's own status; shown inside the job API's `/health` |
| `POST /predict` | One answer per prompt |

```bash
curl -X POST "$CG_MODEL_URL/predict" \
     -H "Authorization: Bearer $CG_MODEL_TOKEN" -H "Content-Type: application/json" \
     -d '{"prompts": [{"id": "r215:stadium", "prompt": "<prompt built by prepare>"}]}'
```

Request: `{"prompts": [{"id": str, "prompt": str}]}`, up to `CG_MODEL_BATCH` (32) prompts per call. A wrong or missing token gets 401.

Response: one answer per prompt:

| Key | Meaning |
|---|---|
| `id` | the prompt's id |
| `raw_text` | the model's raw answer |
| `is_error` | whether the model says the marked cell is wrong |
| `error_type` | missing value, pattern, rule violation or outlier |
| `evidence` | short reason from the model |
| `repair` | proposed value, or none |
| `p_error` | probability that the old value is wrong (first answer token) |
| `p_repair_min` | probability of the repair's weakest token |

## Configuration of the job API

All settings are environment variables (`CG_MODEL_URL`, `CG_MODEL_TOKEN`, `CG_STAGES`, `CG_JOBS_DIR`, `CG_MAX_UPLOAD_MB`, `CG_ALLOWED_ORIGINS`, `CG_JOB_TTL_HOURS`, `CG_MODEL_BATCH`, `CG_MODEL_TIMEOUT_S`, `CG_ACCESS_FILE`, `CG_ACCESS_CODES`, `CG_MAX_ACTIVE`, `CG_SEC_PER_CALL`). The table with defaults is in `app/api/settings.py`; setup, access codes and the demo deployment are in [`app/api/README.md`](../app/api/README.md). The browser calls the job API directly, so `CG_ALLOWED_ORIGINS` must list the front end's address.
