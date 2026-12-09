# ContextGuard job API

The server side of the M6 app. The web front end (`app/web`) uploads a table here, follows the job while it runs and reviews the results. The endpoints and every field are in [`app/web/API.md`](../web/API.md).

## Run it

From the repository root:

```bash
pip install -r requirements.txt -r app/api/requirements.txt
CG_ALLOWED_ORIGINS=http://localhost:5173 uvicorn app.api.main:app --port 8000
```

Then start the front end with `VITE_API_URL=http://localhost:8000` (see `app/web/README.md`). Interactive docs of the endpoints: http://localhost:8000/docs.

All settings are environment variables (`settings.py`): the model address and token, which stages to use, where jobs are kept, the upload limit, the allowed front-end addresses, how long jobs are kept. None of them belong in the repository.

## Access codes

Without codes the API is open, which is fine on your own machine. For anything reachable from the internet, give each person a code:

```bash
python app/api/make_code.py Asha      # prints the code (send it to Asha privately) and a line for the access file
```

Put the lines in a file outside the repository and start the API with `CG_ACCESS_FILE=<that file>`. The server keeps only the SHA-256 hash of each code. To revoke a code, delete its line and restart. Each person sees only their own jobs and may have `CG_MAX_ACTIVE` (2) jobs waiting or running at a time.

## Long jobs

The upload returns at once; the job runs in the background and survives the browser tab being closed. `GET /jobs/{id}` reports `queue_position` and `eta_seconds`, and the front end keeps a link to each job (`#/job/<id>`) and a "My jobs" page, so people can leave and come back. To try the long-job screens without the GPU, start the stand-in with `CG_STANDIN_SEC_PER_CALL=0.25` (about the real model's speed).

## How a job runs

One worker runs the jobs one after another, because they share one GPU model.

| Status | What happens | Who provides it |
|---|---|---|
| `queued` | the upload is read into a table (every value as text) | `uploads.py`, then Jashan's checks |
| `detecting` | detectors and context: candidate cells and one prompt each | Sahilpreet: `prepare` |
| `model` | the prompts go to the model endpoint in batches; progress is reported per batch | Aaradhya: `POST /predict` |
| `gate` | gate, validator and table checks: the flagged cells and their states | Sahilpreet: `finish` |
| `done` / `failed` | results stored; a failure carries a plain message for the user | |

Jobs and uploaded files are deleted after `CG_JOB_TTL_HOURS` (24 by default). A job that was running when the server stopped is marked failed.

## Plugging in the three parts

Until a part is connected, `CG_STAGES=auto` (the default) uses a **stand-in** (`standin.py`): simple rules instead of the detectors and the model. Its results are marked `standin` in every response and the front end shows "Stand-in stages". They are only for building and testing; never report them.

**Detector stage (Sahilpreet).** Add `src/service/detector_stage.py` with:

```python
def prepare(df, table_name, rules_path=None):
    """Detectors (final M5 flags) and context. Returns a list of
    {"id": str, "row": int, "column": str, "prompt": str},
    or {"candidates": [...], "timings": {"detect": s, "context": s}}."""

def finish(df, candidates, answers, mode, rules_path=None):
    """Gate, validator and table checks. answers: {candidate id: model answer}.
    Returns {"cells": [{"row", "column", "new_value", "state", "p_error",
             "p_repair_min", "evidence", "decision"?}],
             "checks": {"passed", "error_rate", "d2_fire_rate", "d2_column", "repairs_in_column"},
             "warnings": [...], "timings": {"gate": s, "validate": s}}"""
```

`df` holds the uploaded table with every value as text. `rules_path` is the rule file the user uploaded (format of `configs/validation/*.yaml`) or None; leave the argument out if you do not need it. `state` is `verified`, `not_verified` or `needs_review`. If `decision` is left out, the API sets it from the mode: `applied` for repairs the mode applies on its own, `pending` otherwise.

**Model endpoint (Aaradhya).** Set `CG_MODEL_URL` and `CG_MODEL_TOKEN`. The API calls `POST {CG_MODEL_URL}/predict` with `{"prompts": [{"id", "prompt"}]}` and the header `Authorization: Bearer <token>`, `CG_MODEL_BATCH` prompts at a time. It expects one answer per prompt with the fields `src/llm/infer.py` writes: `id, raw_text, is_error, error_type, evidence, repair, p_error, p_repair_min`. `GET {CG_MODEL_URL}/health` is shown in the API's own `/health`.

**Other formats (Sidhaarth).** `convert.py` turns Excel (`.xlsx`, `.xls`), ODS, JSON, JSON Lines and Parquet uploads into CSV text before the upload checks run, and adds a note to the job's warnings; with several Excel sheets the first one with data is used. The readers are in `requirements.txt`; if one is missing the user gets a message to save the file as CSV.

**Upload checks (Jashan).** Add `src/service/upload_checks.py` with `read_table(data: bytes, filename: str, max_bytes: int) -> DataFrame` that reads every value as text and raises `ValueError` with a message for the user. Until then `uploads.py` does the basic checks: CSV only, size, encoding, delimiter, at least two columns and one row, unique column names.

`tests/test_job_api.py` plugs a fake detector module and a fake model endpoint into the real path, so each part can be checked against the API before the parts are joined.

## Running it for the demo

Run the API on the machine with the model endpoint, behind HTTPS (the front end on Vercel can only call an HTTPS address), with `CG_STAGES=real` so a missing part shows as an error instead of stand-in results, and with `CG_ALLOWED_ORIGINS` set to the Vercel address. Keep it running with the process manager of that machine so it restarts if it stops.

On a cloud GPU VM the whole thing is two commands. `scripts/setup_vm.sh` (Aaradhya) sets up the model endpoint, then

```bash
bash scripts/setup_api_vm.sh https://<your front end address>
```

installs the job API's packages, makes one access code (printed once, only its hash is stored), starts the API as a systemd service on 127.0.0.1 and puts a Cloudflare quick tunnel in front of it for HTTPS. The script prints the HTTPS address to set as `VITE_API_URL` on Vercel. A quick tunnel's address changes when the tunnel service restarts, so after a restart read the new one (the command is printed at the end) and update Vercel; for a fixed address use a named tunnel or a reverse proxy with your own domain. Check it from any machine:

```bash
curl https://<tunnel address>/health                      # {"status": "ok", "stages": "real", "model": {"status": "ok", ...}}
curl -X POST https://<tunnel address>/jobs -H "X-Access-Code: <code>" -F file=@soccer_demo.csv -F mode=review
```
