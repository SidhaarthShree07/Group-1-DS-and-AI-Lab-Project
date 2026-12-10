# Running the ContextGuard model endpoint

The final model (Gemma 4 E4B-it with the ContextGuard fine-tune, merged, bfloat16) runs behind a small HTTP service,
`src/service/model_server.py`. The job API on the same machine sends it the prompts of the candidate cells and gets the
answers back. The browser never calls it. This page says how to start it; it holds no server names, addresses or tokens.

## Requirements

- A GPU with about 17 GiB free (the process is capped at `CG_MEMORY_FRACTION` of the card, default 0.45, which is about 22 GiB on a 48 GiB card). The model needs about 16.3 GiB, so on a 24 GB card set `CG_MEMORY_FRACTION=0.9` (0.45 is only about 10.8 GiB there; this has not been tested on a 24 GB card).
- Python 3.12 with `torch 2.14.1`, `transformers 5.20.1`, `accelerate 1.15.0`, `fastapi`, `uvicorn` and the packages of
  `requirements.txt`. Gemma 4 needs this `transformers` version; older ones do not load it.
- The model, public on Hugging Face (about 15 GB):

  ```bash
  hf download Shree-007/contextguard-gemma-4-e4b-blend --local-dir <model folder>
  ```

## On a cloud GPU VM (one command)

A VM with an NVIDIA GPU of at least 24 GB (L4, A10G or similar), Ubuntu 22.04/24.04 with the NVIDIA driver, and about
60 GB of disk. Copy `scripts/setup_vm.sh` to it and run `bash setup_vm.sh`. It installs the pinned environment,
downloads the model, writes a private env file with a new token and starts the service with systemd (starts at boot,
restarts if it stops). Logs: `journalctl -u contextguard-model -f`. The sections below are for running it by hand.

## Settings

Put them in an env file outside the repository, readable only by you (`chmod 600`):

```bash
CG_PYTHON=<python of the environment above>
CG_MODEL_PATH=<model folder>
CG_API_TOKEN=<long random token, e.g. from: python -c "import secrets; print(secrets.token_urlsafe(32))">
CG_PORT=<free local port>
CUDA_VISIBLE_DEVICES=<GPU index with enough free memory>
CG_LOG=<log file>
```

Optional: `CG_MEMORY_FRACTION` (default 0.45), `CG_BATCH_SIZE` (default 12, as in the M5 runs), `CG_MAX_PROMPTS`
(default 256 per request), `CG_MODEL_NAME` (name shown by `/health`).

## Start, and restart automatically

```bash
nohup bash scripts/run_model_server.sh <env file> > /dev/null 2>&1 &
```

The script restarts the service whenever it stops, with a growing wait (up to 5 minutes) if it keeps failing at start.
To start it again after a reboot, add to your crontab (`crontab -e`):

```
@reboot cd <repo> && bash scripts/run_model_server.sh <env file> > /dev/null 2>&1
```

Loading the weights takes one to two minutes; `/health` says `loading` until then.

## API

| Endpoint | Sends | Gets back |
|---|---|---|
| `GET /health` | | `{"status": "ok" \| "loading" \| "failed", "model": "<name>", "queue": <requests waiting>}` |
| `POST /predict` | `{"prompts": [{"id": "215:stadium", "prompt": "..."}]}` and the header `Authorization: Bearer <token>` | `{"answers": [{"id", "raw_text", "is_error", "error_type", "evidence", "repair", "p_error", "p_repair_min"}]}`, one per prompt, same ids and order |

`p_repair_min` is `null` when there is no repair. The answers are made by `Generator.answer()` and `to_prediction()` of
`src/llm/infer.py` (greedy decoding, answer forced to start with `{"is_error":`), so they equal the M5 runs.
Errors: `401` wrong or missing token, `400` bad body, `413` too many or too long prompts, `503` model not loaded, `500`
failure while answering; the body is `{"error": "<plain message>"}`. Requests are answered one at a time on the GPU;
`queue` counts those waiting.

## Checks

```bash
curl -s http://127.0.0.1:<port>/health
curl -s -X POST http://127.0.0.1:<port>/predict -H "Authorization: Bearer $CG_API_TOKEN" \
     -H "Content-Type: application/json" -d '{"prompts": [{"id": "t1", "prompt": "<a prompt>"}]}'
python -m pytest -q tests/test_m6_model_server.py      # the API contract, with a stand-in model (no GPU)
```

`scripts/check_model_server.py` sends real prompts of a finished run and compares the answers with the stored ones, and
can watch `/health` over a period (the 24-hour uptime test).

Replay on Soccer (64 cells, prompts rebuilt by the job API's detector stage): the 2,222 candidate cells are the same
as in the M5 run, the median difference in P(error) is below 0.000001, and 63 of 64 decisions and 62 of 64 repairs are
the same. The model runs in bfloat16, and its numbers depend slightly on which prompts share a batch; the one changed
decision had P(error) 0.500 in the M5 run and 0.469 here. About 0.47 s per prompt on a GPU shared with other jobs.
