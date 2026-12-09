#!/usr/bin/env python3
"""ContextGuard model endpoint (M6): the final model behind a small HTTP API, for the job API only.

Author: Aaradhya (Group 1, DSAI Lab, IIT Madras BS Degree)

The model is loaded once, in the background, and kept loaded. Answers are produced by `Generator.answer()` and
`to_prediction()` from src/llm/infer.py, so p_error and p_repair_min are exactly the values of the M5 runs (greedy
decoding, answer forced to start with {"is_error":).

  GET  /health   -> {"status": "ok" | "loading" | "failed", "model": <name>, "queue": <requests waiting>}
  POST /predict  -> body {"prompts": [{"id": "215:stadium", "prompt": "..."}]}, header Authorization: Bearer <token>
                    returns {"answers": [{"id", "raw_text", "is_error", "error_type", "evidence", "repair",
                                          "p_error", "p_repair_min"}]}, one per prompt, same ids and order.
Status codes: 401 wrong or missing token, 400 bad body, 413 too many or too long prompts, 503 model not loaded,
500 any failure while answering. The body of an error is {"error": "<plain message>"}.

Settings come from environment variables only (nothing about the server in the repository):
  CG_MODEL_PATH        folder of the merged model (required)
  CG_API_TOKEN         token the job API sends (required; the server refuses to start without one)
  CG_MODEL_NAME        name reported by /health (default: the folder name)
  CG_BATCH_SIZE        prompts per GPU batch (default 12, as in the M5 runs)
  CG_MEMORY_FRACTION   share of the GPU this process may use (default 0.45, about 22 GiB on a 48 GiB card)
  CG_MAX_PROMPTS       prompts per request (default 256)
  CG_MAX_PROMPT_CHARS  characters per prompt (default 20000)
Choose the GPU with CUDA_VISIBLE_DEVICES. Run it with:
  uvicorn src.service.model_server:app --host 127.0.0.1 --port <port>
"""
from __future__ import annotations

import hmac
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ANSWER_FIELDS = ("raw_text", "is_error", "error_type", "evidence", "repair", "p_error", "p_repair_min")


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def default_loader():
    """Load the final model with the M5 settings; returns the object whose .answer(prompts) gives the raw answers."""
    from src.llm.infer import Generator

    return Generator(os.environ["CG_MODEL_PATH"], batch_size=_env_int("CG_BATCH_SIZE", 12),
                     memory_fraction=float(os.environ.get("CG_MEMORY_FRACTION", "0.45")))


def create_app(loader: Callable[[], Any] = default_loader, token: Optional[str] = None, load_in_background: bool = True) -> FastAPI:
    token = token if token is not None else os.environ.get("CG_API_TOKEN", "")
    if not token:
        raise RuntimeError("CG_API_TOKEN is not set: the model endpoint does not run without a token")
    model_name = os.environ.get("CG_MODEL_NAME") or Path(os.environ.get("CG_MODEL_PATH", "model")).name
    max_prompts, max_chars = _env_int("CG_MAX_PROMPTS", 256), _env_int("CG_MAX_PROMPT_CHARS", 20000)
    state: Dict[str, Any] = {"status": "loading", "generator": None, "error": None, "waiting": 0}
    gpu_lock, count_lock = threading.Lock(), threading.Lock()
    app = FastAPI(title="ContextGuard model endpoint", docs_url=None, redoc_url=None, openapi_url=None)

    def load() -> None:
        try:
            t0 = time.time()
            state["generator"] = loader()
            state["status"] = "ok"
            print(f"[model_server] model loaded in {time.time() - t0:.0f} s", flush=True)
        except Exception as e:  # reported by /health; the supervisor restarts the process
            state["status"], state["error"] = "failed", f"{type(e).__name__}: {e}"
            print(f"[model_server] loading failed: {state['error']}", flush=True)

    if load_in_background:
        threading.Thread(target=load, daemon=True).start()
    else:
        load()

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    @app.get("/health")
    def health():
        return {"status": state["status"], "model": model_name, "queue": state["waiting"]}

    @app.post("/predict")
    async def predict(request: Request):
        auth = request.headers.get("authorization", "")
        sent = auth[7:] if auth.lower().startswith("bearer ") else ""
        if not sent or not hmac.compare_digest(sent.encode(), token.encode()):
            return error(401, "missing or wrong token")
        if state["status"] != "ok":
            return error(503, "the model is loading" if state["status"] == "loading" else "the model failed to load")
        try:
            body = await request.json()
            items = body["prompts"]
            ids = [str(p["id"]) for p in items]
            prompts = [p["prompt"] for p in items]
            if not all(isinstance(p, str) and p for p in prompts) or len(set(ids)) != len(ids):
                raise ValueError
        except Exception:
            return error(400, 'body must be {"prompts": [{"id": ..., "prompt": ...}]} with unique ids and non-empty prompts')
        if not prompts:
            return {"answers": []}
        if len(prompts) > max_prompts or max(map(len, prompts)) > max_chars:
            return error(413, f"at most {max_prompts} prompts of at most {max_chars} characters per request")
        return await _answer(ids, prompts)

    from starlette.concurrency import run_in_threadpool

    async def _answer(ids: List[str], prompts: List[str]):
        from src.llm.infer import to_prediction

        with count_lock:
            state["waiting"] += 1
        try:
            def run():
                with gpu_lock:  # one batch on the GPU at a time
                    return state["generator"].answer(prompts)
            raw = await run_in_threadpool(run)
            answers = []
            for i, a in zip(ids, raw):
                p = to_prediction({"id": i, "table": "", "split": "", "row": -1, "column": ""}, a)
                answers.append({"id": i, **{k: p[k] for k in ANSWER_FIELDS}})
            return {"answers": answers}
        except Exception as e:
            print(f"[model_server] predict failed: {type(e).__name__}: {e}", flush=True)
            return error(500, f"the model failed on this request ({type(e).__name__})")
        finally:
            with count_lock:
                state["waiting"] -= 1

    return app


def __getattr__(name: str):  # `uvicorn src.service.model_server:app` builds the app only when it is asked for
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
