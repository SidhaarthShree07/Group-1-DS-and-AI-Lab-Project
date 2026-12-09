"""Calls the model endpoint (Aaradhya's service, M6 plan Section 4): POST /predict and GET /health.

Author: Sidhaarth Shree

Request:  {"prompts": [{"id": "...", "prompt": "..."}]}  with header  Authorization: Bearer <CG_MODEL_TOKEN>
Response: {"answers": [{"id": "...", "raw_text": "...", "is_error": true, "error_type": "...", "evidence": "...",
                        "repair": "...", "p_error": 0.97, "p_repair_min": 0.99}]}
(a plain list, or a dict keyed by id, is accepted too). The answer fields are the ones src/llm/infer.py writes.

Optional live progress: the request also carries "progress_key" (a random hex string). An endpoint that supports it
answers GET /progress/<progress_key> with {"phase": "...", "done": n, "total": n} while the call runs, and the job
then shows progress inside a batch. It may add "answered", "flagged" and "strong" (cells answered so far, how many of
them have P(error) >= 0.5, and how many also clear the repair thresholds 0.8 / 0.9) for live counts. An endpoint without it answers 404 and the job shows progress per batch only.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional


class ModelUnavailable(RuntimeError):
    """The model endpoint could not be reached or answered with an error."""


class TimeLimit(ModelUnavailable):
    """The job reached its time limit (CG_JOB_MAX_S)."""

    def __init__(self, limit_s: float):
        super().__init__(f"The job took longer than the {limit_s / 60:.0f}-minute limit and was stopped. "
                         "Try a smaller table, or split it into parts.")


def _call(url: str, token: str, body: Optional[dict], timeout: float) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET")
    req.add_header("Accept", "application/json")
    if body is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ModelUnavailable(f"The model service answered with an error ({e.code}).") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ModelUnavailable("The model service is not reachable right now. Try again in a few minutes.") from e
    except json.JSONDecodeError as e:
        raise ModelUnavailable("The model service sent an answer that is not JSON.") from e


class ModelClient:
    def __init__(self, url: str, token: str, batch: int = 32, timeout: float = 600):
        if not url:
            raise ModelUnavailable("No model service is configured (CG_MODEL_URL is empty).")
        self.url, self.token, self.batch, self.timeout = url, token, max(1, batch), timeout
        self.deadline: Optional[float] = None   # absolute time.time() after which no new call starts
        self.limit_s: float = 0.0

    def health(self) -> dict:
        return _call(f"{self.url}/health", self.token, None, 10)

    def predict(self, prompts: List[dict], progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, dict]:
        """Answers keyed by prompt id. Calls `progress(done, total)` after every batch."""
        out: Dict[str, dict] = {}
        for start in range(0, len(prompts), self.batch):
            chunk = prompts[start:start + self.batch]
            timeout = self.timeout
            if self.deadline is not None:
                left = self.deadline - time.time()
                if left <= 0:
                    raise TimeLimit(self.limit_s)
                timeout = min(timeout, left)
            try:
                res = self._call_with_progress(chunk, timeout, start, len(prompts), progress, out)
            except ModelUnavailable:
                if self.deadline is not None and time.time() >= self.deadline:
                    raise TimeLimit(self.limit_s)
                raise
            answers = res.get("answers", res) if isinstance(res, dict) else res
            if isinstance(answers, dict):
                answers = [{"id": k, **v} for k, v in answers.items()]
            for a in answers:
                out[str(a["id"])] = a
            missing = [p["id"] for p in chunk if str(p["id"]) not in out]
            if missing:
                raise ModelUnavailable(f"The model service returned no answer for {len(missing)} cells.")
            if progress:
                progress(min(start + len(chunk), len(prompts)), len(prompts))
        return out

    def _call_with_progress(self, chunk: List[dict], timeout: float, start: int, total: int,
                            progress: Optional[Callable[..., None]], earlier: Dict[str, dict]) -> dict:
        """POST one batch; while it runs, ask the endpoint how far it is and pass that on as
        progress(done, total, phase, live), live = {"answered", "flagged", "strong"} over all answers so far, or None."""
        base = {"answered": len(earlier),
                "flagged": sum(1 for a in earlier.values() if a.get("is_error") and (a.get("p_error") or 0) >= 0.5),
                "strong": sum(1 for a in earlier.values() if a.get("is_error") and (a.get("p_error") or 0) >= 0.8
                              and (a.get("p_repair_min") or 0) >= 0.9)}
        key = secrets.token_hex(16)
        box: Dict[str, object] = {}

        def run() -> None:
            try:
                box["res"] = _call(f"{self.url}/predict", self.token, {"prompts": chunk, "progress_key": key}, timeout)
            except BaseException as e:  # handed to the caller below
                box["err"] = e

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        polling = progress is not None
        while worker.is_alive():
            worker.join(POLL_S)
            if not polling or not worker.is_alive():
                continue
            try:
                p = _call(f"{self.url}/progress/{key}", self.token, None, 10)
                done, phase = int(p["done"]), str(p.get("phase") or "")[:60]
                live = ({k: base[k] + max(0, int(p[k])) for k in ("answered", "flagged", "strong")}
                        if all(k in p for k in ("answered", "flagged", "strong")) else None)
            except Exception:  # no progress endpoint, or a bad answer: fall back to per-batch progress
                polling = False
                continue
            progress(start + max(0, min(done, len(chunk))), total, phase, live)
        if "err" in box:
            raise box["err"]  # type: ignore[misc]
        return box["res"]  # type: ignore[return-value]


POLL_S = 3.0
