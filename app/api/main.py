"""ContextGuard job API (M6): the web front end uploads a table here, follows the job and reviews the results.

Author: Sidhaarth Shree

Endpoints (contract: app/web/API.md):
  POST /jobs                       upload a CSV (+ mode, optional table_name, optional rules file) -> job_id
  GET  /jobs/{id}                  status, progress, counts, stage times, examples
  GET  /jobs/{id}/cells            flagged cells, one page at a time, optional state filter
  POST /jobs/{id}/decisions        accept, reject or undo repairs
  GET  /jobs/{id}/summary          totals, per-column counts, table checks
  GET  /jobs/{id}/download         file=cleaned | changes | review
  GET  /health                     is the API up, which stages it uses, can it reach the model
  GET  /me                         who the access code belongs to
  GET  /jobs                       the caller's jobs, newest first

Access: with access codes configured (settings.py), every request except /health needs the header X-Access-Code,
and a job is visible only to the person who started it. Codes are checked against slow hashes and wrong codes are
rate limited (auth.py); the interactive /docs page is switched off when codes are set.

Run:  uvicorn app.api.main:app --host 127.0.0.1 --port 8000   (from the repository root; settings in settings.py)
Put it behind HTTPS (a tunnel or a reverse proxy) before anyone outside the machine uses it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root, so `src.` imports work
from app.api.auth import Gate, TooManyAttempts  # noqa: E402
from app.api.jobs import JobNotFound, JobNotReady, JobStore, TooManyJobs  # noqa: E402
from app.api.model_client import ModelClient, ModelUnavailable  # noqa: E402
from app.api.settings import Settings  # noqa: E402
from app.api.stages import StageUnavailable, load as load_stages  # noqa: E402
from app.api.uploads import UploadError  # noqa: E402


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an unknown field is an error, never silently dropped
    row: int
    column: str
    decision: str
    value: Optional[str] = Field(None, max_length=2000)  # the user's own fix, only with "accepted"


class Decisions(BaseModel):
    decisions: List[Decision]


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    s = settings or Settings()
    store = JobStore(s)
    gate = Gate(s.access)
    docs = {} if not s.access else {"docs_url": None, "openapi_url": None}
    app = FastAPI(title="ContextGuard job API", version="0.6.0", redoc_url=None, **docs)
    app.state.store, app.state.settings = store, s

    @app.middleware("http")
    async def _headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        if not request.url.path.startswith("/docs"):
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        return response
    if s.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=s.allowed_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-Access-Code", "ngrok-skip-browser-warning"], expose_headers=["Content-Disposition"])

    def user(request: Request, x_access_code: Optional[str] = Header(None)) -> str:
        """The person behind the access code. With no codes configured the API is open and everyone is 'local'."""
        if not s.access:
            return "local"
        if not x_access_code:
            raise ApiError(401, "Enter your access code to use ContextGuard.")
        # behind a tunnel (ngrok or Cloudflare) every request comes from 127.0.0.1. The tunnel appends the visitor's
        # address to X-Forwarded-For, so the LAST entry is the one the tunnel wrote; anything a visitor puts in front
        # of it, or in other headers, is ignored, so a visitor cannot pick a fresh address to dodge the lockout
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        client = forwarded or (request.client.host if request.client else "?")
        try:
            name = gate.check(x_access_code, client)
        except TooManyAttempts:
            raise ApiError(429, "Too many wrong access codes. Wait 15 minutes, then try again.")
        if name is None:
            raise ApiError(401, "This access code is not valid. Check it, or ask the team for a new one.")
        return name

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return JSONResponse({"error": e.message}, status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, e: RequestValidationError):
        return JSONResponse({"error": "The request is missing a field or has a wrong value."}, status_code=400)

    def job_or_404(job_id: str, owner: str) -> dict:
        try:
            return store.get(job_id, owner)
        except JobNotFound:
            raise ApiError(404, "This job does not exist or has expired. Upload the table again.")

    def done_or_409(owner: str, fn, *args):
        try:
            store.get(args[0], owner)
            return fn(*args)
        except JobNotFound:
            raise ApiError(404, "This job does not exist or has expired. Upload the table again.")
        except JobNotReady as e:
            raise ApiError(409, f"The job is not finished yet (status: {e}). Wait for it to finish, then try again.")

    @app.get("/health")
    def health():
        out = {"status": "ok"}
        try:
            st = load_stages(s)
            out.update(stages=st.kind, note=st.note or None)
        except StageUnavailable as e:
            out.update(status="degraded", stages="unavailable", note=str(e))
        if s.model_url:
            try:
                out["model"] = ModelClient(s.model_url, s.model_token).health()
            except ModelUnavailable as e:
                out.update(status="degraded", model={"status": "down", "note": str(e)})
        return out

    @app.get("/me")
    def me(who: str = Depends(user)):
        return {"name": who, "open": not s.access, "max_upload_mb": s.max_upload_mb}

    @app.get("/jobs")
    def my_jobs(who: str = Depends(user)):
        return {"jobs": store.list(who)}

    @app.post("/jobs")
    async def create_job(file: UploadFile = File(...), mode: str = Form("review"), table_name: Optional[str] = Form(None),
                         rules: Optional[UploadFile] = File(None), who: str = Depends(user)):
        data = await file.read(s.max_upload_bytes + 1)
        if len(data) > s.max_upload_bytes:
            raise ApiError(400, f"Upload failed. {file.filename} is over {s.max_upload_mb:g} MB.")
        rules_data = await rules.read(1024 * 1024 + 1) if rules is not None else None
        if rules_data is not None and len(rules_data) > 1024 * 1024:
            raise ApiError(400, "The rule file is over 1 MB.")
        if s.stages == "real":
            try:
                load_stages(s)
            except StageUnavailable as e:
                raise ApiError(503, f"Cleaning is not available right now: {e}.")
        try:
            job_id = store.create(data, file.filename or "table.csv", mode, table_name, rules_data,
                                  rules.filename if rules is not None else None, owner=who)
        except TooManyJobs as e:
            raise ApiError(429, str(e))
        except UploadError as e:
            raise ApiError(400, str(e))
        except ValueError as e:
            raise ApiError(400, str(e))
        return {"job_id": job_id}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str, who: str = Depends(user)):
        return store.public(job_or_404(job_id, who))

    @app.get("/jobs/{job_id}/cells")
    def get_cells(job_id: str, state: str = "", page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=500),
                  who: str = Depends(user)):
        job = job_or_404(job_id, who)
        if job["status"] != "done":
            return {"cells": [], "total": 0, "page": page, "page_size": page_size}
        cells = store.cells(job_id)
        if state:
            cells = [c for c in cells if c["state"] == state]
        start = (page - 1) * page_size
        return {"cells": cells[start:start + page_size], "total": len(cells), "page": page, "page_size": page_size}

    @app.post("/jobs/{job_id}/decisions")
    def post_decisions(job_id: str, body: Decisions, who: str = Depends(user)):
        try:
            saved = done_or_409(who, store.decide, job_id, [d.model_dump() for d in body.decisions])
        except ValueError as e:
            raise ApiError(400, str(e))
        return {"saved": saved}

    @app.get("/jobs/{job_id}/summary")
    def get_summary(job_id: str, who: str = Depends(user)):
        return done_or_409(who, store.summary, job_id)

    @app.get("/jobs/{job_id}/download")
    def download(job_id: str, file: str = "cleaned", who: str = Depends(user)):
        try:
            data, name = done_or_409(who, store.download, job_id, file)
        except ValueError as e:
            raise ApiError(400, str(e))
        return Response(data, media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    return app


app = create_app()
