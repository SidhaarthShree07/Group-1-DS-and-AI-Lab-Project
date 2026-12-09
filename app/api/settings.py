"""Settings of the job API, read from environment variables only. Nothing about the server goes in the repo.

Author: Sidhaarth Shree

| Variable              | Default          | Meaning                                                                  |
|-----------------------|------------------|--------------------------------------------------------------------------|
| CG_MODEL_URL          | (empty)          | address of the model endpoint (POST /predict, GET /health)               |
| CG_MODEL_TOKEN        | (empty)          | bearer token for the model endpoint                                      |
| CG_STAGES             | auto             | auto: real stages when installed, else the stand-in; real; standin       |
| CG_JOBS_DIR           | app/api/_jobs    | where uploads and results are kept                                       |
| CG_MAX_UPLOAD_MB      | 20               | largest CSV accepted                                                     |
| CG_ALLOWED_ORIGINS    | (empty)          | comma separated front end addresses allowed by CORS                      |
| CG_JOB_TTL_HOURS      | 24               | jobs (and the uploaded files) older than this are deleted                |
| CG_MODEL_BATCH        | 32               | prompts per call to the model endpoint                                   |
| CG_MODEL_TIMEOUT_S    | 600              | time limit for one call to the model endpoint                            |
| CG_ACCESS_FILE        | (empty)          | file of access codes, one "name:<scrypt hash of the code>" per line      |
| CG_ACCESS_CODES       | (empty)          | the same lines, comma separated, instead of a file                       |
| CG_MAX_ACTIVE         | 2                | jobs one person may have waiting or running at the same time             |
| CG_SEC_PER_CALL       | 0.25             | model seconds per candidate cell, for the time estimate before the model |
| CG_JOB_MAX_S          | 3600             | a job that runs longer than this is stopped and marked failed            |

With no access codes set, the API is open (for running it on one's own machine). With codes set, every request needs
the header X-Access-Code, and each person sees only their own jobs. Only slow (scrypt) hashes of the codes are stored;
make them with make_code.py. Wrong codes are rate limited (auth.py).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _list(value: str) -> List[str]:
    return [v.strip().rstrip("/") for v in value.split(",") if v.strip()]


@dataclass
class Settings:
    model_url: str = field(default_factory=lambda: os.environ.get("CG_MODEL_URL", "").rstrip("/"))
    model_token: str = field(default_factory=lambda: os.environ.get("CG_MODEL_TOKEN", ""))
    stages: str = field(default_factory=lambda: os.environ.get("CG_STAGES", "auto").strip().lower())
    jobs_dir: Path = field(default_factory=lambda: Path(os.environ.get("CG_JOBS_DIR", str(Path(__file__).parent / "_jobs"))).resolve())
    max_upload_mb: float = field(default_factory=lambda: float(os.environ.get("CG_MAX_UPLOAD_MB", "20")))
    allowed_origins: List[str] = field(default_factory=lambda: _list(os.environ.get("CG_ALLOWED_ORIGINS", "")))
    job_ttl_hours: float = field(default_factory=lambda: float(os.environ.get("CG_JOB_TTL_HOURS", "24")))
    model_batch: int = field(default_factory=lambda: int(os.environ.get("CG_MODEL_BATCH", "32")))
    model_timeout_s: float = field(default_factory=lambda: float(os.environ.get("CG_MODEL_TIMEOUT_S", "600")))
    access: Dict[str, str] = field(default_factory=lambda: _access())
    max_active: int = field(default_factory=lambda: int(os.environ.get("CG_MAX_ACTIVE", "2")))
    sec_per_call: float = field(default_factory=lambda: float(os.environ.get("CG_SEC_PER_CALL", "0.25")))
    job_max_s: float = field(default_factory=lambda: float(os.environ.get("CG_JOB_MAX_S", "3600")))

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def parse_access(lines) -> Dict[str, str]:
    """{stored hash: person's name} from lines 'name:scrypt$...' (or the older 'name:sha256hex').
    Blank lines, # comments and malformed lines are skipped."""
    from .auth import valid_stored

    out: Dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        name, stored = line.rsplit(":", 1)
        stored = stored.strip()
        stored = stored if stored.startswith("scrypt$") else stored.lower()
        if name.strip() and valid_stored(stored):
            out[stored] = name.strip()
    return out


def _access() -> Dict[str, str]:
    path = os.environ.get("CG_ACCESS_FILE", "")
    if path and not Path(path).exists():
        raise RuntimeError(f"CG_ACCESS_FILE is set but {path} does not exist: refusing to run the API open")
    lines = Path(path).read_text(encoding="utf-8").splitlines() if path else []
    lines += os.environ.get("CG_ACCESS_CODES", "").split(",")
    access = parse_access(lines)
    if (path or os.environ.get("CG_ACCESS_CODES", "").strip()) and not access:
        raise RuntimeError("access codes are configured but none is valid: refusing to run the API open")
    return access
