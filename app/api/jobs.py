"""Jobs: storage on disk and the worker that runs them, one at a time (they share one GPU model).

Author: Sidhaarth Shree

A job folder holds the uploaded file, the optional rule file, job.json (status, progress, counts, timings, examples),
cells.json (the flagged cells and the user's decisions) and summary.json. Status moves
queued -> detecting -> model -> gate -> done, or to failed with a plain message.
"""
from __future__ import annotations

import io
import json
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .model_client import ModelUnavailable, TimeLimit
from .settings import Settings
from .stages import StageUnavailable, load as load_stages
from .uploads import read_upload

JOB_ID = re.compile(r"^[a-f0-9]{12}$")
MODES = ("review", "verified", "automatic")
STATES = ("verified", "not_verified", "needs_review")
DECISIONS = ("pending", "accepted", "rejected", "applied")
WEIGHTS = {"read": 0.03, "detecting": 0.12, "model": 0.75, "gate": 0.10}


class JobNotFound(KeyError):
    pass


class JobNotReady(RuntimeError):
    pass


class TooManyJobs(RuntimeError):
    pass


ACTIVE = ("queued", "detecting", "model", "gate")


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class JobStore:
    def __init__(self, settings: Settings):
        self.s = settings
        self.root = settings.jobs_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.q: "queue.Queue[str]" = queue.Queue()
        self._recover()
        self.cleanup()
        self.worker = threading.Thread(target=self._loop, name="contextguard-jobs", daemon=True)
        self.worker.start()

    # ---------- storage ----------
    def _dir(self, job_id: str) -> Path:
        if not JOB_ID.match(job_id or ""):
            raise JobNotFound(job_id)
        d = self.root / job_id
        if not (d / "job.json").exists():
            raise JobNotFound(job_id)
        return d

    def get(self, job_id: str, owner: Optional[str] = None) -> dict:
        """The job, or JobNotFound. With an owner, someone else's job is reported as not found."""
        job = _read(self._dir(job_id) / "job.json")
        if owner is not None and job.get("owner") != owner:
            raise JobNotFound(job_id)
        return job

    def _all(self) -> List[dict]:
        jobs = []
        for d in self.root.iterdir():
            job = _read(d / "job.json")
            if job:
                jobs.append(job)
        return sorted(jobs, key=lambda j: j.get("created", 0))

    def list(self, owner: str, limit: int = 30) -> List[dict]:
        mine = [j for j in self._all() if j.get("owner") == owner]
        return [self.public(j) for j in reversed(mine[-limit:])]

    def _update(self, job_id: str, **fields) -> dict:
        with self.lock:
            d = self._dir(job_id)
            job = _read(d / "job.json")
            for k, v in fields.items():
                if isinstance(v, dict) and isinstance(job.get(k), dict):
                    job[k].update(v)
                else:
                    job[k] = v
            job["updated"] = time.time()
            _write(d / "job.json", job)
            return job

    def _recover(self) -> None:
        """Jobs that were running when the server stopped cannot continue."""
        for d in self.root.iterdir():
            job = _read(d / "job.json")
            if job and job.get("status") not in ("done", "failed"):
                job.update(status="failed", error="The server restarted during this job. Upload the table again.")
                _write(d / "job.json", job)

    def cleanup(self) -> None:
        limit = time.time() - self.s.job_ttl_hours * 3600
        for d in self.root.iterdir():
            job = _read(d / "job.json")
            if job and job.get("status") in ("done", "failed") and job.get("updated", 0) < limit:
                shutil.rmtree(d, ignore_errors=True)

    # ---------- API operations ----------
    def create(self, data: bytes, filename: str, mode: str, table_name: Optional[str], rules: Optional[bytes],
               rules_name: Optional[str], owner: str = "local") -> str:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Use review, verified or automatic.")
        active = sum(1 for j in self._all() if j.get("owner") == owner and j.get("status") in ACTIVE)
        if active >= self.s.max_active:
            raise TooManyJobs(f"You already have {active} tables being cleaned. Wait for one to finish, then try again.")
        df = read_upload(data, filename, self.s.max_upload_bytes)  # raises UploadError for the user
        self.cleanup()
        job_id = uuid.uuid4().hex[:12]
        d = self.root / job_id
        d.mkdir()
        (d / "input.csv").write_bytes(df.to_csv(index=False).encode("utf-8"))
        rules_file = None
        if rules:
            ext = Path(rules_name or "rules.yaml").suffix.lower()
            rules_file = "rules" + (ext if ext in (".yaml", ".yml", ".json") else ".yaml")
            (d / rules_file).write_bytes(rules)
        name = (table_name or Path(filename or "table.csv").stem).strip()[:80] or "table"
        job = {"job_id": job_id, "owner": owner, "status": "queued", "progress": 0.0, "mode": mode, "file_name": filename,
               "cells_total": int(df.size), "model_progress": None,
               "table_name": name, "rules_name": rules_name if rules else None, "rules_file": rules_file,
               "created": time.time(), "updated": time.time(), "counts": {"rows": len(df)}, "stage_seconds": {},
               "warnings": list(df.attrs.get("notes", [])), "examples": {}, "error": None, "stages": None}
        _write(d / "job.json", job)
        _write(d / "cells.json", [])
        self.q.put(job_id)
        return job_id

    def public(self, job: dict) -> dict:
        keep = ("job_id", "status", "progress", "mode", "stage_seconds", "warnings", "counts", "examples", "error", "stages",
                "file_name", "created", "updated")
        out = {k: job.get(k) for k in keep}
        out["queue_position"], out["eta_seconds"] = self._eta(job)
        mp = job.get("model_progress") or {}
        out["model"] = ({"phase": mp.get("phase"), "done": mp.get("done"), "total": mp.get("total"), "live": mp.get("live")}
                        if job.get("status") == "model" and mp.get("total") else None)
        return out

    # ---------- queue position and time estimate ----------
    def _remaining(self, job: dict) -> float:
        """Seconds this job still needs, from the model's measured speed once it runs, from counts before that."""
        st, spc = job.get("status"), self.s.sec_per_call
        mp = job.get("model_progress") or {}
        if st == "model" and mp.get("total"):
            done, total = mp.get("done") or 0, mp["total"]
            now, at = time.time(), mp.get("at") or mp["started"]
            if done >= max(5, 0.05 * total):  # enough cells to measure the model's own speed (as of the last report)
                rate = (at - mp["started"]) / done
                return max(0.0, (total - done) * rate - (now - at)) + 5
            return max(0.0, total * spc - (now - mp["started"])) + 5  # too early to measure: the expected speed
        if st == "gate":
            return 5
        cands = (job.get("counts") or {}).get("candidates")
        if cands is not None:
            return cands * spc + 5
        return job.get("cells_total", 0) * 0.08 * spc + 15  # before detection: about 8% of cells become candidates

    def _eta(self, job: dict):
        if job.get("status") not in ACTIVE:
            return None, None
        others = [j for j in self._all() if j.get("status") in ACTIVE and j["job_id"] != job["job_id"]]
        if job["status"] == "queued":
            ahead = [j for j in others if j["status"] != "queued" or j.get("created", 0) < job.get("created", 0)]
            position = len(ahead)
        else:
            ahead, position = [], 0
        return position, round(sum(self._remaining(j) for j in ahead) + self._remaining(job))

    def cells(self, job_id: str) -> List[dict]:
        return _read(self._dir(job_id) / "cells.json", [])

    def _require_done(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job["status"] != "done":
            raise JobNotReady(job["status"])
        return job

    def decide(self, job_id: str, decisions: List[dict]) -> int:
        self._require_done(job_id)
        with self.lock:
            d = self._dir(job_id)
            cells = _read(d / "cells.json", [])
            index = {(int(c["row"]), str(c["column"])): c for c in cells}
            saved = 0
            for x in decisions:
                if x.get("decision") not in ("pending", "accepted", "rejected"):
                    raise ValueError("A decision must be pending, accepted or rejected.")
                value = x.get("value")
                if value is not None and (x["decision"] != "accepted" or not isinstance(value, str) or len(value) > 2000):
                    raise ValueError("Your own value can only come with an accepted decision, up to 2000 characters.")
                c = index.get((int(x["row"]), str(x["column"])))
                if c is None:
                    raise ValueError(f"Row {x['row']}, column {x['column']} is not a flagged cell of this job.")
                c["decision"] = x["decision"]
                # the user's own fix replaces the model's repair; any other decision drops it
                if value is not None:
                    c["user_value"] = value
                elif x["decision"] != "accepted":
                    c.pop("user_value", None)
                saved += 1
            _write(d / "cells.json", cells)
            return saved

    def summary(self, job_id: str) -> dict:
        self._require_done(job_id)
        return _read(self._dir(job_id) / "summary.json", {})

    def download(self, job_id: str, kind: str):
        job = self._require_done(job_id)
        d = self._dir(job_id)
        cells = self.cells(job_id)
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", job["table_name"]) or "table"
        if kind == "changes":
            # new_value is the model's repair, user_value the user's own fix, final_value what the cleaned table holds
            cols = ["row", "column", "old_value", "new_value", "user_value", "final_value", "state", "p_error", "p_repair_min",
                    "decision", "evidence"]
            df = pd.DataFrame([{**{k: c.get(k) for k in cols}, "user_value": c.get("user_value", ""), "final_value": _final(c)}
                               for c in cells], columns=cols)
            name = f"{base}_changes.csv"
        elif kind == "review":
            cols = ["row", "column", "old_value", "new_value", "state", "evidence"]
            df = pd.DataFrame([{k: c.get(k) for k in cols} for c in cells if c.get("decision", "pending") == "pending"], columns=cols)
            name = f"{base}_review.csv"
        elif kind == "cleaned":
            df = pd.read_csv(d / "input.csv", dtype=str, keep_default_na=False)
            for c in cells:
                if c.get("decision") in ("accepted", "applied"):
                    df.at[int(c["row"]), c["column"]] = _final(c)
            name = f"{base}_cleaned.csv"
        else:
            raise ValueError("file must be cleaned, changes or review.")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8"), name

    # ---------- the worker ----------
    def _loop(self) -> None:
        while True:
            job_id = self.q.get()
            try:
                self._run(job_id)
            except Exception as e:  # anything unexpected fails this job, never the worker
                msg = str(e) if isinstance(e, (ModelUnavailable, StageUnavailable)) else \
                    "The job failed on the server. Try again, or try a smaller file."
                if not isinstance(e, (ModelUnavailable, StageUnavailable)):
                    traceback.print_exc()
                try:
                    self._update(job_id, status="failed", error=msg)
                except JobNotFound:
                    pass

    def _progress(self, job_id: str, phase: str, frac: float) -> None:
        order = list(WEIGHTS)
        done = sum(WEIGHTS[p] for p in order[: order.index(phase)])
        self._update(job_id, progress=round(min(0.999, done + WEIGHTS[phase] * frac), 4))

    def _run(self, job_id: str) -> None:
        d = self._dir(job_id)
        job = self.get(job_id)
        stages = load_stages(self.s)
        rules_path = str(d / job["rules_file"]) if job.get("rules_file") else None
        # time limit for the whole run (CG_JOB_MAX_S); no new model call starts after it, and a call never outlives it
        limit = self.s.job_max_s
        deadline = time.time() + limit

        def in_time() -> None:
            if limit > 0 and time.time() > deadline:
                raise TimeLimit(limit)

        if limit > 0 and stages.client is not None:
            stages.client.deadline, stages.client.limit_s = deadline, limit
        self._update(job_id, stages=stages.kind, warnings=list(job.get("warnings") or []) + ([stages.note] if stages.note else []))

        t = time.time()
        df = pd.read_csv(d / "input.csv", dtype=str, keep_default_na=False)
        self._update(job_id, stage_seconds={"read": round(time.time() - t, 3)}, counts={"rows": len(df)})
        self._progress(job_id, "read", 1)

        # detect and context (Sahilpreet's prepare)
        self._update(job_id, status="detecting")
        t = time.time()
        prep = stages.prepare(df, job["table_name"], rules_path=rules_path)
        prep = prep if isinstance(prep, dict) else {"candidates": list(prep)}
        cands = [dict(c, id=str(c.get("id", f"{c['row']}:{c['column']}"))) for c in prep.get("candidates", [])]
        secs = prep.get("timings") or {"detect": round(time.time() - t, 3)}
        self._update(job_id, stage_seconds=secs, counts={"cells_checked": int(df.size), "candidates": len(cands)})
        self._progress(job_id, "detecting", 1)
        in_time()

        # model (Aaradhya's endpoint)
        self._update(job_id, status="model")
        t = time.time()
        prompts = [{"id": c["id"], "prompt": c["prompt"]} for c in cands]

        started = time.time()
        # phase "starting" until the endpoint reports one; an endpoint without live progress clears it after its first batch
        self._update(job_id, model_progress={"done": 0, "total": len(prompts), "started": started, "phase": "starting"})

        def progress(done: int, total: int, phase: Optional[str] = None, live: Optional[dict] = None) -> None:
            # phase comes from an endpoint that reports live progress: "waiting for approval", "loading the model",
            # "answering", ... The model's speed is measured from the moment it starts answering.
            now = time.time()
            begun = started
            if phase is not None:
                mp = self.get(job_id).get("model_progress") or {}
                begun = mp["started"] if phase == "answering" and mp.get("phase") == "answering" else now
            self._update(job_id, model_progress={"done": done, "total": total, "started": begun, "at": now, "phase": phase,
                                                 "live": live})
            self._progress(job_id, "model", done / max(1, total))
            if done < total and phase is None:
                in_time()

        if not prompts:
            answers = {}
        elif stages.kind == "standin":
            from . import standin
            answers = standin.predict(prompts, progress, candidates=cands)
        else:
            answers = stages.predict(prompts, progress)
        flagged = sum(1 for a in answers.values() if a.get("is_error") and (a.get("p_error") or 0) >= 0.5)
        self._update(job_id, stage_seconds={"model": round(time.time() - t, 3)}, counts={"flagged": flagged},
                     examples={"model": _model_example(df, cands, answers)})

        # gate, validator and table checks (Sahilpreet's finish)
        self._update(job_id, status="gate")
        t = time.time()
        fin = stages.finish(df, cands, answers, job["mode"], rules_path=rules_path)
        fin = fin if isinstance(fin, dict) else {"cells": fin[0], "warnings": fin[3] if len(fin) > 3 else []}
        # When the table checks fail in automatic mode, the repairs wait for the person: only the repairs a rule confirms
        # are applied, and the results page offers "apply the repairs that passed the gate" (the course team's point on conservative mode). The checks warn;
        # the decision stays with the user.
        checks = fin.get("checks") or {}
        mode = job["mode"]
        held_by_checks = mode == "automatic" and checks.get("passed") is False
        if held_by_checks:
            mode = "verified"
        cells = [_clean_cell(df, c, mode) for c in fin.get("cells", [])]
        secs = fin.get("timings") or {"gate": round(time.time() - t, 3)}
        n = {s: sum(1 for c in cells if c["state"] == s) for s in STATES}
        counts = {"proposed": n["verified"] + n["not_verified"], "held": n["needs_review"], "verified": n["verified"]}
        self._update(job_id, stage_seconds=secs, counts=counts, examples={"gate": _gate_examples(cells)})
        _write(d / "cells.json", cells)

        job = self.get(job_id)
        per_col: Dict[str, int] = {}
        for c in cells:
            per_col[c["column"]] = per_col.get(c["column"], 0) + 1
        summary = {
            "job_id": job_id, "file_name": job["file_name"], "mode": job["mode"], "rules_file": job.get("rules_name"),
            "rows": len(df), "columns": int(df.shape[1]), "cells_checked": int(df.size), "candidates": len(cands),
            "flagged": len(cells), "repaired": counts["proposed"], "verified": n["verified"], "not_verified": n["not_verified"],
            "needs_review": n["needs_review"], "per_column": dict(sorted(per_col.items(), key=lambda kv: -kv[1])),
            "stage_seconds": job["stage_seconds"], "total_seconds": round(time.time() - job["created"], 1),
            "checks": checks, "warnings": job["warnings"] + list(fin.get("warnings") or []),
            "standin": stages.kind == "standin"}
        if held_by_checks:
            summary["held_by_checks"] = True
            summary["warnings"].append("The table checks did not pass, so nothing was applied automatically except the repairs your rules "
                                       "confirm. You decide: apply the repairs that passed the gate, or review them one by one.")
        _write(d / "summary.json", summary)
        self._update(job_id, status="done", progress=1.0, warnings=summary["warnings"])


def _final(c: dict) -> str:
    """What the cleaned table holds for a flagged cell: the user's own fix, else the model's repair when it was accepted
    or applied, else the old value."""
    if c.get("decision") in ("accepted", "applied"):
        return c["user_value"] if c.get("user_value") is not None else c.get("new_value", "")
    return "" if c.get("old_value") is None else str(c.get("old_value"))


def _clean_cell(df: pd.DataFrame, c: dict, mode: str) -> dict:
    row, col = int(c["row"]), str(c["column"])
    state = c.get("state") if c.get("state") in STATES else "needs_review"
    decision = c.get("decision") if c.get("decision") in DECISIONS else (
        "applied" if state != "needs_review" and (mode == "automatic" or (mode == "verified" and state == "verified")) else "pending")
    cols = list(df.columns)[:16]
    return {"row": row, "column": col, "old_value": c.get("old_value", df.at[row, col]),
            "new_value": "" if c.get("new_value") is None else str(c.get("new_value")), "state": state,
            "p_error": float(c.get("p_error") or 0), "p_repair_min": None if c.get("p_repair_min") is None else float(c["p_repair_min"]),
            "evidence": c.get("evidence") or "", "decision": decision,
            "row_values": {k: df.at[row, k] for k in cols}}


def _model_example(df: pd.DataFrame, cands: List[dict], answers: Dict[str, dict]) -> Optional[dict]:
    """One real cell for the run screen's model panels: the context going in and the answer coming out."""
    for c in cands:
        a = answers.get(c["id"])
        if not a or not a.get("is_error") or a.get("repair") is None:
            continue
        row, col = int(c["row"]), c["column"]
        col_values = df[col]
        others = [str(df.at[row, k]) for k in df.columns if k != col][:2]
        pm = a.get("p_repair_min")
        return {"cell": f'row {row} · {col} · "{df.at[row, col]}"', "column": f"{col_values.nunique()} distinct values",
                "same_row": " · ".join(o or "empty" for o in others), "is_error": f"yes · p_error {a['p_error']:.2f}",
                "repair": f'"{a["repair"]}"', "weakest": "–" if pm is None else f"{pm:.2f}"}
    return None


def _gate_examples(cells: List[dict]) -> List[dict]:
    out = []
    for want in (True, False):
        for c in cells:
            if (c["state"] != "needs_review") == want and c.get("p_repair_min") is not None:
                out.append({"cell": f"row {c['row']} · {c['column']}", "p_error": c["p_error"],
                            "p_repair_min": c["p_repair_min"], "proposed": want})
                break
    return out
