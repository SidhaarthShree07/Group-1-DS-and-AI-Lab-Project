"""Stand-in detector stage and model, used until the real ones are installed (see stages.py).

Author: Sidhaarth Shree

This is NOT ContextGuard. It exists so the job API and the web front end can be built and tested end to end
without the GPU model or the detector service. Its results are marked "standin" everywhere and must never be reported.

  prepare  a cell is a candidate when it is empty, or when its value occurs once in a column of repeated values and a
           frequent value of the same column is spelled almost the same (difflib ratio >= 0.8)
  predict  answers from that hint; the confidences are derived from a hash, so a run is repeatable
  finish   the documented gate (flag at P(error) 0.5, repair at 0.8 with a weakest token of at least 0.9); with a rule
           file, part of the repairs are marked verified at random. No rule is actually checked.
"""
from __future__ import annotations

import difflib
import hashlib
import os
import time
from collections import Counter
from typing import Dict, List, Optional

import pandas as pd

FLAG, REPAIR, REPAIR_CONF = 0.5, 0.8, 0.9
MAX_CANDIDATES = 3000


def _u(*parts) -> float:
    """A repeatable number in [0, 1) from the given parts."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def prepare(df: pd.DataFrame, table_name: str, rules_path: Optional[str] = None) -> dict:
    t0 = time.time()
    cands: List[dict] = []
    for col in df.columns:
        values = df[col].astype(str)
        counts = Counter(values)
        frequent = [v for v, n in counts.most_common(50) if n >= 3 and v.strip()]
        repeated = len(counts) < 0.5 * len(values)
        for r, v in enumerate(values):
            hint, why = None, None
            if not v.strip():
                hint = frequent[0] if frequent else None
                why = "empty cell"
            elif repeated and counts[v] == 1 and frequent:
                close = difflib.get_close_matches(v, frequent, n=1, cutoff=0.8)
                if close:
                    hint, why = close[0], f"'{close[0]}' appears in {counts[close[0]]} rows of this column; '{v}' only here"
            if why:
                cands.append({"id": f"{r}:{col}", "row": r, "column": col, "prompt": f"[stand-in] row {r}, column {col}: {v!r}",
                              "hint": hint, "why": why})
            if len(cands) >= MAX_CANDIDATES:
                break
    t1 = time.time()
    return {"candidates": cands, "timings": {"detect": round(t1 - t0, 3), "context": 0.0}}


def predict(prompts: List[dict], progress=None, candidates: Optional[List[dict]] = None) -> Dict[str, dict]:
    by_id = {c["id"]: c for c in (candidates or [])}
    out = {}
    delay = float(os.environ.get("CG_STANDIN_SEC_PER_CALL", "0"))  # to try long jobs without the GPU (0.25 ~ the real model)
    for i, p in enumerate(prompts):
        if delay:
            time.sleep(delay)
        c = by_id.get(p["id"], {})
        hint, why = c.get("hint"), c.get("why", "")
        empty = why == "empty cell"
        is_error = hint is not None or empty
        p_error = (0.55 + 0.35 * _u(p["id"], "e")) if empty else (0.82 + 0.17 * _u(p["id"], "e")) if hint else 0.1 * _u(p["id"])
        p_min = (0.45 + 0.4 * _u(p["id"], "r")) if empty else (0.86 + 0.13 * _u(p["id"], "r"))
        out[p["id"]] = {"id": p["id"], "raw_text": "[stand-in]", "is_error": is_error, "error_type": "missing" if empty else "typo",
                        "evidence": f"Stand-in: {why}." if why else "", "repair": hint, "p_error": round(p_error, 4),
                        "p_repair_min": round(p_min, 4) if hint is not None else None}
        if progress and (i % 25 == 0 or i == len(prompts) - 1):
            progress(i + 1, len(prompts))
    return out


def _default_decision(state: str, mode: str) -> str:
    if state == "needs_review":
        return "pending"
    if mode == "automatic" or (mode == "verified" and state == "verified"):
        return "applied"
    return "pending"


def finish(df: pd.DataFrame, candidates: List[dict], answers: Dict[str, dict], mode: str, rules_path: Optional[str] = None) -> dict:
    t0 = time.time()
    cells = []
    for c in candidates:
        a = answers.get(c["id"])
        if not a or not a.get("is_error") or a.get("p_error", 0) < FLAG:
            continue
        repair_ok = a.get("repair") is not None and a["p_error"] >= REPAIR and (a.get("p_repair_min") or 0) >= REPAIR_CONF
        if not repair_ok:
            state = "needs_review"
        elif rules_path and _u(c["id"], "v") < 0.45:
            state = "verified"
        else:
            state = "not_verified"
        cells.append({"row": int(c["row"]), "column": c["column"], "old_value": df.at[int(c["row"]), c["column"]],
                      "new_value": a.get("repair") if a.get("repair") is not None else "", "state": state,
                      "p_error": a["p_error"], "p_repair_min": a.get("p_repair_min"), "evidence": a.get("evidence", ""),
                      "decision": _default_decision(state, mode)})
    proposed = [x for x in cells if x["state"] != "needs_review"]
    in_col = sum(1 for x in proposed if (df[x["column"]] == x["new_value"]).any())
    t1 = time.time()
    checks = {"passed": True, "error_rate": round(len(cells) / max(1, df.size), 4), "d2_fire_rate": None, "d2_column": None,
              "repairs_in_column": round(in_col / len(proposed), 4) if proposed else None, "standin": True}
    return {"cells": cells, "checks": checks, "warnings": ["Stand-in stages: these results are not ContextGuard's."],
            "timings": {"gate": round(t1 - t0, 3), "validate": 0.0}}
