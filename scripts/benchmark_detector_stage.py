#!/usr/bin/env python3
"""Benchmark src/service/detector_stage.py (prepare + finish) on the M3 subset.

Author: Sahilpreet

Reconstructs the dirty M3 tables (hospital, flights, beers) and model answers from
`M4_run_outputs/m4_e3_all_ft`, runs `prepare` and `finish` across the three repair
modes (`review`, `verified`, `automatic`), and records per-stage timings and counts.

Outputs:
  - docs/tables/m6_service_timings.csv

Usage:
  python scripts/benchmark_detector_stage.py \
      --m3-dir M4_run_outputs/m4_e3_all_ft \
      --out docs/tables/m6_service_timings.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.service.detector_stage import finish, prepare  # noqa: E402


def _load_m3_table(m3_dir: Path, table: str, preds: List[Dict[str, Any]]):
    cells = pd.read_csv(m3_dir / "cells.csv", dtype=str, keep_default_na=False)
    tc = cells[cells["table"] == table].copy()
    tc["row_int"] = tc["row"].astype(int)
    cols = list(dict.fromkeys(tc["column"].tolist()))
    df = tc.pivot(index="row_int", columns="column", values="dirty_value")[cols].sort_index()
    df.index = range(len(df))
    df.columns.name = None
    pmap = {(int(p["row"]), str(p["column"])): p for p in preds if p.get("table") == table}
    return df.astype(str), pmap


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m3-dir", default="M4_run_outputs/m4_e3_all_ft")
    ap.add_argument("--rules-dir", default="configs/validation")
    ap.add_argument("--out", default="docs/tables/m6_service_timings.csv")
    args = ap.parse_args()

    m3_dir = Path(args.m3_dir)
    rules_dir = Path(args.rules_dir)
    preds = [json.loads(line) for line in open(m3_dir / "predictions.jsonl", encoding="utf-8") if line.strip()]

    rows: List[Dict[str, Any]] = []
    for table in ("hospital", "flights", "beers"):
        df, pmap = _load_m3_table(m3_dir, table, preds)
        prep = prepare(df, table)
        candidates = prep["candidates"]
        answers = {c["id"]: pmap[(c["row"], c["column"])] for c in candidates}

        rules_file = rules_dir / f"{table}.yaml"
        for mode, rpath in (
            ("review", None),
            ("verified", rules_file),
            ("automatic", None),
        ):
            res = finish(df, candidates, answers, mode=mode, rules_path=rpath)
            states = {"verified": 0, "not_verified": 0, "needs_review": 0}
            for cell in res["cells"]:
                states[cell["state"]] += 1
            rows.append(
                {
                    "table": table,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "total_cells": len(df) * len(df.columns),
                    "candidates": len(candidates),
                    "flagged_cells": len(res["cells"]),
                    "mode": mode,
                    "rules_supplied": rpath is not None,
                    "verified": states["verified"],
                    "not_verified": states["not_verified"],
                    "needs_review": states["needs_review"],
                    "detect_seconds": prep["timings"]["detect"],
                    "context_seconds": prep["timings"]["context"],
                    "gate_seconds": res["timings"]["gate"],
                    "validate_seconds": res["timings"]["validate"],
                    "total_cpu_seconds": round(
                        prep["timings"]["detect"]
                        + prep["timings"]["context"]
                        + res["timings"]["gate"]
                        + res["timings"]["validate"],
                        4,
                    ),
                    "checks_passed": res["checks"]["passed"],
                    "error_rate_em": res["checks"]["error_rate"],
                    "d2_fire_rate": res["checks"]["d2_fire_rate"],
                    "d2_column": res["checks"]["d2_column"],
                    "repairs_in_column": res["checks"]["repairs_in_column"],
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
