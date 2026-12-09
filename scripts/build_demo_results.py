# Author: Sidhaarth Shree
"""Turns the final pipeline's output on the three web demo tables into the stored results the web app replays when no
job API is configured (app/web/src/api/mock.js).

Input: one run folder per demo table (predictions.jsonl, change_log.csv, stage_times.csv) written by
scripts/run_pipeline.py with the final M5 settings. Output: app/web/public/demo/<table>_demo.results.json.

A cell is listed when the gate flagged it (decision is not "keep"). Its state is the one the pipeline gave it:
verified, not verified (repair applied, no rule covers the column) or needs review (held back).

Usage:
    python scripts/build_demo_results.py <runs dir> [<demo dir>]
    # <runs dir> holds m6_demo_beers_final, m6_demo_soccer_final and m6_demo_billionaire_final
"""
import json
import sys
from pathlib import Path

import pandas as pd

DEMOS = {
    "beers": {"file": "beers_demo.csv", "rules": "beers.yaml"},
    "soccer": {"file": "soccer_demo.csv", "rules": None},
    "billionaire": {"file": "billionaire_demo.csv", "rules": None},
}
STATE_NAMES = {"verified": "verified", "not verified": "not_verified", "needs review": "needs_review"}


def read_predictions(path):
    predictions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            predictions.append(json.loads(line))
    return predictions


def stored_cell(prediction, table_row):
    """One flagged cell in the format of GET /jobs/{id}/cells (see app/web/API.md)."""
    state = STATE_NAMES.get(prediction.get("state"), "needs_review")
    repair = prediction.get("repair")
    return {
        "row": int(prediction["row"]),
        "column": prediction["column"],
        "old_value": prediction["old_value"],
        "new_value": "" if repair is None else str(repair),
        "state": state,
        "p_error": round(float(prediction["p_error"]), 4),
        "p_repair_min": None if prediction.get("p_repair_min") is None else round(float(prediction["p_repair_min"]), 4),
        "evidence": prediction.get("evidence") or "",
        "row_values": table_row,
    }


def build(table, runs_dir, demo_dir):
    info = DEMOS[table]
    run = runs_dir / f"m6_demo_{table}_final"
    csv_path = demo_dir / info["file"]
    data = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    cells = []
    candidates = 0
    for prediction in read_predictions(run / "predictions.jsonl"):
        candidates += 1
        if prediction.get("decision") == "keep":
            continue
        table_row = {}
        for column in data.columns:
            table_row[column] = data.at[prediction["row"], column]
        cells.append(stored_cell(prediction, table_row))
    cells.sort(key=lambda c: (c["row"], c["column"]))

    per_column = {}
    for cell in cells:
        per_column[cell["column"]] = per_column.get(cell["column"], 0) + 1
    # a repair the pipeline applied (verified or not verified) is a proposal, even when the new value is an empty cell
    proposed = sum(1 for c in cells if c["state"] != "needs_review")
    stage_seconds = {}
    times_path = run / "stage_times.csv"
    if times_path.exists():
        times = pd.read_csv(times_path)
        for _, row in times.iterrows():
            stage_seconds[row["stage"]] = float(row["seconds"])

    out = {
        "file": info["file"],
        "rules_file": info["rules"],
        "rows": len(data),
        "columns": list(data.columns),
        "counts": {
            "cells_checked": len(data) * len(data.columns),
            "candidates": candidates,
            "flagged": len(cells),
            "proposed": proposed,
            "held": len(cells) - proposed,
            "verified": sum(1 for c in cells if c["state"] == "verified"),
        },
        "per_column": per_column,
        "cells": cells,
        "model_seconds": round(stage_seconds.get(f"stage 3 {table}", 0.0), 1),
    }
    target = demo_dir / (Path(info["file"]).stem + ".results.json")
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    states = {}
    for cell in cells:
        states[cell["state"]] = states.get(cell["state"], 0) + 1
    print(f"{table}: {len(cells)} flagged of {candidates} sent to the model, {states} -> {target.name}")


if __name__ == "__main__":
    runs = Path(sys.argv[1])
    demos = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "app" / "web" / "public" / "demo"
    for name in DEMOS:
        build(name, runs, demos)
