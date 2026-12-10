#!/usr/bin/env python3
"""Milestone 6 (course-team point 3): Conservative repair mode and label-free table-check replay.

Author: Sahilpreet

Computes the three label-free table checks (before any repair is applied) on the saved
M5 final runs:
  1. Estimated table error rate (EM prior from calibrate.estimate_prior_em * candidate share)
  2. Detector flag share and D2 column concentration (max per-column D2 fire rate,
     top-column candidate share)
  3. Share of proposed repairs whose value already exists in the same column

Thresholds are chosen strictly on the 5 core validation tables (`final_val`: hospital,
flights, beers, rayyan, movies) and then applied once to the 5 unseen tables
(`final_unseen_*`: soccer, german, billionaire, marketing, restaurant) by replay with
zero new model calls.

Outputs:
  - docs/tables/m6_conservative_mode.csv

Usage:
  python scripts/conservative_mode_replay.py \
      --runs-dir M4_run_outputs/m5_final \
      --out docs/tables/m6_conservative_mode.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.profiling.context import norm  # noqa: E402
from src.service.detector_stage import (  # noqa: E402
    MAX_COL_CONCENTRATION,
    MAX_D2_FIRE_RATE,
    MAX_FLAG_SHARE,
    MIN_ERROR_RATE,
    MIN_REPAIRS_IN_COLUMN,
    compute_table_checks,
)


def _evaluate_run_table(
    split_group: str,
    run_dir: Path,
    table: str,
    cells_df: pd.DataFrame,
    cands_df: pd.DataFrame,
    preds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    tc = cells_df[cells_df["table"].str.lower() == table.lower()] if "table" in cells_df else cells_df
    tk = cands_df[cands_df["table"].str.lower() == table.lower()] if "table" in cands_df else cands_df
    tp = [p for p in preds if str(p.get("table", "")).lower() == table.lower()]

    n_cells = len(tc)
    n_candidates = int(tk["is_candidate"].sum()) if "is_candidate" in tk else len(tp)

    dirty_values_by_col = {
        str(col): {norm(v) for v in g["dirty_value"]}
        for col, g in tc.groupby("column")
    }
    d2_rates_by_col = (
        {str(col): float(val) for col, val in tk.assign(d2_on=tk["d2"] > 0).groupby("column")["d2_on"].mean().items()}
        if "d2" in tk
        else {}
    )
    cand_counts_by_col = (
        {str(col): int(cnt) for col, cnt in tk[tk["is_candidate"]].groupby("column").size().items()}
        if "is_candidate" in tk
        else {}
    )

    checks = compute_table_checks(
        dirty_values_by_col=dirty_values_by_col,
        n_cells=n_cells,
        d2_rates_by_col=d2_rates_by_col,
        cand_counts_by_col=cand_counts_by_col,
        n_candidates=n_candidates,
        preds=tp,
    )

    # Evaluate actual repair outcomes under each mode (replay only, no new model calls)
    gt_map = {
        (str(r), str(c)): (str(d), str(cl), str(et))
        for r, c, d, cl, et in zip(
            tc["row"], tc["column"], tc["dirty_value"], tc["clean_value"], tc["error_type"]
        )
    }
    true_error_rate = sum(
        1 for d, cl, et in gt_map.values() if et != "format_artifact" and norm(d) != norm(cl)
    ) / max(1, n_cells)

    # In saved M5 runs, automatic mode applied decision == "repair" (verified or not verified)
    auto_applied = [
        p for p in tp
        if p.get("decision") == "repair"
        and p.get("repair") is not None
        and norm(str(p["repair"])) != norm(str(p.get("old_value", "")))
    ]
    verified_applied = [p for p in auto_applied if p.get("state") == "verified"]

    def _score_applied(items: List[Dict[str, Any]]) -> Tuple[int, int, int, float]:
        right = 0
        wrong = 0
        for p in items:
            gt = gt_map.get((str(p["row"]), str(p["column"])))
            if gt is None:
                continue
            if norm(str(p["repair"])) == norm(gt[1]):
                right += 1
            else:
                wrong += 1
        total = right + wrong
        wrong_pct = round(100.0 * wrong / total, 2) if total > 0 else 0.0
        return total, right, wrong, wrong_pct

    auto_n, auto_right, auto_wrong, auto_wrong_pct = _score_applied(auto_applied)
    ver_n, ver_right, ver_wrong, ver_wrong_pct = _score_applied(verified_applied)

    # Conservative-automatic: allow automatic only when checks["passed"] is True;
    # otherwise fall back to review only (0 automatic repairs applied).
    # Also report the clean-error-rate-only check (error_rate >= MIN_ERROR_RATE) separately.
    pass_error_rate_only = checks["error_rate"] >= MIN_ERROR_RATE
    cons_all_n, cons_all_right, cons_all_wrong, cons_all_wrong_pct = (
        (auto_n, auto_right, auto_wrong, auto_wrong_pct) if checks["passed"] else (0, 0, 0, 0.0)
    )
    cons_err_n, cons_err_right, cons_err_wrong, cons_err_wrong_pct = (
        (auto_n, auto_right, auto_wrong, auto_wrong_pct) if pass_error_rate_only else (0, 0, 0, 0.0)
    )

    flagged_n = sum(1 for p in tp if p.get("p_error") is not None and float(p["p_error"]) >= 0.5)

    return {
        "split_group": split_group,
        "table": table,
        "n_cells": n_cells,
        "n_candidates": n_candidates,
        "true_error_rate": round(true_error_rate, 4),
        "error_rate_em": checks["error_rate"],
        "em_cand_prior": checks["em_cand_prior"],
        "flag_share": checks["flag_share"],
        "d2_fire_rate": checks["d2_fire_rate"],
        "d2_column": checks["d2_column"],
        "col_concentration": checks["col_concentration"],
        "repairs_in_column": checks["repairs_in_column"],
        "pass_error_rate_check": pass_error_rate_only,
        "pass_d2_fire_check": checks["d2_fire_rate"] <= MAX_D2_FIRE_RATE,
        "pass_flag_share_check": checks["flag_share"] <= MAX_FLAG_SHARE,
        "pass_concentration_check": checks["col_concentration"] <= MAX_COL_CONCENTRATION,
        "pass_in_col_check": (not checks["n_proposed_repairs"]) or (checks["repairs_in_column"] >= MIN_REPAIRS_IN_COLUMN),
        "all_checks_passed": checks["passed"],
        "n_warnings": len(checks["warnings"]),
        "flagged_cells": flagged_n,
        "auto_applied": auto_n,
        "auto_right": auto_right,
        "auto_wrong": auto_wrong,
        "auto_wrong_pct": auto_wrong_pct,
        "verified_applied": ver_n,
        "verified_right": ver_right,
        "verified_wrong": ver_wrong,
        "verified_wrong_pct": ver_wrong_pct,
        "conservative_err_check_applied": cons_err_n,
        "conservative_err_check_wrong": cons_err_wrong,
        "conservative_err_check_wrong_pct": cons_err_wrong_pct,
        "conservative_all_checks_applied": cons_all_n,
        "conservative_all_checks_wrong": cons_all_wrong,
        "conservative_all_checks_wrong_pct": cons_all_wrong_pct,
        "warnings": " | ".join(checks["warnings"]),
    }


def _load_run(run_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    cells = pd.read_csv(run_dir / "cells.csv", dtype=str, keep_default_na=False)
    cands = pd.read_csv(run_dir / "candidates.csv")
    preds = [json.loads(line) for line in open(run_dir / "predictions.jsonl", encoding="utf-8") if line.strip()]
    return cells, cands, preds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="M4_run_outputs/m5_final")
    ap.add_argument("--out", default="docs/tables/m6_conservative_mode.csv")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    rows: List[Dict[str, Any]] = []

    val_dir = runs_dir / "final_val"
    if not val_dir.exists():
        raise FileNotFoundError(f"Validation run directory not found: {val_dir}")
    v_cells, v_cands, v_preds = _load_run(val_dir)
    for table in ("hospital", "flights", "beers", "rayyan", "movies"):
        rows.append(_evaluate_run_table("core_val", val_dir, table, v_cells, v_cands, v_preds))

    for table in ("soccer", "german", "billionaire", "marketing", "restaurant"):
        u_dir = runs_dir / f"final_unseen_{table}"
        if not u_dir.exists():
            raise FileNotFoundError(f"Unseen run directory not found: {u_dir}")
        u_cells, u_cands, u_preds = _load_run(u_dir)
        rows.append(_evaluate_run_table("unseen_test", u_dir, table, u_cells, u_cands, u_preds))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    cols = [
        "split_group", "table", "true_error_rate", "error_rate_em", "flag_share",
        "d2_fire_rate", "col_concentration", "repairs_in_column",
        "pass_error_rate_check", "pass_d2_fire_check", "all_checks_passed",
        "auto_applied", "auto_wrong", "auto_wrong_pct", "verified_applied",
    ]
    print(df[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
