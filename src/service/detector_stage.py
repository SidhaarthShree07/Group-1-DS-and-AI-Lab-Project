#!/usr/bin/env python3
"""CPU detector, context, gate, validator, and table-check service for the ContextGuard Job API.

Author: Sahilpreet

Exposes two entry points called around the GPU model endpoint (/predict):
  - prepare(df, table_name, rules_path=None)
      Runs Stage 1 (M5 detectors + D2 fire-rate gate 0.5) and Stage 2 (TableContext
      with M5 flags and blank_context=True) and returns candidate prompts + timings.
  - finish(df, candidates, answers, mode, rules_path=None)
      Runs Stage 4 (gate 0.5 / 0.8, repair_conf 0.9, contested_threshold 0.7),
      Stage 4b (RepairValidator using ONLY rules_path when provided; the same states in every mode), and
      course-team point 3 label-free table checks.
"""
from __future__ import annotations

import collections
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.detectors import build_candidates, d2_fire_gate, d2_pattern, m5_detectors  # noqa: E402
from src.detectors.candidates import M5_D2  # noqa: E402
from src.detectors.d5_entity_consensus import contested_columns  # noqa: E402
from src.evaluation.calibrate import estimate_prior_em  # noqa: E402
from src.evaluation.parse import parse_prediction  # noqa: E402
from src.profiling.context import ALL_BLOCKS, TableContext, norm  # noqa: E402
from src.validation.repair_validator import repair_state, validate_predictions  # noqa: E402

# Frozen M5 pipeline settings (scripts/run_m5_final.sh)
D2_FIRE_GATE_RATE = 0.5
EVIDENCE_THRESHOLD = 0.5
FLAG_THRESHOLD = 0.5
REPAIR_THRESHOLD = 0.8
REPAIR_CONF_THRESHOLD = 0.9
CONTESTED_THRESHOLD = 0.7

# Label-free table-check thresholds chosen on the 5 core validation splits only
# (hospital, flights, beers, rayyan, movies in M4_run_outputs/m5_final/final_val)
MIN_ERROR_RATE = 0.020
MAX_D2_FIRE_RATE = 0.500
MAX_FLAG_SHARE = 0.350
MAX_COL_CONCENTRATION = 0.500
MIN_REPAIRS_IN_COLUMN = 0.050

VALID_MODES = frozenset({"review", "verified", "automatic"})
_EMPTY_RULES: Dict[str, Any] = {"columns": {}, "relations": []}


def _normalise_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean 0-indexed string DataFrame copy without mutating the caller's frame."""
    if df.empty and len(df.columns) == 0:
        return pd.DataFrame()
    return df.fillna("").astype(str).reset_index(drop=True)


def gate_decision(
    pred: Dict[str, Any],
    flag_threshold: float = FLAG_THRESHOLD,
    repair_threshold: float = REPAIR_THRESHOLD,
    repair_conf: float = REPAIR_CONF_THRESHOLD,
) -> str:
    """Stage 4 gate on raw P(error) and minimum repair token probability."""
    if not pred.get("valid_json", False):
        return "review (invalid answer)"
    p_rep = pred.get("p_repair_min")
    sure_of_value = p_rep is None or float(p_rep) >= repair_conf
    p_err = float(pred.get("p_error") or 0.0)
    if pred.get("is_error") and p_err >= repair_threshold and pred.get("repair") is not None and sure_of_value:
        return "repair"
    if pred.get("is_error") and p_err >= flag_threshold:
        return "flag for review"
    return "keep"


def compute_table_checks(
    dirty_values_by_col: Dict[str, Set[str]],
    n_cells: int,
    d2_rates_by_col: Dict[str, float],
    cand_counts_by_col: Dict[str, int],
    n_candidates: int,
    preds: Sequence[Dict[str, Any]],
    min_error_rate: float = MIN_ERROR_RATE,
    max_d2_fire_rate: float = MAX_D2_FIRE_RATE,
    max_flag_share: float = MAX_FLAG_SHARE,
    max_col_concentration: float = MAX_COL_CONCENTRATION,
    min_repairs_in_column: float = MIN_REPAIRS_IN_COLUMN,
) -> Dict[str, Any]:
    """Compute label-free table checks and warnings (course-team point 3) before repairs are applied."""
    probs = [
        float(p["p_error"])
        for p in preds
        if p.get("p_error") is not None and 0.0 <= float(p["p_error"]) <= 1.0
    ]
    if probs:
        em_cand_prior, em_info = estimate_prior_em(probs, training_prior=0.5, tol=1e-6, max_iter=100)
        em_converged = bool(em_info["converged"])
    else:
        em_cand_prior = 0.0
        em_converged = True

    flag_share = (n_candidates / n_cells) if n_cells > 0 else 0.0
    error_rate = (em_cand_prior * len(probs) / n_cells) if n_cells > 0 else 0.0

    if d2_rates_by_col:
        d2_column = max(sorted(d2_rates_by_col), key=lambda c: d2_rates_by_col[c])
        d2_fire_rate = float(d2_rates_by_col[d2_column])
    else:
        d2_column = ""
        d2_fire_rate = 0.0

    if cand_counts_by_col and n_candidates > 0:
        top_cand_col = max(sorted(cand_counts_by_col), key=lambda c: cand_counts_by_col[c])
        col_concentration = float(cand_counts_by_col[top_cand_col] / n_candidates)
    else:
        top_cand_col = ""
        col_concentration = 0.0

    proposed = [
        p
        for p in preds
        if p.get("is_error") and p.get("repair") is not None and str(p.get("repair")).strip() != ""
    ]
    if proposed:
        in_col = sum(
            1
            for p in proposed
            if norm(str(p["repair"])) in dirty_values_by_col.get(str(p["column"]), set())
        )
        repairs_in_column = in_col / len(proposed)
    else:
        repairs_in_column = 1.0

    warnings: List[str] = []
    if n_candidates == 0:
        warnings.append("No candidate cells were flagged by detectors.")
    if error_rate < min_error_rate:
        warnings.append(
            f"Estimated table error rate is very low ({error_rate:.1%} < {min_error_rate:.1%}); "
            "false alarms may outweigh true errors under automatic repair."
        )
    if d2_fire_rate > max_d2_fire_rate:
        warnings.append(
            f"D2 pattern detector fired heavily in column '{d2_column}' "
            f"({d2_fire_rate:.1%} > {max_d2_fire_rate:.1%}); D2-only flags were filtered."
        )
    if flag_share > max_flag_share:
        warnings.append(
            f"High share of table cells flagged as candidates ({flag_share:.1%} > {max_flag_share:.1%})."
        )
    if col_concentration > max_col_concentration:
        warnings.append(
            f"Candidate flags are heavily concentrated in column '{top_cand_col}' "
            f"({col_concentration:.1%} > {max_col_concentration:.1%})."
        )
    if proposed and repairs_in_column < min_repairs_in_column:
        warnings.append(
            f"Few proposed repairs match existing values in the column "
            f"({repairs_in_column:.1%} < {min_repairs_in_column:.1%})."
        )

    passed = (
        error_rate >= min_error_rate
        and flag_share <= max_flag_share
        and col_concentration <= max_col_concentration
        and (not proposed or repairs_in_column >= min_repairs_in_column)
    )

    return {
        "passed": bool(passed),
        "error_rate": round(error_rate, 4),
        "em_cand_prior": round(em_cand_prior, 4),
        "em_converged": em_converged,
        "flag_share": round(flag_share, 4),
        "d2_fire_rate": round(d2_fire_rate, 4),
        "d2_column": d2_column,
        "col_concentration": round(col_concentration, 4),
        "top_cand_column": top_cand_col,
        "repairs_in_column": round(repairs_in_column, 4),
        "n_proposed_repairs": len(proposed),
        "warnings": warnings,
    }


def _load_uploaded_rules(rules_path: Optional[str | Path]) -> Dict[str, Any]:
    """Load validation rules exclusively from rules_path (never by table name)."""
    if rules_path is None:
        return dict(_EMPTY_RULES)
    path = Path(rules_path)
    if not path.exists():
        raise FileNotFoundError(f"Validation rules file not found: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return dict(_EMPTY_RULES)
    return loaded


def _normalise_answer(cand: Dict[str, Any], ans: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise a /predict or infer.to_prediction answer dict for gating and validation."""
    row = int(cand["row"])
    col = str(cand["column"])
    out: Dict[str, Any] = {
        "id": cand["id"],
        "row": row,
        "column": col,
        "raw_text": ans.get("raw_text", ""),
        "p_error": float(ans.get("p_error") or 0.0),
        "p_repair_min": ans.get("p_repair_min"),
    }
    if "valid_json" in ans:
        out["valid_json"] = bool(ans["valid_json"])
        out["is_error"] = bool(ans.get("is_error", False))
        out["error_type"] = ans.get("error_type", "none")
        out["evidence"] = ans.get("evidence", "")
        out["repair"] = ans.get("repair")
    elif isinstance(ans.get("is_error"), bool) and ans.get("error_type") is not None:
        out["valid_json"] = True
        out["is_error"] = bool(ans["is_error"])
        out["error_type"] = str(ans["error_type"])
        out["evidence"] = str(ans.get("evidence") or "")
        out["repair"] = ans.get("repair")
    else:
        parsed = parse_prediction(ans.get("raw_text"))
        out.update(parsed)
    return out


def prepare(
    df: pd.DataFrame,
    table_name: str,
    rules_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run Stage 1 (detectors + D2 fire-gate 0.5) and Stage 2 (M5 blank-context prompts).

    Args:
        df: Uploaded table with every cell as a string.
        table_name: Logical table name shown in prompts.
        rules_path: Optional path to uploaded YAML validation rules (unused in prepare).

    Returns:
        {"candidates": [{"id", "row", "column", "prompt"}, ...],
         "timings": {"detect": float, "context": float}}
    """
    _ = rules_path  # accepted for API symmetry with finish()
    dirty = _normalise_df(df)
    if dirty.empty or len(dirty.columns) == 0:
        return {"candidates": [], "timings": {"detect": 0.0, "context": 0.0}}

    t0 = time.perf_counter()
    detectors = m5_detectors(table_name)
    cands_df = build_candidates(dirty, table=table_name, split="app", detectors=detectors)
    cands_df = d2_fire_gate.apply(cands_df, D2_FIRE_GATE_RATE)
    chosen = list(cands_df[cands_df["is_candidate"]][["row", "column"]].itertuples(index=False, name=None))
    t_detect = time.perf_counter() - t0

    t1 = time.perf_counter()
    ctx = TableContext(
        table_name,
        dirty,
        evidence_threshold=EVIDENCE_THRESHOLD,
        skip_missing_keys=True,
        weighted_majority=True,
        close_values=False,
        blank_context=True,
    )
    candidates = [
        {
            "id": f"{int(r)}:{col}",
            "row": int(r),
            "column": str(col),
            "prompt": ctx.prompt(int(r), str(col), blocks=ALL_BLOCKS),
        }
        for r, col in chosen
    ]
    t_context = time.perf_counter() - t1

    return {
        "candidates": candidates,
        "timings": {
            "detect": round(t_detect, 4),
            "context": round(t_context, 4),
        },
    }


def finish(
    df: pd.DataFrame,
    candidates: Sequence[Dict[str, Any]],
    answers: Dict[str, Dict[str, Any]],
    mode: str = "review",
    rules_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run Stage 4 (gate), Stage 4b (validation) and the course-team point 3 table checks.

    Args:
        df: Uploaded table with every cell as a string.
        candidates: Candidate list returned by prepare().
        answers: Mapping from candidate id to model answer dict.
        mode: Repair mode in {"review", "verified", "automatic"}. It does not change the states returned; the job API
            uses it to decide which repairs are applied.
        rules_path: Optional path to uploaded YAML validation rules (never inferred by name).

    Returns:
        {"cells": [...], "checks": {...}, "warnings": [...],
         "timings": {"gate": float, "validate": float}}
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_MODES)}")

    dirty = _normalise_df(df)
    rules = _load_uploaded_rules(rules_path)

    # Stage 4: gate on P(error), repair token confidence, and contested columns
    t0 = time.perf_counter()
    preds: List[Dict[str, Any]] = []
    for cand in candidates:
        cid = cand["id"]
        if cid not in answers:
            continue
        p = _normalise_answer(cand, answers[cid])
        p["old_value"] = str(dirty.at[p["row"], p["column"]]) if not dirty.empty else ""
        p["decision"] = gate_decision(p, FLAG_THRESHOLD, REPAIR_THRESHOLD, REPAIR_CONF_THRESHOLD)
        preds.append(p)

    if preds and not dirty.empty:
        contested = contested_columns(dirty, CONTESTED_THRESHOLD, "uploaded")
        for p in preds:
            if p["decision"] == "repair" and p["column"] in contested:
                p["decision"] = "review (contested column: sources disagree)"
    t_gate = time.perf_counter() - t0

    # Stage 4b: validation. The state of a cell (verified, not verified, needs review) does not depend on the mode:
    # it is what the rules and the gate say about the repair. The mode only decides what is applied, and the job API
    # does that from the state, so the same table shows the same states in all three modes.
    t1 = time.perf_counter()
    if preds and not dirty.empty:
        validate_predictions("uploaded", dirty, preds, rules=rules, apply_unverified=True)
    t_validate = time.perf_counter() - t1

    # Course-team point 3: label-free table checks on dirty table + model answers
    n_cells = len(dirty) * len(dirty.columns) if not dirty.empty else 0
    dirty_values_by_col = {
        str(col): {norm(v) for v in dirty[col]}
        for col in dirty.columns
    }
    d2_rates_by_col: Dict[str, float] = {}
    if not dirty.empty and len(dirty) > 0:
        d2_df = d2_pattern.detect(dirty, **M5_D2)
        d2_counts = d2_df.groupby("column")["row"].nunique().to_dict() if not d2_df.empty else {}
        d2_rates_by_col = {str(col): float(d2_counts.get(col, 0) / len(dirty)) for col in dirty.columns}
    cand_counts_by_col = dict(collections.Counter(str(c["column"]) for c in candidates))

    raw_checks = compute_table_checks(
        dirty_values_by_col=dirty_values_by_col,
        n_cells=n_cells,
        d2_rates_by_col=d2_rates_by_col,
        cand_counts_by_col=cand_counts_by_col,
        n_candidates=len(candidates),
        preds=preds,
    )
    checks = {
        "passed": raw_checks["passed"],
        "error_rate": raw_checks["error_rate"],
        "d2_fire_rate": raw_checks["d2_fire_rate"],
        "d2_column": raw_checks["d2_column"],
        "repairs_in_column": raw_checks["repairs_in_column"],
    }

    # Build flagged-cells output (P(error) >= 0.5) without decision
    cells: List[Dict[str, Any]] = []
    for p in preds:
        if float(p["p_error"]) < FLAG_THRESHOLD:
            continue
        raw_state = p.get("state") or repair_state(p["decision"], (p.get("validation") or {}).get("outcome"))
        api_state = raw_state.replace(" ", "_")
        if api_state not in ("verified", "not_verified", "needs_review"):
            api_state = "needs_review"
        cells.append(
            {
                "row": int(p["row"]),
                "column": str(p["column"]),
                "old_value": p["old_value"],
                "new_value": p.get("repair"),
                "state": api_state,
                "p_error": float(p["p_error"]),
                "p_repair_min": p.get("p_repair_min"),
                "evidence": p.get("evidence") or "",
            }
        )

    return {
        "cells": cells,
        "checks": checks,
        "warnings": raw_checks["warnings"],
        "timings": {
            "gate": round(t_gate, 4),
            "validate": round(t_validate, 4),
        },
    }
