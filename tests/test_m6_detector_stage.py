#!/usr/bin/env python3
"""Tests for src/service/detector_stage.py (prepare, finish, modes, rules_path, checks, M3 subset)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
import pytest

from src.service.detector_stage import (
    MIN_ERROR_RATE,
    compute_table_checks,
    finish,
    prepare,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3_RUN_DIR = REPO_ROOT / "M4_run_outputs" / "m4_e3_all_ft"
VAL_RULES_DIR = REPO_ROOT / "configs" / "validation"


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": ["101", "101", "101", "102", "102", "102", "103", "103", "103", "104", "104", "104"],
            "city": [
                "dothan", "dothan", "dxthan",
                "sheffield", "sheffield", "sheffield",
                "boaz", "boaz", "boaz",
                "foley", "foley", "foley",
            ],
            "zip": [
                "36302", "36302", "3630x",
                "35660", "35660", "35660",
                "35957", "35957", "35957",
                "36535", "36535", "36535",
            ],
            "note": ["ok", "ok", "", "ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok"],
        }
    )


def _sample_rules_file(tmp_path: Path) -> Path:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        """
missing_tokens: [""]
columns:
  zip:
    pattern: "^\\\\d{5}$"
    source: "USPS"
relations:
  - kind: fd
    lhs: ["pid"]
    rhs: ["city", "zip"]
    source: "one provider, one address"
""",
        encoding="utf-8",
    )
    return rules_file


def _reconstruct_m3_table(table: str):
    cells = pd.read_csv(M3_RUN_DIR / "cells.csv", dtype=str, keep_default_na=False)
    tc = cells[cells["table"] == table].copy()
    tc["row_int"] = tc["row"].astype(int)
    cols = list(dict.fromkeys(tc["column"].tolist()))
    pivoted = tc.pivot(index="row_int", columns="column", values="dirty_value")[cols].sort_index()
    pivoted.index = range(len(pivoted))
    pivoted.columns.name = None

    preds_by_rc: Dict[tuple, dict] = {}
    with open(M3_RUN_DIR / "predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p.get("table") == table:
                preds_by_rc[(int(p["row"]), str(p["column"]))] = p
    return pivoted.astype(str), preds_by_rc


def test_prepare_contract_and_blank_context():
    df = _sample_df()
    res = prepare(df, "hospital")  # known name must not affect anything
    assert set(res.keys()) == {"candidates", "timings"}
    assert set(res["timings"].keys()) == {"detect", "context"}
    assert res["timings"]["detect"] >= 0.0
    assert res["timings"]["context"] >= 0.0
    assert len(res["candidates"]) > 0

    by_id = {c["id"]: c for c in res["candidates"]}
    for c in res["candidates"]:
        assert set(c.keys()) == {"id", "row", "column", "prompt"}
        assert c["id"] == f"{c['row']}:{c['column']}"
        assert isinstance(c["row"], int)
        assert isinstance(c["prompt"], str) and len(c["prompt"]) > 0

    # Empty cell (2, "note") is flagged by D1 and receives blank_context line
    assert "2:note" in by_id
    assert "other 3 cells are filled" in by_id["2:note"]["prompt"]


def test_prepare_empty_table():
    res = prepare(pd.DataFrame(), "empty_tbl")
    assert res["candidates"] == []
    assert res["timings"] == {"detect": 0.0, "context": 0.0}


def test_finish_modes_and_rules_isolation(tmp_path: Path):
    df = _sample_df()
    prep = prepare(df, "hospital")  # Intentionally named "hospital" to verify rules are NEVER auto-loaded
    candidates = prep["candidates"]
    rules_file = _sample_rules_file(tmp_path)

    # Synthetic /predict answers for candidates
    answers = {}
    for c in candidates:
        if c["id"] == "2:zip":
            answers[c["id"]] = {
                "raw_text": '{"is_error": true, "error_type": "pattern", "evidence": "zip invalid", "repair": "36302"}',
                "is_error": True,
                "error_type": "pattern",
                "evidence": "zip invalid",
                "repair": "36302",
                "p_error": 0.96,
                "p_repair_min": 0.95,
            }
        elif c["id"] == "2:note":
            answers[c["id"]] = {
                "raw_text": '{"is_error": true, "error_type": "missing", "evidence": "empty", "repair": "none"}',
                "is_error": True,
                "error_type": "missing",
                "evidence": "empty",
                "repair": "n/a",
                "p_error": 0.92,
                "p_repair_min": 0.93,
            }
        else:
            answers[c["id"]] = {
                "raw_text": '{"is_error": false, "error_type": "none", "evidence": "ok", "repair": null}',
                "is_error": False,
                "error_type": "none",
                "evidence": "ok",
                "repair": None,
                "p_error": 0.05,
                "p_repair_min": None,
            }

    def states_of(out):
        return {f"{c['row']}:{c['column']}": c["state"] for c in out["cells"]}

    # The states do not depend on the mode: they are what the rules and the gate say about each repair.
    # The job API uses the mode only to decide what is applied.
    out_rev = finish(df, candidates, answers, mode="review", rules_path=rules_file)
    assert set(out_rev.keys()) == {"cells", "checks", "warnings", "timings"}
    assert set(out_rev["timings"].keys()) == {"gate", "validate"}
    assert all("decision" not in cell for cell in out_rev["cells"])
    out_ver = finish(df, candidates, answers, mode="verified", rules_path=rules_file)
    out_auto = finish(df, candidates, answers, mode="automatic", rules_path=rules_file)
    assert states_of(out_rev) == states_of(out_ver) == states_of(out_auto)
    # with the rule file: 2:zip is confirmed by a rule, 2:note is covered by no rule
    assert states_of(out_rev)["2:zip"] == "verified"
    assert states_of(out_rev)["2:note"] == "not_verified"

    # without rules_path nothing can be verified (hospital.yaml is NOT loaded by table name), in every mode
    for mode in ("review", "verified", "automatic"):
        no_rules = states_of(finish(df, candidates, answers, mode=mode, rules_path=None))
        assert no_rules["2:zip"] == "not_verified"
        assert no_rules["2:note"] == "not_verified"


def test_finish_rejects_invalid_mode():
    df = _sample_df()
    with pytest.raises(ValueError):
        finish(df, [], {}, mode="invalid_mode")


def test_table_checks_warn_on_near_clean_table():
    preds = [
        {"row": 0, "column": "a", "is_error": False, "repair": None, "p_error": 0.01},
        {"row": 1, "column": "a", "is_error": False, "repair": None, "p_error": 0.02},
    ]
    checks = compute_table_checks(
        dirty_values_by_col={"a": {"x", "y"}, "b": {"1", "2"}},
        n_cells=1000,
        d2_rates_by_col={"a": 0.05, "b": 0.0},
        cand_counts_by_col={"a": 2},
        n_candidates=2,
        preds=preds,
    )
    assert checks["error_rate"] < MIN_ERROR_RATE
    assert checks["passed"] is False
    assert any("very low" in w.lower() for w in checks["warnings"])


def test_table_checks_flag_share_concentration_and_in_column():
    # High flag share + high single-column concentration + low in-column repair share
    preds = [
        {"row": i, "column": "a", "is_error": True, "repair": f"novel_{i}", "p_error": 0.9}
        for i in range(40)
    ]
    checks = compute_table_checks(
        dirty_values_by_col={"a": {"x", "y"}, "b": {"1", "2"}},
        n_cells=100,
        d2_rates_by_col={"a": 0.8, "b": 0.1},
        cand_counts_by_col={"a": 35, "b": 5},
        n_candidates=40,
        preds=preds,
    )
    assert checks["passed"] is False
    assert checks["flag_share"] == 0.4
    assert checks["col_concentration"] == 0.875
    assert checks["repairs_in_column"] == 0.0
    assert checks["d2_column"] == "a"
    assert checks["d2_fire_rate"] == 0.8
    assert len(checks["warnings"]) >= 4


def test_finish_accepts_predict_payload_without_valid_json():
    df = _sample_df()
    prep = prepare(df, "uploaded")
    cands = prep["candidates"]
    # Simulate raw /predict response without valid_json key
    answers = {
        c["id"]: {
            "raw_text": '{"is_error": true, "error_type": "pattern", "evidence": "bad", "repair": "36302"}'
            if c["id"] == "2:zip"
            else '{"is_error": false, "error_type": "none", "evidence": "ok", "repair": null}',
            "is_error": c["id"] == "2:zip",
            "error_type": "pattern" if c["id"] == "2:zip" else "none",
            "evidence": "bad" if c["id"] == "2:zip" else "ok",
            "repair": "36302" if c["id"] == "2:zip" else None,
            "p_error": 0.95 if c["id"] == "2:zip" else 0.02,
            "p_repair_min": 0.94 if c["id"] == "2:zip" else None,
        }
        for c in cands
    }
    res = finish(df, cands, answers, mode="automatic", rules_path=None)
    assert any(c["row"] == 2 and c["column"] == "zip" and c["state"] == "not_verified" for c in res["cells"])


def test_m6_tables_present_and_well_formed():
    cons_path = REPO_ROOT / "docs" / "tables" / "m6_conservative_mode.csv"
    if cons_path.exists():
        cdf = pd.read_csv(cons_path)
        assert list(cdf["split_group"].unique()) == ["core_val", "unseen_test"]
        assert len(cdf) == 10
        assert set(cdf[cdf["split_group"] == "core_val"]["table"]) == {
            "hospital", "flights", "beers", "rayyan", "movies"
        }
        assert set(cdf[cdf["split_group"] == "unseen_test"]["table"]) == {
            "soccer", "german", "billionaire", "marketing", "restaurant"
        }
    timings_path = REPO_ROOT / "docs" / "tables" / "m6_service_timings.csv"
    if timings_path.exists():
        tdf = pd.read_csv(timings_path)
        assert len(tdf) == 9
        assert set(tdf["mode"]) == {"review", "verified", "automatic"}


@pytest.mark.skipif(not M3_RUN_DIR.exists(), reason="M3 subset run outputs not present")
@pytest.mark.parametrize("table", ["hospital", "flights", "beers"])
def test_prepare_and_finish_on_m3_subset(table: str):
    df, preds_by_rc = _reconstruct_m3_table(table)
    prep = prepare(df, table)
    candidates = prep["candidates"]
    assert len(candidates) > 0
    assert prep["timings"]["detect"] > 0
    assert prep["timings"]["context"] > 0

    answers = {}
    for c in candidates:
        p = preds_by_rc[(c["row"], c["column"])]
        answers[c["id"]] = {
            "raw_text": p["raw_text"],
            "valid_json": p["valid_json"],
            "is_error": p["is_error"],
            "error_type": p["error_type"],
            "evidence": p["evidence"],
            "repair": p["repair"],
            "p_error": p["p_error"],
            "p_repair_min": p.get("p_repair_min"),
        }

    rules_path = VAL_RULES_DIR / f"{table}.yaml"
    res_rev = finish(df, candidates, answers, mode="review", rules_path=rules_path)
    res_ver = finish(df, candidates, answers, mode="verified", rules_path=rules_path)
    res_auto_norules = finish(df, candidates, answers, mode="automatic", rules_path=None)

    for res in (res_rev, res_ver, res_auto_norules):
        assert set(res["checks"].keys()) == {"passed", "error_rate", "d2_fire_rate", "d2_column", "repairs_in_column"}
        assert isinstance(res["checks"]["passed"], bool)
        assert isinstance(res["warnings"], list)
        for cell in res["cells"]:
            assert set(cell.keys()) == {
                "row", "column", "old_value", "new_value", "state", "p_error", "p_repair_min", "evidence"
            }
            assert cell["p_error"] >= 0.5
            assert cell["state"] in ("verified", "not_verified", "needs_review")

    def states_of(result):
        return {(c["row"], c["column"]): c["state"] for c in result["cells"]}

    assert states_of(res_rev) == states_of(res_ver)  # the mode does not change the states
    assert any(c["state"] == "verified" for c in res_rev["cells"])
    assert all(c["state"] in ("not_verified", "needs_review") for c in res_auto_norules["cells"])
    assert any(c["state"] == "not_verified" for c in res_auto_norules["cells"])
