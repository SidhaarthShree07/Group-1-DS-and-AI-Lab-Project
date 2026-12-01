# Author: Jashan Tiwari
"""Milestone 6 Unit Tests (Jashan's Deliverables).

Verifies:
  1. Credit significance analysis (docs/tables/m6_credit_significance.csv):
     10 seeds, 1,000 paired bootstraps, exact classifier/condition coverage, and honest noise flags.
  2. Credit error-rate stress test (docs/tables/m6_credit_stress.csv):
     5% and ~10% enriched real-error tiers, locked ~6.68% default rate, 4 conditions including simple_reference.
  3. Curated web demo CSVs + validation rules in app/web/public/demo/ (parse cleanly via upload_checks.read_table,
     zero private PII, beers.yaml loads cleanly with RepairValidator).
  4. Documentation & provenance consistency (THIRD_PARTY.md, docs/USER_GUIDE.md, docs/DATA_CARD.md,
     docs/milestones/M6/drafts/jashan.md, docs/milestones/M6/Milestone6_Worklog_Jashan.md).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.credit_significance import paired_bootstrap_ci  # noqa: E402
from src.service.upload_checks import read_table  # noqa: E402
from src.validation.repair_validator import RepairValidator  # noqa: E402


def test_m6_credit_significance_table():
    """Verify Credit 10-seed stability and 1,000 paired bootstrap results."""
    csv_path = _REPO_ROOT / "docs/tables/m6_credit_significance.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert len(df) >= 9, "Expected at least 9 rows (3 classifiers x 3 conditions)"
    assert set(df["classifier"]) == {"hist_gb", "rf", "logreg"}
    assert set(df["condition"]) == {"clean", "dirty", "contextguard_cleaned"}
    assert (df["n_train"] == "30000").all()
    assert (df["n_test"] == "30000").all()
    assert (df["n_seeds"] == "10").all()
    assert (df["n_bootstrap"] == "1000").all()

    # Verify noise flags and honest reporting
    cg = df[df["condition"] == "contextguard_cleaned"].set_index("classifier")
    assert cg.loc["hist_gb", "includes_zero"] == "False"
    assert cg.loc["hist_gb", "statistically_distinguishable"] == "True"
    assert cg.loc["rf", "includes_zero"] == "True"
    assert cg.loc["rf", "statistically_distinguishable"] == "False"
    assert cg.loc["logreg", "includes_zero"] == "True"
    assert cg.loc["logreg", "statistically_distinguishable"] == "False"


def test_m6_paired_bootstrap_ci_math():
    """Sanity-check paired_bootstrap_ci helper on synthetic deterministic scores."""
    import numpy as np

    y = np.array([0, 0, 1, 1] * 25)
    p_bad = np.array([0.4, 0.7, 0.3, 0.6] * 25)
    p_good = np.array([0.1, 0.2, 0.8, 0.9] * 25)

    res_gain = paired_bootstrap_ci(y, p_good, p_bad, n_bootstrap=200, seed=42)
    assert res_gain["mean_diff"] > 0
    assert res_gain["includes_zero"] is False

    res_same = paired_bootstrap_ci(y, p_good, p_good, n_bootstrap=200, seed=42)
    assert res_same["mean_diff"] == 0.0
    assert res_same["includes_zero"] is True


def test_m6_credit_stress_table():
    """Verify Credit 5% and ~10% enriched-error stress test baseline table."""
    csv_path = _REPO_ROOT / "docs/tables/m6_credit_stress.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert set(df["stress_tier"]) == {"stress_5pct", "stress_10pct"}
    assert set(df["classifier"]) == {"hist_gb", "rf", "logreg"}
    assert {"dirty", "simple_reference", "clean", "contextguard_cleaned"} <= set(df["condition"])

    for tier, min_err, max_err in [("stress_5pct", 4.5, 5.5), ("stress_10pct", 9.0, 11.0)]:
        sub = df[df["stress_tier"] == tier]
        err_rate = float(sub["actual_error_rate_pct"].iloc[0])
        def_rate = float(sub["default_rate_pct"].iloc[0])
        assert min_err <= err_rate <= max_err, f"{tier}: unexpected error rate {err_rate}"
        assert 6.5 <= def_rate <= 6.9, f"{tier}: default rate drifted to {def_rate}"

        # Baseline CPU conditions must already have numeric 10-seed stats
        cpu_sub = sub[sub["condition"].isin(["dirty", "simple_reference", "clean"])]
        assert not (cpu_sub["roc_auc_mean"] == "PENDING_GPU_RUN").any()


def test_m6_demo_tables_and_rules():
    """Verify curated demo CSVs parse via read_table, contain ~150-250 rows, and validate cleanly."""
    demo_dir = _REPO_ROOT / "app/web/public/demo"
    assert demo_dir.exists(), f"Missing {demo_dir}"

    expected = ["beers_demo.csv", "soccer_demo.csv", "billionaire_demo.csv"]
    for fname in expected:
        fpath = demo_dir / fname
        assert fpath.exists(), f"Missing demo CSV: {fpath}"
        df = read_table(fpath.read_bytes(), fname, max_bytes=5 * 1024 * 1024)
        assert 150 <= len(df) <= 250, f"{fname}: expected 150-250 rows, got {len(df)}"
        assert df.shape[1] >= 10
        # Basic PII guard: ensure no email addresses or SSN patterns leaked into demo files
        joined = "\n".join(df.astype(str).agg(",".join, axis=1).tolist())
        assert "@" not in joined, f"Unexpected email-like '@' character in {fname}"
        assert not re.search(r"\b\d{3}-\d{2}-\d{4}\b", joined), f"SSN-like pattern in {fname}"

    # Beers rule file must sit next to beers_demo.csv and load in RepairValidator
    beers_yaml = demo_dir / "beers.yaml"
    assert beers_yaml.exists(), "Missing app/web/public/demo/beers.yaml"
    rules = yaml.safe_load(beers_yaml.read_text(encoding="utf-8"))
    beers_df = read_table((demo_dir / "beers_demo.csv").read_bytes(), "beers_demo.csv", max_bytes=5 * 1024 * 1024)
    rv = RepairValidator("beers", beers_df, rules=rules)
    assert "brewery_id" in rv.df.columns
    assert len(rv.cols) >= 5
    assert len(rv.rels) >= 1

    # Unseen demo tables must have NO rule files in demo_dir or configs/validation
    for unseen_name in ("soccer", "billionaire"):
        assert not (demo_dir / f"{unseen_name}.yaml").exists()
        assert not (_REPO_ROOT / f"configs/validation/{unseen_name}.yaml").exists()


def test_m6_docs_and_privacy_hygiene():
    """Verify M6 documentation files exist and contain zero local paths or private metadata."""
    required_docs = [
        _REPO_ROOT / "THIRD_PARTY.md",
        _REPO_ROOT / "docs/USER_GUIDE.md",
        _REPO_ROOT / "docs/DATA_CARD.md",
        _REPO_ROOT / "docs/milestones/M6/drafts/jashan.md",
        _REPO_ROOT / "docs/milestones/M6/Milestone6_Worklog_Jashan.md",
    ]
    for doc in required_docs:
        assert doc.exists(), f"Missing documentation file: {doc}"
        text = doc.read_text(encoding="utf-8")
        assert len(text) > 500, f"Documentation file too short: {doc}"
        assert "/Users/" not in text, f"Local path leaked in {doc}"
        assert "@gmail.com" not in text.lower(), f"Personal email leaked in {doc}"
