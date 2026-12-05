# Author: Jashan Tiwari
"""Milestone 6 Unit Tests (Jashan's Deliverables).

Verifies:
  1. Credit significance analysis (docs/tables/m6_credit_significance.csv):
     10 seeds, 1,000 paired bootstraps across both disjoint 30k subsets (subset1 and subset2,
     2.6% feature-cell error share), exact classifier/condition coverage, and honest verdicts.
  2. Credit error-rate stress test (docs/tables/m6_credit_stress.csv):
     5.5% and 10.35% enriched feature-error tiers, locked ~6.68% default rate, all 4 conditions
     completed (zero PENDING_GPU_RUN placeholders remaining).
  3. Curated web demo CSVs + validation rules in app/web/public/demo/ (parse cleanly via
     upload_checks.read_table, public figures' names and no private data, beers.yaml loads cleanly with RepairValidator).
  4. Cross-tier paired bootstrap summary (docs/tables/m6_credit_trend_bootstrap.csv).
  5. Documentation, exact numeric table consistency, and privacy hygiene.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.credit_significance import paired_bootstrap_ci  # noqa: E402
from src.service.upload_checks import read_table  # noqa: E402
from src.validation.repair_validator import RepairValidator  # noqa: E402


def test_m6_credit_significance_table():
    """Verify Credit 10-seed stability and 1,000 paired bootstrap results for subset1 and subset2."""
    csv_path = _REPO_ROOT / "docs/tables/m6_credit_significance.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert len(df) == 18, f"Expected 18 rows (2 subsets x 3 classifiers x 3 conditions), got {len(df)}"
    assert set(df["subset_id"]) == {"subset1", "subset2"}
    assert set(df["classifier"]) == {"hist_gb", "rf", "logreg"}
    assert set(df["condition"]) == {"clean", "dirty", "contextguard_cleaned"}
    assert (df["n_train"] == "30000").all()
    assert (df["n_test"] == "30000").all()
    assert (df["n_seeds"] == "10").all()
    assert (df["n_bootstrap"] == "1000").all()
    assert not (df["roc_auc_mean"] == "PENDING_GPU_RUN").any()
    assert (df["feature_error_share_pct"] == "2.6").all()

    # Verify noise/drop verdicts on subset1 and subset2
    s1 = df[(df["subset_id"] == "subset1") & (df["condition"] == "contextguard_cleaned")].set_index("classifier")
    assert s1.loc["hist_gb", "verdict"] == "SMALL_REPEATABLE_GAIN"
    assert s1.loc["rf", "verdict"] == "WITHIN_NOISE"
    assert s1.loc["logreg", "verdict"] == "WITHIN_NOISE"

    s2 = df[(df["subset_id"] == "subset2") & (df["condition"] == "contextguard_cleaned")].set_index("classifier")
    assert s2.loc["hist_gb", "verdict"] == "WITHIN_NOISE"
    assert s2.loc["rf", "verdict"] == "WITHIN_NOISE"
    assert s2.loc["logreg", "verdict"] == "REPEATABLE_DROP"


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
    """Verify Credit 5.5% and 10.35% enriched-error stress test table is complete."""
    csv_path = _REPO_ROOT / "docs/tables/m6_credit_stress.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert len(df) == 24, f"Expected 24 rows (2 tiers x 3 classifiers x 4 conditions), got {len(df)}"
    assert set(df["stress_tier"]) == {"stress_5pct", "stress_10pct"}
    assert set(df["target_error_rate"]) == {"5.5%", "10.35%"}
    assert set(df["classifier"]) == {"hist_gb", "rf", "logreg"}
    assert set(df["condition"]) == {"dirty", "simple_reference", "contextguard_cleaned", "clean"}

    # Zero PENDING placeholders must remain
    assert not (df["roc_auc_mean"] == "PENDING_GPU_RUN").any()
    assert not (df["gap_closed_vs_dirty_pct"] == "PENDING_GPU_RUN").any()

    for tier, expected_err in [("stress_5pct", 5.5), ("stress_10pct", 10.35)]:
        sub = df[df["stress_tier"] == tier]
        err_rate = float(sub["actual_error_rate_pct"].iloc[0])
        def_rate = float(sub["default_rate_pct"].iloc[0])
        assert abs(err_rate - expected_err) < 0.05, f"{tier}: unexpected feature error rate {err_rate}"
        assert 6.5 <= def_rate <= 6.9, f"{tier}: default rate drifted to {def_rate}"


def test_m6_credit_trend_bootstrap():
    """Verify cross-tier 1,000-resample paired bootstrap table and valid CIs."""
    csv_path = _REPO_ROOT / "docs/tables/m6_credit_trend_bootstrap.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert len(df) == 6, f"Expected 6 rows (2 natural anchors x 3 classifiers), got {len(df)}"
    assert set(df["natural_anchor"]) == {"subset1", "subset2"}
    assert set(df["classifier"]) == {"hist_gb", "rf", "logreg"}
    assert (df["n_test"] == "30000").all()
    assert (df["n_seeds"] == "10").all()
    assert (df["n_bootstrap"] == "1000").all()

    for _, row in df.iterrows():
        d_low = float(row["diff_10_35_vs_2_6_ci_low"])
        d_mean = float(row["diff_10_35_vs_2_6_mean"])
        d_high = float(row["diff_10_35_vs_2_6_ci_high"])
        assert d_low <= d_mean <= d_high

        s_low = float(row["slope_per_1pct_ci_low"])
        s_mean = float(row["slope_per_1pct_mean"])
        s_high = float(row["slope_per_1pct_ci_high"])
        assert s_low <= s_mean <= s_high

    s2_hgb = df[(df["natural_anchor"] == "subset2") & (df["classifier"] == "hist_gb")].iloc[0]
    assert s2_hgb["diff_includes_zero"] == "False"
    assert s2_hgb["slope_includes_zero"] == "False"

    s1_rf = df[(df["natural_anchor"] == "subset1") & (df["classifier"] == "rf")].iloc[0]
    assert s1_rf["diff_includes_zero"] == "False"
    assert s1_rf["slope_includes_zero"] == "False"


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
        joined = "\n".join(df.astype(str).agg(",".join, axis=1).tolist())
        assert "@" not in joined, f"Unexpected email-like '@' character in {fname}"
        assert not re.search(r"\b\d{3}-\d{2}-\d{4}\b", joined), f"SSN-like pattern in {fname}"

    beers_yaml = demo_dir / "beers.yaml"
    assert beers_yaml.exists(), "Missing app/web/public/demo/beers.yaml"
    rules = yaml.safe_load(beers_yaml.read_text(encoding="utf-8"))
    beers_df = read_table((demo_dir / "beers_demo.csv").read_bytes(), "beers_demo.csv", max_bytes=5 * 1024 * 1024)
    rv = RepairValidator("beers", beers_df, rules=rules)
    assert "brewery_id" in rv.df.columns
    assert len(rv.cols) >= 5
    assert len(rv.rels) >= 1

    for unseen_name in ("soccer", "billionaire"):
        assert not (demo_dir / f"{unseen_name}.yaml").exists()
        assert not (_REPO_ROOT / f"configs/validation/{unseen_name}.yaml").exists()


def test_m6_docs_and_privacy_hygiene():
    """Verify M6 documentation matches CSV numbers and contains zero local paths or private metadata."""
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

    # Verify key numbers in jashan.md match m6_credit_significance.csv, m6_credit_stress.csv & m6_credit_trend_bootstrap.csv
    draft_text = (_REPO_ROOT / "docs/milestones/M6/drafts/jashan.md").read_text(encoding="utf-8")
    worklog_text = (_REPO_ROOT / "docs/milestones/M6/Milestone6_Worklog_Jashan.md").read_text(encoding="utf-8")
    user_guide_text = (_REPO_ROOT / "docs/USER_GUIDE.md").read_text(encoding="utf-8")
    third_party_text = (_REPO_ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
    data_card_text = (_REPO_ROOT / "docs/DATA_CARD.md").read_text(encoding="utf-8")

    sig_df = pd.read_csv(_REPO_ROOT / "docs/tables/m6_credit_significance.csv", dtype=str)
    stress_df = pd.read_csv(_REPO_ROOT / "docs/tables/m6_credit_stress.csv", dtype=str)
    trend_df = pd.read_csv(_REPO_ROOT / "docs/tables/m6_credit_trend_bootstrap.csv", dtype=str)

    s2_hgb = sig_df[(sig_df["subset_id"] == "subset2") & (sig_df["classifier"] == "hist_gb") & (sig_df["condition"] == "contextguard_cleaned")].iloc[0]
    assert s2_hgb["roc_auc_mean"] in draft_text
    st10_rf = stress_df[(stress_df["stress_tier"] == "stress_10pct") & (stress_df["classifier"] == "rf") & (stress_df["condition"] == "contextguard_cleaned")].iloc[0]
    assert st10_rf["roc_auc_mean"] in draft_text

    tr_s2_hgb = trend_df[(trend_df["natural_anchor"] == "subset2") & (trend_df["classifier"] == "hist_gb")].iloc[0]
    assert f"{float(tr_s2_hgb['slope_per_1pct_mean']):+.6f}" in draft_text

    # Verify M6 review fixes across docs
    assert "Safe mode" in user_guide_text
    assert "Review only" not in user_guide_text
    assert "Review only" not in data_card_text
    assert "Apply the repairs that passed the gate" in user_guide_text
    assert "OpenDocument" in user_guide_text
    assert "Parquet" in user_guide_text
    assert "uses the first sheet that has data" in user_guide_text
    assert "should use **Safe mode**" in data_card_text
    assert "$" not in user_guide_text
    assert "$" not in data_card_text

    assert "public figures' names, no private data" in third_party_text
    assert "generated with llama 3.1, see its licence" in third_party_text.lower()
    assert "generated with llama 3.1, see its licence" in data_card_text.lower()

    draft_plain = draft_text.replace("`", "").lower()
    assert "gain over dirty by error share" in draft_plain
    assert "a positive trend appears in only two of the four tree-model cases" in draft_plain
    assert "0.00109" in draft_text and "0.00224" in draft_text
    assert (
        "at the natural 2.6% rate the gain is small and does not repeat: hist_gb shows it on subset1 "
        "but not on subset2, and rf shows none. it is larger at 10.35%, where hist_gb and rf beat "
        "the dirty table, but hist_gb does not beat simple median fill."
    ) in draft_plain
    assert "the benefit appears only when errors are dense" not in draft_plain
    assert "the benefit appears only when errors are dense" not in worklog_text.lower()

    for cleaned_doc in (third_party_text, data_card_text, draft_text, worklog_text):
        lowered = cleaned_doc.lower()
        assert "zero-pii" not in lowered
        assert "zero pii" not in lowered
        assert "zero private pii" not in lowered
        assert "repairs non-missing numeric outliers" not in lowered
        assert "because numeric outliers are repaired" not in lowered
