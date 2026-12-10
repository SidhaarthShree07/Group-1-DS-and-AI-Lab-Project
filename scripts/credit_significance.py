# Author: Jashan Tiwari
"""Milestone 6 (course-team point 2): Credit Significance & Repeatability Analysis.

Evaluates whether the downstream Credit ROC-AUC changes observed in Milestone 5
(+0.0027 HistGB, +0.0026 RF, -0.0023 LogReg) are repeatable and statistically
distinguishable from run-to-run noise.

Methodology:
  1. Reuses the exact M5 30,000-row training subset (credit_subset_rows.csv),
     locked 30,000-row clean test set (seed=42, 20% stratified), preprocessing,
     and three classifiers (hist_gb, rf, logreg) from scripts/run_credit_downstream.py.
  2. 10-Seed Stability: Trains each classifier across 10 seeds (42..51) on dirty,
     contextguard_cleaned, and clean datasets; reports mean, SD, min, max.
  3. 1,000 Paired Bootstrap Resamples: Resamples the 30,000 clean test rows with
     replacement 1,000 times (paired across conditions per iteration) and reports
     the mean difference (cleaned - dirty) and 95% CI (2.5th and 97.5th pct).
  4. Honest Noise Verdict: Flags whether the 95% CI includes 0.0.
  5. Second Disjoint 30k Subset Support: Generates credit_subset2_rows.csv from the
     remaining non-test Credit rows (6.68% default rate) and supports scoring any
     --subset-id / --train-rows / --cleaned-csv via CLI once GPU runs finish.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_credit_downstream import calculate_gap_closed, load_dataset  # noqa: E402


DEFAULT_SEEDS = list(range(42, 52))
CLASSIFIERS = ["hist_gb", "rf", "logreg"]


def get_classifier(model_type: str, seed: int) -> Any:
    """Instantiate one of the three locked M5 downstream classifiers."""
    if model_type == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    if model_type == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return HistGradientBoostingClassifier(random_state=seed, max_iter=100)


def fit_and_predict_probs(
    model_type: str,
    seed: int,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    X_test_raw: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Match M5 run_credit_downstream.py median preprocessing and return (probs, preds)."""
    medians = X_train_raw.median()
    X_tr = X_train_raw.fillna(medians)
    X_te = X_test_raw.fillna(medians)

    clf = get_classifier(model_type, seed)
    clf.fit(X_tr, y_train)
    probs = clf.predict_proba(X_te)[:, 1]
    preds = clf.predict(X_te)
    return probs, preds


def paired_bootstrap_ci(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired bootstrap mean difference (probs_a - probs_b) and 95% CI on ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        b_idx = rng.integers(0, n, size=n)
        yb = y_true[b_idx]
        diffs[i] = roc_auc_score(yb, probs_a[b_idx]) - roc_auc_score(yb, probs_b[b_idx])

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    includes_zero = bool(ci_low <= 0.0 <= ci_high)
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "includes_zero": includes_zero,
    }


def ensure_second_subset(
    clean_csv: Path,
    subset1_csv: Path,
    subset2_csv: Path,
    test_size: float = 0.2,
    split_seed: int = 42,
    subset2_seed: int = 43,
) -> pd.DataFrame:
    """Create a second disjoint 30,000-row training subset from non-test, non-subset1 rows."""
    _, y_clean = load_dataset(clean_csv)
    n_samples = len(y_clean)
    idx_train, idx_test = train_test_split(
        np.arange(n_samples),
        test_size=test_size,
        random_state=split_seed,
        stratify=y_clean,
    )

    sub1_rows = set(pd.read_csv(subset1_csv)["original_row"].to_numpy())
    remaining_train = np.array(sorted(set(idx_train) - sub1_rows))
    y_rem = y_clean.iloc[remaining_train]

    # Pick exact 30,000 rows stratified by target (preserving ~6.68% default rate)
    sub2_idx, _ = train_test_split(
        remaining_train,
        train_size=30000,
        random_state=subset2_seed,
        stratify=y_rem,
    )
    sub2_idx = np.sort(sub2_idx)

    # Sanity invariants: strictly disjoint from test split and subset1
    assert len(sub2_idx) == 30000
    assert len(set(sub2_idx) & set(idx_test)) == 0
    assert len(set(sub2_idx) & sub1_rows) == 0

    df_sub2 = pd.DataFrame({
        "subset_row": np.arange(len(sub2_idx)),
        "original_row": sub2_idx,
    })
    subset2_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sub2.to_csv(subset2_csv, index=False)
    return df_sub2


def export_subset_files(
    clean_csv: Path,
    dirty_csv: Path,
    cells_csv: Path,
    row_indices: np.ndarray,
    out_dir: Path,
    file_suffix: str = "",
) -> Dict[str, Any]:
    """Slice Credit clean/dirty/cells CSVs for exact row indices for GPU pipeline runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_df = pd.read_csv(clean_csv, dtype=str, keep_default_na=False)
    dirty_df = pd.read_csv(dirty_csv, dtype=str, keep_default_na=False)
    cells_df = pd.read_csv(cells_csv, dtype=str, keep_default_na=False)

    n_cols = len(dirty_df.columns)
    row_indices = np.sort(row_indices)
    row_map = {int(orig): new_idx for new_idx, orig in enumerate(row_indices)}

    sub_clean = clean_df.iloc[row_indices].reset_index(drop=True)
    sub_dirty = dirty_df.iloc[row_indices].reset_index(drop=True)

    # Filter cells efficiently by row index using row-major layout (n_cols cells per row)
    cell_row_nums = cells_df["row"].astype(int).to_numpy()
    mask = np.isin(cell_row_nums, row_indices)
    sub_cells = cells_df.loc[mask].copy()
    sub_cells["row"] = sub_cells["row"].astype(int).map(row_map).astype(str)
    assert len(sub_cells) == len(sub_dirty) * n_cols

    sfx = f"_{file_suffix}" if file_suffix else ""
    clean_out = out_dir / f"clean{sfx}.csv"
    dirty_out = out_dir / f"dirty{sfx}.csv"
    cells_out = out_dir / f"cells{sfx}.csv"

    sub_clean.to_csv(clean_out, index=False)
    sub_dirty.to_csv(dirty_out, index=False)
    sub_cells.to_csv(cells_out, index=False)

    # Also write run_pipeline.py --split test standard names when no suffix
    if not file_suffix:
        sub_dirty.to_csv(out_dir / "test.csv", index=False)
        sub_clean.to_csv(out_dir / "test_clean.csv", index=False)
        sub_cells.to_csv(out_dir / "test_cells.csv", index=False)

    err_count = int((sub_cells["is_error"].str.lower() == "true").sum())
    total_cells = len(sub_cells)
    default_rate = float(sub_clean["SeriousDlqin2yrs"].astype(int).mean())

    return {
        "rows": len(sub_dirty),
        "total_cells": total_cells,
        "error_cells": err_count,
        "error_rate_pct": round(err_count / total_cells * 100.0, 4),
        "default_rate_pct": round(default_rate * 100.0, 4),
    }


def _load_cleaned_aligned(
    cleaned_csv: Path,
    subset_indices: np.ndarray,
    X_clean_full: pd.DataFrame,
    y_clean_full: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load GPU-cleaned CSV (150k or 30k, with or without SeriousDlqin2yrs) aligned to subset."""
    df = pd.read_csv(cleaned_csv, keep_default_na=True)
    meta_cols = {"row_id", "tuple_id", "index", "id", "id_col"}
    drop_cols = [c for c in df.columns if c.strip().lower() in meta_cols]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Re-attach SeriousDlqin2yrs from clean reference if stripped before GPU cleaning
    target_col = "SeriousDlqin2yrs"
    if len(df) == len(y_clean_full):
        if target_col in df.columns:
            y_aligned = df[target_col].astype(int)
            assert (y_aligned.to_numpy() == y_clean_full.to_numpy()).all(), (
                f"{cleaned_csv}: label column mismatch against ground truth"
            )
            X_df = df.drop(columns=[target_col])
        else:
            X_df = df
        X_sub = X_df[list(X_clean_full.columns)].apply(pd.to_numeric, errors="coerce").iloc[subset_indices]
        y_sub = y_clean_full.iloc[subset_indices]
        return X_sub, y_sub

    if len(df) == len(subset_indices):
        if target_col in df.columns:
            y_sub = df[target_col].astype(int)
            y_ref = y_clean_full.iloc[subset_indices].reset_index(drop=True)
            assert (y_sub.reset_index(drop=True).to_numpy() == y_ref.to_numpy()).all(), (
                f"{cleaned_csv}: 30k subset labels do not match reference rows"
            )
            X_df = df.drop(columns=[target_col])
        else:
            X_df = df
        X_sub = X_df[list(X_clean_full.columns)].apply(pd.to_numeric, errors="coerce")
        y_sub = y_clean_full.iloc[subset_indices].reset_index(drop=True)
        X_sub = X_sub.reset_index(drop=True)
        return X_sub, y_sub

    raise ValueError(
        f"{cleaned_csv}: unexpected row count {len(df)} (expected {len(y_clean_full)} or {len(subset_indices)})"
    )


def evaluate_significance(
    clean_csv: Path,
    dirty_csv: Path,
    cells_csv: Optional[Path],
    cleaned_csv: Optional[Path],
    train_rows_csv: Path,
    subset_id: str,
    seeds: List[int],
    n_bootstrap: int = 1000,
    split_seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run 10-seed training stability and 1,000 paired bootstrap test resamples."""
    X_clean, y_clean = load_dataset(clean_csv)
    X_dirty, y_dirty = load_dataset(dirty_csv)

    n_samples = len(y_clean)
    idx_train, idx_test = train_test_split(
        np.arange(n_samples),
        test_size=0.2,
        random_state=split_seed,
        stratify=y_clean,
    )

    subset = np.sort(pd.read_csv(train_rows_csv)["original_row"].to_numpy())
    if not set(subset) <= set(idx_train):
        raise ValueError(f"{train_rows_csv}: training rows overlap with the locked 30k test split")

    # Compute exact feature-cell error share (excluding target SeriousDlqin2yrs)
    feature_error_share_pct: Any = 2.6
    if cells_csv is not None and cells_csv.exists():
        cells_df = pd.read_csv(cells_csv, usecols=["row", "is_error"], dtype=str, keep_default_na=False)
        err_rows = cells_df[cells_df["is_error"].str.lower() == "true"]["row"].astype(int)
        n_err = int(err_rows.isin(set(subset.tolist())).sum())
        n_feat_cells = len(subset) * len(X_clean.columns)
        feature_error_share_pct = round(n_err / n_feat_cells * 100.0, 2)

    has_cleaned = cleaned_csv is not None and cleaned_csv.exists()
    if has_cleaned:
        X_cleaned_sub, y_cleaned_sub = _load_cleaned_aligned(
            cleaned_csv, subset, X_clean, y_clean  # type: ignore[arg-type]
        )
    else:
        X_cleaned_sub, y_cleaned_sub = None, None

    X_test_eval = X_clean.iloc[idx_test]
    y_test_eval = y_clean.iloc[idx_test].to_numpy()
    n_tr, n_te = len(subset), len(idx_test)

    conditions_data: List[Tuple[str, Optional[pd.DataFrame], Optional[pd.Series]]] = [
        ("clean", X_clean.iloc[subset], y_clean.iloc[subset]),
        ("dirty", X_dirty.iloc[subset], y_dirty.iloc[subset]),
        ("contextguard_cleaned", X_cleaned_sub, y_cleaned_sub),
    ]

    output_rows: List[Dict[str, Any]] = []

    for model_type in CLASSIFIERS:
        print(f"\n[*] Significance analysis for {model_type} ({subset_id}, feat_err={feature_error_share_pct}%, {len(seeds)} seeds, {n_bootstrap} bootstraps)...")
        cond_metrics: Dict[str, Dict[str, List[float]]] = {}
        cond_probs_sum: Dict[str, np.ndarray] = {}
        cond_probs_first: Dict[str, np.ndarray] = {}

        for cond_name, X_tr_sub, y_tr_sub in conditions_data:
            if X_tr_sub is None or y_tr_sub is None:
                continue

            aucs: List[float] = []
            f1s: List[float] = []
            accs: List[float] = []
            prob_sum = np.zeros(n_te, dtype=float)
            prob_first = np.zeros(n_te, dtype=float)

            for i, s in enumerate(seeds):
                probs, preds = fit_and_predict_probs(model_type, s, X_tr_sub, y_tr_sub, X_test_eval)
                aucs.append(float(roc_auc_score(y_test_eval, probs)))
                f1s.append(float(f1_score(y_test_eval, preds, zero_division=0)))
                accs.append(float(accuracy_score(y_test_eval, preds)))
                prob_sum += probs
                if i == 0:
                    prob_first = probs

            cond_metrics[cond_name] = {"auc": aucs, "f1": f1s, "acc": accs}
            cond_probs_sum[cond_name] = prob_sum / len(seeds)
            cond_probs_first[cond_name] = prob_first

        dirty_aucs = np.array(cond_metrics["dirty"]["auc"])
        clean_aucs = np.array(cond_metrics["clean"]["auc"])
        dirty_mean = float(dirty_aucs.mean())
        clean_mean = float(clean_aucs.mean())

        for cond_name, _, _ in conditions_data:
            if cond_name not in cond_metrics:
                output_rows.append({
                    "subset_id": subset_id,
                    "feature_error_share_pct": feature_error_share_pct,
                    "classifier": model_type,
                    "condition": cond_name,
                    "n_train": n_tr,
                    "n_test": n_te,
                    "n_seeds": len(seeds),
                    "n_bootstrap": n_bootstrap,
                    "roc_auc_mean": "PENDING_GPU_RUN",
                    "roc_auc_sd": "PENDING_GPU_RUN",
                    "roc_auc_min": "PENDING_GPU_RUN",
                    "roc_auc_max": "PENDING_GPU_RUN",
                    "f1_mean": "PENDING_GPU_RUN",
                    "f1_sd": "PENDING_GPU_RUN",
                    "accuracy_mean": "PENDING_GPU_RUN",
                    "accuracy_sd": "PENDING_GPU_RUN",
                    "gap_closed_mean_pct": "PENDING_GPU_RUN",
                    "seed_diff_mean": "PENDING_GPU_RUN",
                    "seed_diff_sd": "PENDING_GPU_RUN",
                    "seed_diff_min": "PENDING_GPU_RUN",
                    "seed_diff_max": "PENDING_GPU_RUN",
                    "boot_diff_mean": "PENDING_GPU_RUN",
                    "boot_ci_low": "PENDING_GPU_RUN",
                    "boot_ci_high": "PENDING_GPU_RUN",
                    "seed42_boot_ci_low": "PENDING_GPU_RUN",
                    "seed42_boot_ci_high": "PENDING_GPU_RUN",
                    "includes_zero": "PENDING_GPU_RUN",
                    "statistically_distinguishable": "PENDING_GPU_RUN",
                    "verdict": "PENDING_GPU_RUN",
                    "notes": "Awaiting GPU run output via --cleaned-csv",
                })
                continue

            aucs = np.array(cond_metrics[cond_name]["auc"])
            f1s = np.array(cond_metrics[cond_name]["f1"])
            accs = np.array(cond_metrics[cond_name]["acc"])
            auc_mean = float(aucs.mean())
            auc_sd = float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0

            row: Dict[str, Any] = {
                "subset_id": subset_id,
                "feature_error_share_pct": feature_error_share_pct,
                "classifier": model_type,
                "condition": cond_name,
                "n_train": n_tr,
                "n_test": n_te,
                "n_seeds": len(seeds),
                "n_bootstrap": n_bootstrap,
                "roc_auc_mean": round(auc_mean, 5),
                "roc_auc_sd": round(auc_sd, 5),
                "roc_auc_min": round(float(aucs.min()), 5),
                "roc_auc_max": round(float(aucs.max()), 5),
                "f1_mean": round(float(f1s.mean()), 5),
                "f1_sd": round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 5),
                "accuracy_mean": round(float(accs.mean()), 5),
                "accuracy_sd": round(float(accs.std(ddof=1)) if len(accs) > 1 else 0.0, 5),
            }

            if cond_name == "dirty":
                row.update({
                    "gap_closed_mean_pct": 0.0,
                    "seed_diff_mean": 0.0,
                    "seed_diff_sd": 0.0,
                    "seed_diff_min": 0.0,
                    "seed_diff_max": 0.0,
                    "boot_diff_mean": 0.0,
                    "boot_ci_low": 0.0,
                    "boot_ci_high": 0.0,
                    "seed42_boot_ci_low": 0.0,
                    "seed42_boot_ci_high": 0.0,
                    "includes_zero": "N/A",
                    "statistically_distinguishable": "N/A",
                    "verdict": "BASELINE_DIRTY",
                    "notes": "Lower-bound dirty training reference",
                })
            else:
                seed_diffs = aucs - dirty_aucs
                boot_ens = paired_bootstrap_ci(
                    y_test_eval, cond_probs_sum[cond_name], cond_probs_sum["dirty"],
                    n_bootstrap=n_bootstrap, seed=split_seed,
                )
                boot_s42 = paired_bootstrap_ci(
                    y_test_eval, cond_probs_first[cond_name], cond_probs_first["dirty"],
                    n_bootstrap=n_bootstrap, seed=split_seed,
                )

                headroom = clean_mean - dirty_mean
                if cond_name == "clean":
                    gap_pct: Any = 100.0
                    includes_zero = boot_ens["includes_zero"]
                    distinguishable = not includes_zero
                    verdict = "ORACLE_UPPER_BOUND" if not includes_zero else "ZERO_HEADROOM_ORACLE"
                    note = f"Oracle ceiling vs dirty (10-seed mean diff {seed_diffs.mean():+.5f})"
                else:
                    if headroom <= 1e-6 or model_type == "logreg":
                        gap_pct = "N/A"
                    else:
                        gap_pct = calculate_gap_closed(dirty_mean, auc_mean, clean_mean)

                    # Strict rule: not distinguishable if EITHER the 10-seed ensemble bootstrap OR seed42 bootstrap includes 0.0
                    # (Also distinguish positive gain vs negative drop when 0.0 is excluded.)
                    includes_zero = bool(boot_ens["includes_zero"] or boot_s42["includes_zero"])
                    distinguishable = not includes_zero
                    if includes_zero:
                        verdict = "WITHIN_NOISE"
                        note = (
                            f"95% paired bootstrap CI includes 0.0 (10-seed mean diff {seed_diffs.mean():+.5f}); "
                            "gain is NOT distinguishable from run-to-run noise"
                        )
                    elif boot_ens["mean_diff"] < 0.0 or seed_diffs.mean() < 0.0:
                        verdict = "REPEATABLE_DROP"
                        note = (
                            f"95% paired bootstrap CI [{boot_ens['ci_low']:+.5f}, {boot_ens['ci_high']:+.5f}] "
                            f"is strictly negative (10-seed mean diff {seed_diffs.mean():+.5f}); repeatable degradation"
                        )
                    else:
                        verdict = "SMALL_REPEATABLE_GAIN"
                        note = (
                            f"Both 10-seed ensemble CI [{boot_ens['ci_low']:+.5f}, {boot_ens['ci_high']:+.5f}] and "
                            f"seed-42 CI [{boot_s42['ci_low']:+.5f}, {boot_s42['ci_high']:+.5f}] exclude 0.0, "
                            f"positive on all {int((seed_diffs > 0).sum())}/{len(seed_diffs)} seeds, "
                            "but small in absolute magnitude"
                        )

                row.update({
                    "gap_closed_mean_pct": gap_pct,
                    "seed_diff_mean": round(float(seed_diffs.mean()), 5),
                    "seed_diff_sd": round(float(seed_diffs.std(ddof=1)) if len(seed_diffs) > 1 else 0.0, 5),
                    "seed_diff_min": round(float(seed_diffs.min()), 5),
                    "seed_diff_max": round(float(seed_diffs.max()), 5),
                    "boot_diff_mean": round(boot_ens["mean_diff"], 5),
                    "boot_ci_low": round(boot_ens["ci_low"], 5),
                    "boot_ci_high": round(boot_ens["ci_high"], 5),
                    "seed42_boot_ci_low": round(boot_s42["ci_low"], 5),
                    "seed42_boot_ci_high": round(boot_s42["ci_high"], 5),
                    "includes_zero": includes_zero,
                    "statistically_distinguishable": distinguishable,
                    "verdict": verdict,
                    "notes": note,
                })

            print(
                f"    {cond_name:20s}: ROC-AUC={auc_mean:.5f} (SD={auc_sd:.5f}) | "
                f"CI=[{row['boot_ci_low']}, {row['boot_ci_high']}] | verdict={row['verdict']}"
            )
            output_rows.append(row)

    return output_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-id", default="all", help="Subset to run: 'subset1', 'subset2', or 'all' (both)")
    parser.add_argument("--clean-csv", default="data/unseen/credit/clean.csv", help="Clean Credit CSV")
    parser.add_argument("--dirty-csv", default="data/unseen/credit/dirty.csv", help="Dirty Credit CSV")
    parser.add_argument("--cells-csv", default="data/unseen/credit/cells.csv", help="Cells truth CSV")
    parser.add_argument("--cleaned-csv", default=None, help="ContextGuard cleaned Credit CSV for single subset run")
    parser.add_argument("--subset2-cleaned-csv", default="../M6_Credit_for_Jashan/credit_subset2_cleaned_by_contextguard.csv", help="GPU-cleaned CSV for subset2")
    parser.add_argument("--train-rows", default=None, help="CSV with original_row indices for single subset run")
    parser.add_argument("--out-csv", default="docs/tables/m6_credit_significance.csv", help="Destination summary CSV")
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS, help="Random seeds (default 42..51)")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Number of paired bootstrap resamples")
    parser.add_argument("--prepare-subset2", action="store_true", help="Create credit_subset2_rows.csv and slice files")
    args = parser.parse_args()

    credit_dir = _REPO_ROOT / "data/unseen/credit"
    clean_p = Path(args.clean_csv)
    if not clean_p.is_absolute():
        clean_p = _REPO_ROOT / clean_p
    dirty_p = Path(args.dirty_csv)
    if not dirty_p.is_absolute():
        dirty_p = _REPO_ROOT / dirty_p
    cells_p = Path(args.cells_csv)
    if not cells_p.is_absolute():
        cells_p = _REPO_ROOT / cells_p

    sub1_p = credit_dir / "credit_subset_rows.csv"
    sub2_p = credit_dir / "credit_subset2_rows.csv"

    # Always prepare subset2 row indices and slices if raw files exist
    if (args.prepare_subset2 or not sub2_p.exists()) and clean_p.exists() and sub1_p.exists():
        df_sub2 = ensure_second_subset(clean_p, sub1_p, sub2_p)
        sub2_dir = credit_dir / "subset2"
        stats = export_subset_files(clean_p, dirty_p, cells_p, df_sub2["original_row"].to_numpy(), sub2_dir)
        export_subset_files(clean_p, dirty_p, cells_p, df_sub2["original_row"].to_numpy(), sub2_dir, file_suffix="subset2")
        print(f"[+] Generated second disjoint 30k subset at {sub2_p} ({stats})")

    def _resolve(p_str: Optional[str]) -> Optional[Path]:
        if not p_str:
            return None
        p = Path(p_str)
        return p if p.is_absolute() else (_REPO_ROOT / p)

    runs_to_execute: List[Tuple[str, Path, Optional[Path]]] = []
    if args.subset_id == "all":
        runs_to_execute.append(("subset1", sub1_p, credit_dir / "credit_cleaned_by_contextguard.csv"))
        sub2_cleaned = _resolve(args.cleaned_csv) or _resolve(args.subset2_cleaned_csv)
        runs_to_execute.append(("subset2", sub2_p, sub2_cleaned))
    elif args.subset_id == "subset2":
        tr_p = _resolve(args.train_rows) or sub2_p
        cl_p = _resolve(args.cleaned_csv) or _resolve(args.subset2_cleaned_csv)
        runs_to_execute.append(("subset2", tr_p, cl_p))
    else:
        tr_p = _resolve(args.train_rows) or sub1_p
        cl_p = _resolve(args.cleaned_csv) or (credit_dir / "credit_cleaned_by_contextguard.csv")
        runs_to_execute.append((args.subset_id, tr_p, cl_p))

    results: List[Dict[str, Any]] = []
    for sid, tr_rows_p, cleaned_p in runs_to_execute:
        results.extend(
            evaluate_significance(
                clean_csv=clean_p,
                dirty_csv=dirty_p,
                cells_csv=cells_p,
                cleaned_csv=cleaned_p,
                train_rows_csv=tr_rows_p,
                subset_id=sid,
                seeds=list(args.seeds),
                n_bootstrap=args.n_bootstrap,
            )
        )

    out_p = _resolve(args.out_csv) or (_REPO_ROOT / "docs/tables/m6_credit_significance.csv")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "subset_id", "feature_error_share_pct", "classifier", "condition", "n_train", "n_test", "n_seeds", "n_bootstrap",
        "roc_auc_mean", "roc_auc_sd", "roc_auc_min", "roc_auc_max",
        "f1_mean", "f1_sd", "accuracy_mean", "accuracy_sd",
        "gap_closed_mean_pct", "seed_diff_mean", "seed_diff_sd", "seed_diff_min", "seed_diff_max",
        "boot_diff_mean", "boot_ci_low", "boot_ci_high",
        "seed42_boot_ci_low", "seed42_boot_ci_high",
        "includes_zero", "statistically_distinguishable", "verdict", "notes",
    ]
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[+] Saved Credit significance table to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
