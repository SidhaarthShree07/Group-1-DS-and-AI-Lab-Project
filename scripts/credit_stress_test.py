# Author: Jashan Tiwari
"""Milestone 6 (course-team point 2b): Credit Error-Rate Stress Test (5% and 10% Real Errors).

Builds two enriched-error 30,000-row Credit training subsets (~5% and ~10% real
cell error rates) by selecting real error-containing rows from the non-test Credit
pool (NO synthetic errors injected), while keeping the target default rate locked
at ~6.68% and the 30,000-row clean test split strictly disjoint.

Evaluates four training conditions at each error rate across all three classifiers
(hist_gb, rf, logreg) on the same 30,000 clean test rows with 10 training seeds
(42..51) and 1,000 paired bootstrap resamples:
  1. dirty: raw corrupted training subset (native NaN handling for HistGB)
  2. contextguard_cleaned: ContextGuard GPU output (--cleaned-5pct-csv / --cleaned-10pct-csv;
     recorded cleanly as PENDING_GPU_RUN if not yet supplied)
  3. clean: ground-truth clean oracle upper bound
  4. simple_reference: dirty empty cells filled with training column median
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.credit_significance import (  # noqa: E402
    CLASSIFIERS,
    DEFAULT_SEEDS,
    _load_cleaned_aligned,
    export_subset_files,
    fit_and_predict_probs,
    get_classifier,
    paired_bootstrap_ci,
)
from scripts.run_credit_downstream import TARGET_COL, calculate_gap_closed, load_dataset  # noqa: E402


def _select_stratified_error_rows(
    df_pool: pd.DataFrame,
    target_rows: int,
    target_error_cells: int,
    seed: int = 42,
) -> np.ndarray:
    """Select unique rows matching target_rows and target_error_cells without changing default rate."""
    rng = np.random.default_rng(seed)

    # Separate rows with errors (n_err >= 1) and error-free rows (n_err == 0)
    err_rows = df_pool[df_pool["n_err"] > 0].copy()
    clean_rows = df_pool[df_pool["n_err"] == 0].copy()

    # Shuffle reproducibly within strata before greedy/probabilistic selection
    err_perm = err_rows.iloc[rng.permutation(len(err_rows))].reset_index(drop=True)
    clean_perm = clean_rows.iloc[rng.permutation(len(clean_rows))].reset_index(drop=True)

    # Sort error rows descending if needed to guarantee enough error mass, or pick multi-error first
    # while randomizing tie order
    err_sorted = err_perm.sort_values("n_err", ascending=False, kind="mergesort").reset_index(drop=True)

    selected: List[int] = []
    cur_err = 0

    # First pass: pick multi-error rows first if target_error_cells requires high density,
    # otherwise draw randomly from error rows until hitting error budget.
    max_possible_err = int(err_sorted.head(target_rows)["n_err"].sum())
    if target_error_cells >= max_possible_err:
        take_err = min(target_rows, len(err_sorted))
        chosen_err = err_sorted.iloc[:take_err]
        selected.extend(chosen_err["row"].tolist())
        cur_err = int(chosen_err["n_err"].sum())
    else:
        # Take randomized order of error rows so 1-error vs 2-error mix stays realistic
        for _, r in err_perm.iterrows():
            if len(selected) >= target_rows:
                break
            rem_slots = target_rows - len(selected)
            if cur_err + int(r["n_err"]) <= target_error_cells:
                selected.append(int(r["row"]))
                cur_err += int(r["n_err"])
            if cur_err >= target_error_cells:
                break

        # If randomized 1-error draws leave a slight shortfall, upgrade clean slots with 2-error/3-error rows
        if cur_err < target_error_cells:
            used_set = set(selected)
            unused_multi = err_sorted[~err_sorted["row"].isin(used_set)]
            for _, r in unused_multi.iterrows():
                if len(selected) >= target_rows or cur_err >= target_error_cells:
                    break
                selected.append(int(r["row"]))
                cur_err += int(r["n_err"])

    # Fill remaining row slots from clean (0-error) pool
    need_clean = target_rows - len(selected)
    if need_clean > 0:
        if need_clean > len(clean_perm):
            raise ValueError(f"Not enough 0-error rows ({len(clean_perm)}) to fill {need_clean} slots")
        selected.extend(clean_perm.iloc[:need_clean]["row"].astype(int).tolist())

    return np.sort(np.array(selected, dtype=int))


def build_stress_subsets(
    clean_csv: Path,
    dirty_csv: Path,
    cells_csv: Path,
    credit_dir: Path,
    split_seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Build 5% and ~10% enriched-error 30k subsets preserving 6.68% default rate."""
    clean_df = pd.read_csv(clean_csv, dtype=str, keep_default_na=False)
    y_all = clean_df[TARGET_COL].astype(int).to_numpy()
    n_cols = len(clean_df.columns)
    n_samples = len(y_all)

    idx_train, idx_test = train_test_split(
        np.arange(n_samples),
        test_size=0.2,
        random_state=split_seed,
        stratify=y_all,
    )
    test_set = set(idx_test.tolist())

    cells_df = pd.read_csv(cells_csv, keep_default_na=False)
    err_mask = cells_df["is_error"].astype(str).str.lower() == "true"
    err_per_row = cells_df.loc[err_mask].groupby(cells_df.loc[err_mask, "row"].astype(int)).size()

    df_pool = pd.DataFrame({
        "row": idx_train,
        "y": y_all[idx_train],
        "n_err": err_per_row.reindex(idx_train, fill_value=0).to_numpy(),
    })

    # Exact target class counts in 30,000 rows matching 6.68% overall default rate
    # (30000 * 10026 / 150000 = 2005.2 -> 2005 positives, matching 6.6833%)
    n_pos_target = int(round(30000 * float(y_all.mean())))
    n_neg_target = 30000 - n_pos_target

    pool_pos = df_pool[df_pool["y"] == 1].copy()
    pool_neg = df_pool[df_pool["y"] == 0].copy()

    specs = [
        ("stress_5pct", 0.05, 101),
        ("stress_10pct", 0.10, 202),
    ]

    summary: Dict[str, Dict[str, Any]] = {}
    for name, target_rate, seed_offset in specs:
        # Balance error rate evenly across y=1 and y=0 so error prevalence does not leak y
        pos_err_target = int(round(n_pos_target * n_cols * target_rate))
        neg_err_target = int(round(n_neg_target * n_cols * target_rate))

        sel_pos = _select_stratified_error_rows(pool_pos, n_pos_target, pos_err_target, seed=split_seed + seed_offset)
        sel_neg = _select_stratified_error_rows(pool_neg, n_neg_target, neg_err_target, seed=split_seed + seed_offset + 1)

        chosen_rows = np.sort(np.concatenate([sel_pos, sel_neg]))
        assert len(chosen_rows) == 30000
        assert len(set(chosen_rows.tolist())) == 30000, f"{name}: duplicate rows detected"
        assert len(set(chosen_rows.tolist()) & test_set) == 0, f"{name}: overlap with locked 30k test set"

        sub_dir = credit_dir / name
        stats = export_subset_files(clean_csv, dirty_csv, cells_csv, chosen_rows, sub_dir)
        pd.DataFrame({
            "subset_row": np.arange(len(chosen_rows)),
            "original_row": chosen_rows,
        }).to_csv(sub_dir / "row_map.csv", index=False)

        feature_cells = len(chosen_rows) * (n_cols - 1)
        stats["feature_error_rate_pct"] = round(stats["error_cells"] / feature_cells * 100.0, 4)
        summary[name] = stats
        print(
            f"[+] Exported {name} to {sub_dir}: rows={stats['rows']}, "
            f"error_cells={stats['error_cells']} ({stats['error_rate_pct']:.2f}% all cells / "
            f"{stats['feature_error_rate_pct']:.2f}% feature cells), "
            f"default_rate={stats['default_rate_pct']:.2f}%"
        )

    return summary


def _fit_predict_condition(
    model_type: str,
    condition: str,
    seed: int,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    X_test_clean: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train classifier on dirty/simple_reference/cleaned/clean and score clean test split.

    For `dirty` and `contextguard_cleaned` under `hist_gb`, raw/remaining NaNs are passed
    directly so HistGB uses its native missing-value splitting without mixing in column-median
    imputation (isolated in `simple_reference`). For `rf` and `logreg` (which cannot ingest
    NaNs natively), training column medians fill NaNs.
    """
    if condition in ("dirty", "contextguard_cleaned") and model_type == "hist_gb":
        X_tr = X_train_raw
        X_te = X_test_clean
    else:
        medians = X_train_raw.median()
        X_tr = X_train_raw.fillna(medians)
        X_te = X_test_clean.fillna(medians)

    clf = get_classifier(model_type, seed)
    clf.fit(X_tr, y_train)
    probs = clf.predict_proba(X_te)[:, 1]
    preds = clf.predict(X_te)
    return probs, preds


def evaluate_stress_subset(
    stress_label: str,
    target_rate_label: str,
    stress_dir: Path,
    clean_full_csv: Path,
    cleaned_csv: Optional[Path],
    seeds: List[int],
    n_bootstrap: int = 1000,
    split_seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run all 4 conditions across all 3 classifiers on one stress subset."""
    X_full_clean, y_full_clean = load_dataset(clean_full_csv)
    n_samples = len(y_full_clean)
    _, idx_test = train_test_split(
        np.arange(n_samples),
        test_size=0.2,
        random_state=split_seed,
        stratify=y_full_clean,
    )
    X_test_eval = X_full_clean.iloc[idx_test]
    y_test_eval = y_full_clean.iloc[idx_test].to_numpy()

    X_sub_clean, y_sub_clean = load_dataset(stress_dir / "clean.csv")
    X_sub_dirty, y_sub_dirty = load_dataset(stress_dir / "dirty.csv")

    cells_df = pd.read_csv(stress_dir / "cells.csv", dtype=str, keep_default_na=False)
    err_cells = int((cells_df["is_error"].str.lower() == "true").sum())
    # Count feature-cell error share over the 10 cleanable feature columns (excluding SeriousDlqin2yrs)
    n_feature_cells = len(X_sub_clean) * len(X_sub_clean.columns)
    actual_err_pct = round(err_cells / n_feature_cells * 100.0, 2)
    default_pct = round(float(y_sub_clean.mean()) * 100.0, 4)

    has_cleaned = cleaned_csv is not None and cleaned_csv.exists()
    if has_cleaned:
        row_map_csv = stress_dir / "row_map.csv"
        orig_rows = pd.read_csv(row_map_csv)["original_row"].to_numpy()
        X_sub_cleaned, y_sub_cleaned = _load_cleaned_aligned(
            cleaned_csv, orig_rows, X_full_clean, y_full_clean  # type: ignore[arg-type]
        )
        assert (y_sub_cleaned.to_numpy() == y_sub_clean.to_numpy()).all(), (
            f"{cleaned_csv}: aligned labels do not match {stress_dir / 'clean.csv'}"
        )
    else:
        X_sub_cleaned, y_sub_cleaned = None, None

    conditions: List[Tuple[str, Optional[pd.DataFrame], Optional[pd.Series]]] = [
        ("dirty", X_sub_dirty, y_sub_dirty),
        ("simple_reference", X_sub_dirty, y_sub_dirty),
        ("contextguard_cleaned", X_sub_cleaned, y_sub_cleaned),
        ("clean", X_sub_clean, y_sub_clean),
    ]

    rows_out: List[Dict[str, Any]] = []
    n_tr, n_te = len(y_sub_clean), len(y_test_eval)

    for model_type in CLASSIFIERS:
        print(f"\n[*] Stress test ({stress_label}, actual_err={actual_err_pct:.2f}%): {model_type}...")
        metrics_by_cond: Dict[str, Dict[str, List[float]]] = {}
        probs_sum: Dict[str, np.ndarray] = {}

        for cond_name, X_src, y_src in conditions:
            if X_src is None or y_src is None:
                continue

            aucs, f1s, accs = [], [], []
            p_acc = np.zeros(n_te, dtype=float)
            for s in seeds:
                probs, preds = _fit_predict_condition(model_type, cond_name, s, X_src, y_src, X_test_eval)
                aucs.append(float(roc_auc_score(y_test_eval, probs)))
                f1s.append(float(f1_score(y_test_eval, preds, zero_division=0)))
                accs.append(float(accuracy_score(y_test_eval, preds)))
                p_acc += probs

            metrics_by_cond[cond_name] = {"auc": aucs, "f1": f1s, "acc": accs}
            probs_sum[cond_name] = p_acc / len(seeds)

        dirty_aucs = np.array(metrics_by_cond["dirty"]["auc"])
        dirty_mean = float(dirty_aucs.mean())
        clean_mean = float(np.mean(metrics_by_cond["clean"]["auc"]))
        ref_mean = float(np.mean(metrics_by_cond["simple_reference"]["auc"]))

        for cond_name, _, _ in conditions:
            if cond_name not in metrics_by_cond:
                rows_out.append({
                    "stress_tier": stress_label,
                    "target_error_rate": target_rate_label,
                    "actual_error_rate_pct": actual_err_pct,
                    "default_rate_pct": default_pct,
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
                    "accuracy_mean": "PENDING_GPU_RUN",
                    "gap_closed_vs_dirty_pct": "PENDING_GPU_RUN",
                    "diff_vs_dirty_mean": "PENDING_GPU_RUN",
                    "boot_vs_dirty_ci_low": "PENDING_GPU_RUN",
                    "boot_vs_dirty_ci_high": "PENDING_GPU_RUN",
                    "diff_vs_median_ref": "PENDING_GPU_RUN",
                    "boot_vs_ref_ci_low": "PENDING_GPU_RUN",
                    "boot_vs_ref_ci_high": "PENDING_GPU_RUN",
                    "includes_zero_vs_dirty": "PENDING_GPU_RUN",
                    "includes_zero_vs_ref": "PENDING_GPU_RUN",
                    "notes": "PENDING_GPU_RUN: awaiting GPU run output for enriched stress subset",
                })
                continue

            aucs = np.array(metrics_by_cond[cond_name]["auc"])
            f1s = np.array(metrics_by_cond[cond_name]["f1"])
            accs = np.array(metrics_by_cond[cond_name]["acc"])
            auc_mean = float(aucs.mean())
            auc_sd = float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0

            row: Dict[str, Any] = {
                "stress_tier": stress_label,
                "target_error_rate": target_rate_label,
                "actual_error_rate_pct": actual_err_pct,
                "default_rate_pct": default_pct,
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
                "accuracy_mean": round(float(accs.mean()), 5),
            }

            if cond_name == "dirty":
                row.update({
                    "gap_closed_vs_dirty_pct": 0.0,
                    "diff_vs_dirty_mean": 0.0,
                    "boot_vs_dirty_ci_low": 0.0,
                    "boot_vs_dirty_ci_high": 0.0,
                    "diff_vs_median_ref": round(auc_mean - ref_mean, 5),
                    "boot_vs_ref_ci_low": "N/A",
                    "boot_vs_ref_ci_high": "N/A",
                    "includes_zero_vs_dirty": "N/A",
                    "includes_zero_vs_ref": "N/A",
                    "notes": (
                        "Raw corrupted training set (native NaN handling for HistGB)"
                        if model_type == "hist_gb"
                        else "Raw corrupted training set (with required column-median fill for sklearn)"
                    ),
                })
            else:
                boot_dirty = paired_bootstrap_ci(
                    y_test_eval, probs_sum[cond_name], probs_sum["dirty"],
                    n_bootstrap=n_bootstrap, seed=split_seed,
                )
                boot_ref = paired_bootstrap_ci(
                    y_test_eval, probs_sum[cond_name], probs_sum["simple_reference"],
                    n_bootstrap=n_bootstrap, seed=split_seed,
                )
                headroom = clean_mean - dirty_mean
                if cond_name == "clean":
                    gap_pct: Any = 100.0
                    note = f"Clean oracle ceiling at {actual_err_pct:.2f}% error tier"
                elif cond_name == "simple_reference":
                    gap_pct = "N/A" if headroom <= 1e-6 or model_type == "logreg" else calculate_gap_closed(dirty_mean, auc_mean, clean_mean)
                    if model_type in ("rf", "logreg"):
                        note = "Identical to dirty because sklearn requires median imputation in both (outliers untouched)"
                    else:
                        note = "Simple baseline: empty cells filled with training column median (outliers untouched)"
                else:
                    gap_pct = "N/A" if headroom <= 1e-6 or model_type == "logreg" else calculate_gap_closed(dirty_mean, auc_mean, clean_mean)
                    note = f"ContextGuard output compared against dirty and simple median imputation"

                row.update({
                    "gap_closed_vs_dirty_pct": gap_pct,
                    "diff_vs_dirty_mean": round(auc_mean - dirty_mean, 5),
                    "boot_vs_dirty_ci_low": round(boot_dirty["ci_low"], 5),
                    "boot_vs_dirty_ci_high": round(boot_dirty["ci_high"], 5),
                    "diff_vs_median_ref": round(auc_mean - ref_mean, 5),
                    "boot_vs_ref_ci_low": round(boot_ref["ci_low"], 5) if cond_name != "simple_reference" else 0.0,
                    "boot_vs_ref_ci_high": round(boot_ref["ci_high"], 5) if cond_name != "simple_reference" else 0.0,
                    "includes_zero_vs_dirty": boot_dirty["includes_zero"],
                    "includes_zero_vs_ref": boot_ref["includes_zero"] if cond_name != "simple_reference" else "N/A",
                    "notes": note,
                })

            print(
                f"    {cond_name:20s}: ROC-AUC={auc_mean:.5f} (SD={auc_sd:.5f}) | "
                f"vs dirty=[{row['boot_vs_dirty_ci_low']}, {row['boot_vs_dirty_ci_high']}]"
            )
            rows_out.append(row)

    return rows_out


def compute_cross_tier_trend_bootstrap(
    clean_full_csv: Path,
    dirty_full_csv: Path,
    subset1_rows_csv: Path,
    subset1_cleaned_csv: Path,
    subset2_rows_csv: Path,
    subset2_cleaned_csv: Optional[Path],
    stress5_dir: Path,
    stress5_cleaned_csv: Optional[Path],
    stress10_dir: Path,
    stress10_cleaned_csv: Optional[Path],
    out_csv: Path,
    seeds: List[int] = DEFAULT_SEEDS,
    n_bootstrap: int = 1000,
    split_seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run a 1,000-iteration paired bootstrap across all three error-share tiers (2.6%, 5.5%, 10.35%).

    Every tier is scored on the identical 30,000-row clean test split in each bootstrap iteration.
    Computes both:
      - High-vs-natural gain difference: gain@10.35% - gain@2.6% (for both subset1 and subset2 anchors)
      - OLS linear trend slope across x = [2.6, 5.5, 10.35] (ROC-AUC gain change per +1% error share)
    with 95% confidence intervals (2.5th and 97.5th bootstrap percentiles).
    """
    X_full_clean, y_full_clean = load_dataset(clean_full_csv)
    X_full_dirty, y_full_dirty = load_dataset(dirty_full_csv)
    _, idx_test = train_test_split(
        np.arange(len(y_full_clean)),
        test_size=0.2,
        random_state=split_seed,
        stratify=y_full_clean,
    )
    X_test_eval = X_full_clean.iloc[idx_test]
    y_test_eval = y_full_clean.iloc[idx_test].to_numpy()
    n_te = len(y_test_eval)

    # Helper to gather 10-seed ensemble probabilities per tier
    def _collect_tier_probs(
        X_tr_dirty: pd.DataFrame,
        y_tr_dirty: pd.Series,
        X_tr_cg: pd.DataFrame,
        y_tr_cg: pd.Series,
        use_stress_mode: bool,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        probs_by_clf: Dict[str, Dict[str, np.ndarray]] = {}
        for m_type in CLASSIFIERS:
            p_dirty_acc = np.zeros(n_te, dtype=float)
            p_cg_acc = np.zeros(n_te, dtype=float)
            for s in seeds:
                if use_stress_mode:
                    pd_s, _ = _fit_predict_condition(m_type, "dirty", s, X_tr_dirty, y_tr_dirty, X_test_eval)
                    pc_s, _ = _fit_predict_condition(m_type, "contextguard_cleaned", s, X_tr_cg, y_tr_cg, X_test_eval)
                else:
                    pd_s, _ = fit_and_predict_probs(m_type, s, X_tr_dirty, y_tr_dirty, X_test_eval)
                    pc_s, _ = fit_and_predict_probs(m_type, s, X_tr_cg, y_tr_cg, X_test_eval)
                p_dirty_acc += pd_s
                p_cg_acc += pc_s
            probs_by_clf[m_type] = {
                "dirty": p_dirty_acc / len(seeds),
                "cleaned": p_cg_acc / len(seeds),
            }
        return probs_by_clf

    print("\n[*] Collecting 10-seed ensemble test probabilities across error tiers (2.6%, 5.5%, 10.35%)...")

    # Tier 2.6% (subset1 & subset2)
    s1_orig = np.sort(pd.read_csv(subset1_rows_csv)["original_row"].to_numpy())
    X_s1_cg, y_s1_cg = _load_cleaned_aligned(subset1_cleaned_csv, s1_orig, X_full_clean, y_full_clean)
    probs_s1 = _collect_tier_probs(
        X_full_dirty.iloc[s1_orig], y_full_dirty.iloc[s1_orig], X_s1_cg, y_s1_cg, use_stress_mode=False
    )

    natural_anchors: List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]] = [("subset1", probs_s1)]
    if subset2_cleaned_csv is not None and subset2_cleaned_csv.exists() and subset2_rows_csv.exists():
        s2_orig = np.sort(pd.read_csv(subset2_rows_csv)["original_row"].to_numpy())
        X_s2_cg, y_s2_cg = _load_cleaned_aligned(subset2_cleaned_csv, s2_orig, X_full_clean, y_full_clean)
        probs_s2 = _collect_tier_probs(
            X_full_dirty.iloc[s2_orig], y_full_dirty.iloc[s2_orig], X_s2_cg, y_s2_cg, use_stress_mode=False
        )
        natural_anchors.append(("subset2", probs_s2))

    # Tier 5.5%
    assert stress5_cleaned_csv is not None and stress5_cleaned_csv.exists(), "Missing 5.5% cleaned CSV"
    X_5d, y_5d = load_dataset(stress5_dir / "dirty.csv")
    orig_5 = pd.read_csv(stress5_dir / "row_map.csv")["original_row"].to_numpy()
    X_5cg, y_5cg = _load_cleaned_aligned(stress5_cleaned_csv, orig_5, X_full_clean, y_full_clean)
    probs_5 = _collect_tier_probs(X_5d, y_5d, X_5cg, y_5cg, use_stress_mode=True)

    # Tier 10.35%
    assert stress10_cleaned_csv is not None and stress10_cleaned_csv.exists(), "Missing 10.35% cleaned CSV"
    X_10d, y_10d = load_dataset(stress10_dir / "dirty.csv")
    orig_10 = pd.read_csv(stress10_dir / "row_map.csv")["original_row"].to_numpy()
    X_10cg, y_10cg = _load_cleaned_aligned(stress10_cleaned_csv, orig_10, X_full_clean, y_full_clean)
    probs_10 = _collect_tier_probs(X_10d, y_10d, X_10cg, y_10cg, use_stress_mode=True)

    # Pre-draw identical 1,000 paired bootstrap test index samples
    rng = np.random.default_rng(split_seed)
    boot_indices = [rng.integers(0, n_te, size=n_te) for _ in range(n_bootstrap)]

    x_rates = np.array([2.6, 5.5, 10.35], dtype=float)
    x_centered = x_rates - x_rates.mean()
    x_denom = float(np.sum(x_centered ** 2))

    rows_out: List[Dict[str, Any]] = []
    for anchor_name, probs_nat in natural_anchors:
        for m_type in CLASSIFIERS:
            g_nat = np.empty(n_bootstrap, dtype=float)
            g_5 = np.empty(n_bootstrap, dtype=float)
            g_10 = np.empty(n_bootstrap, dtype=float)

            pn_d, pn_c = probs_nat[m_type]["dirty"], probs_nat[m_type]["cleaned"]
            p5_d, p5_c = probs_5[m_type]["dirty"], probs_5[m_type]["cleaned"]
            p10_d, p10_c = probs_10[m_type]["dirty"], probs_10[m_type]["cleaned"]

            # Full-test-set point estimates of ensemble gains
            pt_g_nat = float(roc_auc_score(y_test_eval, pn_c) - roc_auc_score(y_test_eval, pn_d))
            pt_g_5 = float(roc_auc_score(y_test_eval, p5_c) - roc_auc_score(y_test_eval, p5_d))
            pt_g_10 = float(roc_auc_score(y_test_eval, p10_c) - roc_auc_score(y_test_eval, p10_d))

            for i, b_idx in enumerate(boot_indices):
                yb = y_test_eval[b_idx]
                g_nat[i] = roc_auc_score(yb, pn_c[b_idx]) - roc_auc_score(yb, pn_d[b_idx])
                g_5[i] = roc_auc_score(yb, p5_c[b_idx]) - roc_auc_score(yb, p5_d[b_idx])
                g_10[i] = roc_auc_score(yb, p10_c[b_idx]) - roc_auc_score(yb, p10_d[b_idx])

            diff_10_vs_nat = g_10 - g_nat
            diff_lo, diff_hi = np.percentile(diff_10_vs_nat, [2.5, 97.5])
            diff_incl_zero = bool(diff_lo <= 0.0 <= diff_hi)

            # OLS slope per iteration across [2.6, 5.5, 10.35]
            y_mat = np.vstack([g_nat, g_5, g_10])  # shape (3, n_bootstrap)
            y_centered = y_mat - y_mat.mean(axis=0, keepdims=True)
            slopes = np.sum(x_centered[:, None] * y_centered, axis=0) / x_denom
            slope_lo, slope_hi = np.percentile(slopes, [2.5, 97.5])
            slope_incl_zero = bool(slope_lo <= 0.0 <= slope_hi)

            if m_type == "logreg":
                note = "Sensitivity check (linear LogReg is dominated by sentinel 98->0 repairs in NumberOfTime60-89DaysPastDueNotWorse)"
            elif not slope_incl_zero and not diff_incl_zero:
                note = "Statistically positive trend across error-share tiers (both 10.35%-vs-2.6% diff and OLS slope exclude 0)"
            elif not slope_incl_zero:
                note = "Positive OLS slope across (2.6%, 5.5%, 10.35%) excludes 0; 10.35%-vs-2.6% pairwise diff CI includes 0"
            else:
                note = "Cross-tier trend CI includes 0 (not distinguishable from zero trend across tiers)"

            row = {
                "natural_anchor": anchor_name,
                "classifier": m_type,
                "n_test": n_te,
                "n_seeds": len(seeds),
                "n_bootstrap": n_bootstrap,
                "gain_2_6pct": round(pt_g_nat, 5),
                "gain_5_5pct": round(pt_g_5, 5),
                "gain_10_35pct": round(pt_g_10, 5),
                "diff_10_35_vs_2_6_mean": round(float(diff_10_vs_nat.mean()), 5),
                "diff_10_35_vs_2_6_ci_low": round(float(diff_lo), 5),
                "diff_10_35_vs_2_6_ci_high": round(float(diff_hi), 5),
                "diff_includes_zero": diff_incl_zero,
                "slope_per_1pct_mean": round(float(slopes.mean()), 6),
                "slope_per_1pct_ci_low": round(float(slope_lo), 6),
                "slope_per_1pct_ci_high": round(float(slope_hi), 6),
                "slope_includes_zero": slope_incl_zero,
                "notes": note,
            }
            print(
                f"  [{anchor_name:7s} | {m_type:7s}] diff(10.35-2.6)={row['diff_10_35_vs_2_6_mean']:+.5f} "
                f"CI=[{row['diff_10_35_vs_2_6_ci_low']:+.5f}, {row['diff_10_35_vs_2_6_ci_high']:+.5f}] "
                f"| slope/1%={row['slope_per_1pct_mean']:+.6f} "
                f"CI=[{row['slope_per_1pct_ci_low']:+.6f}, {row['slope_per_1pct_ci_high']:+.6f}]"
            )
            rows_out.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "natural_anchor", "classifier", "n_test", "n_seeds", "n_bootstrap",
        "gain_2_6pct", "gain_5_5pct", "gain_10_35pct",
        "diff_10_35_vs_2_6_mean", "diff_10_35_vs_2_6_ci_low", "diff_10_35_vs_2_6_ci_high", "diff_includes_zero",
        "slope_per_1pct_mean", "slope_per_1pct_ci_low", "slope_per_1pct_ci_high", "slope_includes_zero",
        "notes",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"\n[+] Saved cross-tier trend bootstrap table to {out_csv}")
    return rows_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-csv", default="data/unseen/credit/clean.csv", help="Clean full Credit CSV")
    parser.add_argument("--dirty-csv", default="data/unseen/credit/dirty.csv", help="Dirty full Credit CSV")
    parser.add_argument("--cells-csv", default="data/unseen/credit/cells.csv", help="Cells truth Credit CSV")
    parser.add_argument("--cleaned-5pct-csv", default="../M6_Credit_for_Jashan/credit_stress_5pct_cleaned_by_contextguard.csv", help="ContextGuard GPU cleaned CSV for 5.5pct stress subset")
    parser.add_argument("--cleaned-10pct-csv", default="../M6_Credit_for_Jashan/credit_stress_10pct_cleaned_by_contextguard.csv", help="ContextGuard GPU cleaned CSV for 10.35pct stress subset")
    parser.add_argument("--subset1-cleaned-csv", default="data/unseen/credit/credit_cleaned_by_contextguard.csv", help="ContextGuard cleaned CSV for subset1 (2.6%)")
    parser.add_argument("--subset2-cleaned-csv", default="../M6_Credit_for_Jashan/credit_subset2_cleaned_by_contextguard.csv", help="ContextGuard cleaned CSV for subset2 (2.6%)")
    parser.add_argument("--out-csv", default="docs/tables/m6_credit_stress.csv", help="Destination stress summary CSV")
    parser.add_argument("--trend-csv", default="docs/tables/m6_credit_trend_bootstrap.csv", help="Destination cross-tier trend bootstrap CSV")
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS, help="Random seeds (default 42..51)")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Number of paired bootstrap resamples")
    parser.add_argument("--rebuild-subsets", action="store_true", help="Force regeneration of stress subsets")
    parser.add_argument("--trend-only", action="store_true", help="Compute cross-tier trend bootstrap without rewriting m6_credit_stress.csv")
    args = parser.parse_args()

    credit_dir = _REPO_ROOT / "data/unseen/credit"
    clean_p = _REPO_ROOT / args.clean_csv
    dirty_p = _REPO_ROOT / args.dirty_csv
    cells_p = _REPO_ROOT / args.cells_csv

    s5_dir = credit_dir / "stress_5pct"
    s10_dir = credit_dir / "stress_10pct"

    if args.rebuild_subsets or not (s5_dir / "dirty.csv").exists() or not (s10_dir / "dirty.csv").exists():
        build_stress_subsets(clean_p, dirty_p, cells_p, credit_dir)

    def _resolve(p_str: Optional[str]) -> Optional[Path]:
        if not p_str:
            return None
        p = Path(p_str)
        return p if p.is_absolute() else (_REPO_ROOT / p)

    cleaned_5_p = _resolve(args.cleaned_5pct_csv)
    cleaned_10_p = _resolve(args.cleaned_10pct_csv)
    cleaned_s1_p = _resolve(args.subset1_cleaned_csv)
    cleaned_s2_p = _resolve(args.subset2_cleaned_csv)

    if not args.trend_only:
        all_rows: List[Dict[str, Any]] = []
        all_rows.extend(
            evaluate_stress_subset(
                stress_label="stress_5pct",
                target_rate_label="5.5%",
                stress_dir=s5_dir,
                clean_full_csv=clean_p,
                cleaned_csv=cleaned_5_p,
                seeds=list(args.seeds),
                n_bootstrap=args.n_bootstrap,
            )
        )
        all_rows.extend(
            evaluate_stress_subset(
                stress_label="stress_10pct",
                target_rate_label="10.35%",
                stress_dir=s10_dir,
                clean_full_csv=clean_p,
                cleaned_csv=cleaned_10_p,
                seeds=list(args.seeds),
                n_bootstrap=args.n_bootstrap,
            )
        )

        out_p = _resolve(args.out_csv) or (_REPO_ROOT / "docs/tables/m6_credit_stress.csv")
        out_p.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "stress_tier", "target_error_rate", "actual_error_rate_pct", "default_rate_pct",
            "classifier", "condition", "n_train", "n_test", "n_seeds", "n_bootstrap",
            "roc_auc_mean", "roc_auc_sd", "roc_auc_min", "roc_auc_max",
            "f1_mean", "accuracy_mean", "gap_closed_vs_dirty_pct",
            "diff_vs_dirty_mean", "boot_vs_dirty_ci_low", "boot_vs_dirty_ci_high",
            "diff_vs_median_ref", "boot_vs_ref_ci_low", "boot_vs_ref_ci_high",
            "includes_zero_vs_dirty", "includes_zero_vs_ref", "notes",
        ]
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

        print(f"\n[+] Saved Credit stress test table to {out_p}")

    trend_p = _resolve(args.trend_csv) or (_REPO_ROOT / "docs/tables/m6_credit_trend_bootstrap.csv")
    if cleaned_5_p and cleaned_5_p.exists() and cleaned_10_p and cleaned_10_p.exists() and cleaned_s1_p and cleaned_s1_p.exists():
        compute_cross_tier_trend_bootstrap(
            clean_full_csv=clean_p,
            dirty_full_csv=dirty_p,
            subset1_rows_csv=credit_dir / "credit_subset_rows.csv",
            subset1_cleaned_csv=cleaned_s1_p,
            subset2_rows_csv=credit_dir / "credit_subset2_rows.csv",
            subset2_cleaned_csv=cleaned_s2_p,
            stress5_dir=s5_dir,
            stress5_cleaned_csv=cleaned_5_p,
            stress10_dir=s10_dir,
            stress10_cleaned_csv=cleaned_10_p,
            out_csv=trend_p,
            seeds=list(args.seeds),
            n_bootstrap=args.n_bootstrap,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
