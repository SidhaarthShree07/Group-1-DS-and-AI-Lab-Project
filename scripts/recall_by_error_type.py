#!/usr/bin/env python3
"""Course-team point 1 (M6): recall by error type and table, ContextGuard against the three baselines, on the same cells.

Author: Aaradhya (Group 1, DSAI Lab, IIT Madras BS Degree)

Cells: the unseen tables, the 20 labelled rows of Raha left out (seed 42), format artifacts skipped: the cells of
m5_baselines_unseen.csv and of the report's ContextGuard rows. An error counts as found by
  - ContextGuard: its final state is verified, not verified or needs review (decision not "keep", the report's rule);
    "sent to the model" is also given, to separate the detector limit from the model;
  - HoloClean: it changed the cell; dBoost: it flagged the cell;
  - Raha: it flagged the cell, with the fixed 20 rows (worker seed 0) and, as the mean of five seeds, with its own rows.
Two groupings: the error type of the data files (missing_value, pattern_violation, rule_violation, outliers) and the
kind found by comparing the dirty and the clean value (scripts/evaluate_m5_candidates.py: typo, valid value in the
wrong row, same format with another number, ...).
A table without a final run folder (Restaurant) is taken from m5_missed_errors_final.csv: there only the kind is known,
and the type only when the table has a single one.

The baseline outputs are read from --baselines, laid out as
    <baselines>/m5_unseen_hc/<table>/hc_out.json        (HoloClean; m5_unseen_hc2/ is used first if present)
    <baselines>/m5_unseen/<table>/dboost_test_out.json  (dBoost)
    <baselines>/m5_unseen_raha/<table>/raha_out.json    (Raha + Baran)
These are the folders the baseline runs of Milestone 5 write; they hold table contents and are not in the repository.

Usage: python scripts/recall_by_error_type.py --final <final_pipeline folder> --unseen <data/unseen>
       --baselines <baseline runs folder> [--missed docs/tables/m5_missed_errors_final.csv] [--out docs/tables]
Output: m6_recall_by_error_type.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_m5_candidates import missed_kind  # noqa: E402
from scripts.run_baselines_m5 import label_order, load_table  # noqa: E402
from src.llm.build_examples import TYPE_MAP  # noqa: E402
from src.profiling.context import norm  # noqa: E402

TABLES = ["soccer", "billionaire", "german", "marketing", "restaurant"]
SYSTEMS = ["contextguard", "contextguard_sent_to_model", "holoclean", "dboost", "raha_20_fixed", "raha_own_rows_mean"]


def baseline_flags(base: Path, t: str, cols: list) -> dict:
    """Cells found by each baseline; Raha with its own rows as a list of five sets (one per seed)."""
    name = {f"c{i}": c for i, c in enumerate(cols)}
    col = lambda c: c if c in cols else name[c]  # noqa: E731
    hc_dir = "m5_unseen_hc2" if (base / "m5_unseen_hc2" / t / "hc_out.json").exists() else "m5_unseen_hc"
    hc = json.loads((base / hc_dir / t / "hc_out.json").read_text())
    db = json.loads((base / "m5_unseen" / t / "dboost_test_out.json").read_text())[0]
    raha = json.loads((base / "m5_unseen_raha" / t / "raha_out.json").read_text())
    fixed = next(r for r in raha if r["mode"] == "fixed" and r["budget"] == 20 and r["seed"] == 0)
    own = [(set(map(tuple, r["flags"])), set(r["labelled_rows"])) for r in raha if r["mode"] == "own"]
    return {"holoclean": {(r, col(c)) for r, c, _ in hc.get("repairs", [])},
            "dboost": {(i, cols[j]) for i, j in db["cells"]},
            "raha_20_fixed": set(map(tuple, fixed["flags"])), "raha_own": own}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", required=True)
    ap.add_argument("--unseen", required=True)
    ap.add_argument("--baselines", required=True, help="folder with m5_unseen_hc, m5_unseen and m5_unseen_raha (see the module docstring)")
    ap.add_argument("--missed", default="docs/tables/m5_missed_errors_final.csv")
    ap.add_argument("--out", default="docs/tables")
    args = ap.parse_args()
    cells = []  # one record per scored error: table, type, kind, found by each system
    for t in TABLES:
        dirty, truth = load_table(args.unseen, t, "test")
        n, cols = dirty.shape[1], list(dirty.columns)
        order = label_order(t, len(dirty))
        ex = set(order[:20])
        values = truth["clean_value"].to_numpy()
        domain = {c: {norm(v) for v in values[j::n]} for j, c in enumerate(cols)}
        b = baseline_flags(Path(args.baselines), t, cols)
        run = Path(args.final) / f"final_unseen_{t}"
        if run.exists():
            preds = {}
            for line in open(run / "predictions.jsonl", encoding="utf-8"):
                p = json.loads(line)
                preds[int(p["row"]), p["column"]] = p
            found = {k for k, p in preds.items() if p.get("decision", "keep") != "keep"}
        else:
            preds = found = None
        for i, (d, c, et) in enumerate(zip(truth["dirty_value"], values, truth["error_type"])):
            r, colname = i // n, cols[i % n]
            if et == "format_artifact" or norm(d) == norm(c) or r in ex:
                continue
            k = (r, colname)
            own = [k in f for f, lab in b["raha_own"] if r not in lab]
            cells.append({"table": t, "type": TYPE_MAP.get(et, et), "kind": missed_kind(d, c, domain[colname]),
                          "contextguard": None if found is None else k in found,
                          "contextguard_sent_to_model": None if preds is None else k in preds,
                          "holoclean": k in b["holoclean"], "dboost": k in b["dboost"], "raha_20_fixed": k in b["raha_20_fixed"],
                          "raha_own_rows_mean": sum(own) / len(own) if own else None})
    df = pd.DataFrame(cells)
    # tables without a run folder: ContextGuard from the missed-error table (stage per kind)
    missed = pd.read_csv(args.missed)
    for t in df.loc[df["contextguard"].isna(), "table"].unique():
        m = missed[missed["table"] == t]
        for kind, g in m.groupby("kind"):
            rows = df.index[(df["table"] == t) & (df["kind"] == kind)]
            total, flagged = int(g["errors"].sum()), int(g.loc[g["stage"] == "flagged", "errors"].sum())
            sent = int(g.loc[g["stage"].isin(["flagged", "model said no error"]), "errors"].sum())
            if len(rows) != total:
                raise ValueError(f"{t}/{kind}: {len(rows)} errors in the data, {total} in {args.missed}")
            df.loc[rows, "contextguard"] = [j < flagged for j in range(len(rows))]  # counts only; cells are not identified
            df.loc[rows, "contextguard_sent_to_model"] = [j < sent for j in range(len(rows))]
    out = []
    for grouping in ("type", "kind"):
        for (t, g), part in list(df.groupby(["table", grouping])) + [(("all five tables", g), p) for g, p in df.groupby(grouping)]:
            out.append({"table": t, "grouping": grouping, "group": g, "errors": len(part),
                        **{s: round(float(part[s].astype(float).mean()), 4) for s in SYSTEMS}})
    res = pd.DataFrame(out)
    order = {t: i for i, t in enumerate(TABLES + ["all five tables"])}
    res = res.sort_values(["grouping", "table", "errors"], key=lambda s: s.map(order) if s.name == "table" else s,
                          ascending=[False, True, False])
    res.to_csv(Path(args.out) / "m6_recall_by_error_type.csv", index=False)
    print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
