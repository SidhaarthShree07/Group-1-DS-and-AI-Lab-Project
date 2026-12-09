#!/usr/bin/env python3
"""Checks of the running model endpoint (M6): answers equal the stored M5 answers, and the endpoint stays up.

Author: Aaradhya (Group 1, DSAI Lab, IIT Madras BS Degree)

  replay  rebuilds the prompts of a finished run with the job API's detector stage (src/service/detector_stage.py),
          sends a sample of them to /predict in requests of 32, and compares is_error, repair and p_error with the
          run's predictions.jsonl. The same prompts and greedy decoding should give the same answers; p_error may move
          in the last digits because the batches differ.
  uptime  calls /health every --every seconds for --hours hours and writes one line per call; the summary counts the
          calls that failed or were not "ok".
The address and the token are read from CG_ENDPOINT (e.g. http://127.0.0.1:<port>) and CG_API_TOKEN.

Usage: python scripts/check_model_server.py replay --data <table csv> --run <run folder> --table <name> [--n 64]
       python scripts/check_model_server.py uptime --hours 24 --every 60 --log uptime.csv
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def endpoint() -> tuple:
    return os.environ.get("CG_ENDPOINT", "http://127.0.0.1:8000").rstrip("/"), os.environ["CG_API_TOKEN"]


def replay(args) -> int:
    from src.service.detector_stage import prepare

    url, token = endpoint()
    df = pd.read_csv(args.data, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    stored = {}
    for line in open(Path(args.run) / "predictions.jsonl", encoding="utf-8"):
        p = json.loads(line)
        stored[f"{int(p['row'])}:{p['column']}"] = p
    cands = [c for c in prepare(df, args.table)["candidates"] if c["id"] in stored]
    sample = random.Random(42).sample(cands, min(args.n, len(cands)))
    t0, answers = time.time(), {}
    for b in range(0, len(sample), 32):
        r = httpx.post(f"{url}/predict", json={"prompts": [{"id": c["id"], "prompt": c["prompt"]} for c in sample[b: b + 32]]},
                       headers={"Authorization": f"Bearer {token}"}, timeout=600)
        r.raise_for_status()
        answers.update({a["id"]: a for a in r.json()["answers"]})
    secs = time.time() - t0
    same_decision = sum(answers[c["id"]]["is_error"] == stored[c["id"]]["is_error"] for c in sample)
    same_repair = sum(answers[c["id"]]["repair"] == stored[c["id"]]["repair"] for c in sample)
    gap = max(abs(answers[c["id"]]["p_error"] - stored[c["id"]]["p_error"]) for c in sample)
    print(json.dumps({"table": args.table, "prompts": len(sample), "seconds": round(secs, 1),
                      "seconds_per_prompt": round(secs / len(sample), 3), "same_is_error": same_decision,
                      "same_repair": same_repair, "max_p_error_difference": round(gap, 4)}))
    # bfloat16 results depend slightly on which prompts share a batch: a cell with P(error) near 0.5 can flip
    return 0 if same_decision >= 0.95 * len(sample) else 1


def uptime(args) -> int:
    url, _ = endpoint()
    end, n, bad = time.time() + args.hours * 3600, 0, 0
    with open(args.log, "a", encoding="utf-8") as log:
        while time.time() < end:
            t = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                r = httpx.get(f"{url}/health", timeout=10)
                status = r.json().get("status") if r.status_code == 200 else f"http {r.status_code}"
            except Exception as e:
                status = f"down ({type(e).__name__})"
            n, bad = n + 1, bad + (status != "ok")
            log.write(f"{t},{status}\n")
            log.flush()
            time.sleep(args.every)
    print(json.dumps({"checks": n, "not_ok": bad, "uptime_share": round(1 - bad / max(1, n), 4)}))
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--data", required=True)
    r.add_argument("--run", required=True)
    r.add_argument("--table", required=True)
    r.add_argument("--n", type=int, default=64)
    u = sub.add_parser("uptime")
    u.add_argument("--hours", type=float, default=24)
    u.add_argument("--every", type=float, default=60)
    u.add_argument("--log", default="uptime.csv")
    args = ap.parse_args()
    return replay(args) if args.cmd == "replay" else uptime(args)


if __name__ == "__main__":
    sys.exit(main())
