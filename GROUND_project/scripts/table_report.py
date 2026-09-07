#!/usr/bin/env python3
"""Tabular comparison report — prints to screen AND saves (goal directive).

Aggregates all finished runs per (method, benchmark) into 5-seed mean±std,
prints an aligned table with per-benchmark best in [brackets], and saves
both the text table and a JSON blob under $GROUND_RESULTS/reports/.

  python scripts/table_report.py
"""
from __future__ import annotations

import json
import glob
import os
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

R = Path(os.environ.get("GROUND_RESULTS",
                        "/ceph_data/tahirahmad/GROUND_v2/results"))

METHODS = ["qwen2_5_vl_7b", "ground_no_lora", "ground_r2",
           "ground_r2sh", "ground_shuffled", "ground_random"]
LABELS = {"qwen2_5_vl_7b": "Baseline",
          "ground": "GROUND+LoRA",
          "ground_no_lora": "GROUND-R1",
          "ground_r2": "GROUND-R2",
          "ground_r2sh": "R2-shuffled",
          "ground_shuffled": "R1-shuffled",
          "ground_random": "R1-random"}
BENCHES = [("pope", "f1_adversarial", "POPE adv-F1", True),
           ("pope", "accuracy", "POPE acc", True),
           ("gqa", "accuracy", "GQA", True),
           ("scienceqa", "accuracy", "ScienceQA", True),
           ("mmmu", "accuracy", "MMMU", True),
           ("aokvqa", "accuracy", "A-OKVQA", True),
           ("okvqa", "accuracy", "OK-VQA", True),
           ("captions", "ocr_in", "OCR_in", True),
           ("captions", "ovc_in", "OVC/gen", False),      # lower better
           ("captions", "chair_s", "CHAIR_s", False),
           ("captions", "chair_i", "CHAIR_i", False),
           ("certify", "ccr", "CCR (m=0.05)", True)]


def collect(method, bench, key):
    vals = {}
    for p in glob.glob(str(R / "E0*" / f"*_{method}_{bench}_*" /
                           "metrics.json")):
        if "_superseded" in p or "SMOKE" in p or "DIAG" in p:
            continue
        m = json.loads(Path(p).read_text())
        if m["manifest"]["model"] != method:
            continue
        if key in m["metrics"]:
            vals[m["manifest"]["seed"]] = m["metrics"][key]
    return [vals[s] for s in sorted(vals)]


def main():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"GROUND vs baselines — 5-seed mean±std   ({now})",
             "higher is better unless marked ↓; per-row best in [brackets]",
             ""]
    w = max(len(LABELS[m]) for m in METHODS)
    header = f"{'benchmark':14s}" + "".join(
        f"{LABELS[m]:>{w+3}s}" for m in METHODS)
    lines.append(header)
    lines.append("-" * len(header))
    blob = {}
    for bench, key, label, higher in BENCHES:
        row = {}
        scale = 1.0 if key.startswith("ovc") else 100.0   # ovc is a count
        for m in METHODS:
            v = collect(m, bench, key)
            if v:
                mu = st.mean(v) * scale
                sd = st.stdev(v) * scale if len(v) > 1 else 0.0
                row[m] = (mu, sd, len(v))
        if not row:
            continue
        best = (max if higher else min)(row, key=lambda m: row[m][0])
        cells = []
        for m in METHODS:
            if m in row:
                mu, sd, k = row[m]
                s = f"{mu:5.2f}±{sd:4.2f}({k})"
                s = f"[{s}]" if m == best else f" {s} "
            else:
                s = "—"
            cells.append(f"{s:>{w+3}s}")
        mark = "" if higher else " ↓"
        lines.append(f"{label + mark:14s}" + "".join(cells))
        blob[label] = {LABELS[m]: row.get(m) for m in METHODS}
    text = "\n".join(lines)
    print(text)
    out = R / "reports"
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    (out / f"table_{stamp}.txt").write_text(text + "\n")
    (out / f"table_{stamp}.json").write_text(json.dumps(blob, indent=1))
    print(f"\nsaved → {out}/table_{stamp}.txt (+ .json)")


if __name__ == "__main__":
    main()
