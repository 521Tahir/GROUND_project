#!/usr/bin/env python3
"""Regenerate RESULTS.md from $GROUND_RESULTS JSON — never hand-edit (R1/R2).

Groups runs by experiment → benchmark → model; reports seed-level mean ± std
computed from the metrics.json files only. A cell without runs renders TBD.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
ROOT = Path(os.environ.get("GROUND_ROOT",
                           "/home/tahirahmad/GROUND_project"))


def stats(vals):
    n = len(vals)
    mu = sum(vals) / max(n, 1)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(n - 1, 1)) \
        if n > 1 else 0.0
    return mu, sd, n


def main():
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for mp in sorted(RESULTS.glob("*/*/metrics.json")):
        d = json.loads(mp.read_text())
        man, met = d["manifest"], d["metrics"]
        runs[man["exp"]][man["benchmark"]][man["model"]].append(
            {"seed": man["seed"], "metrics": met, "n": man["n"]})
    lines = ["# GROUND — Results (generated; do not edit)",
             f"_rendered {datetime.now(timezone.utc).isoformat()} from "
             f"{RESULTS}_", ""]
    for exp in sorted(runs):
        lines.append(f"## {exp}")
        for bench in sorted(runs[exp]):
            lines.append(f"\n### {bench}")
            lines.append("| model | primary (mean±std) | seeds | n/run | extras |")
            lines.append("|---|---|---|---|---|")
            for model in sorted(runs[exp][bench]):
                rs = runs[exp][bench][model]
                # primary metric: accuracy where present, else chair_s
                # 2026-09-24: metrics may hold nested dicts (profiles, diag
                # JSON); the primary metric is the first NUMERIC key
                num = [k for k, v in sorted(rs[0]["metrics"].items())
                       if isinstance(v, (int, float)) and not isinstance(v, bool)]
                pkey = "accuracy" if "accuracy" in rs[0]["metrics"] else \
                    "chair_s" if "chair_s" in rs[0]["metrics"] else \
                    (num[0] if num else None)
                accs = [r["metrics"][pkey] for r in rs
                        if pkey in r["metrics"]
                        and isinstance(r["metrics"][pkey], (int, float))] if pkey else []
                mu, sd, k = stats(accs)
                extras = []
                for key in ("f1_adversarial", "f1_popular", "f1_random",
                            "parse_fail_rate", "chair_i", "ocr_in",
                            "ovc_in", "ocr_held"):
                    vals = [r["metrics"][key] for r in rs
                            if key in r["metrics"]]
                    if vals:
                        m2, s2, _ = stats(vals)
                        extras.append(f"{key}={m2*100:.1f}±{s2*100:.1f}")
                lines.append(
                    f"| {model} | {pkey}={mu*100:.2f}±{sd*100:.2f} | {k} "
                    f"| {rs[0]['n']} | {'; '.join(extras) or '—'} |")
        lines.append("")
    (ROOT / "RESULTS.md").write_text("\n".join(lines))
    print(f"RESULTS.md rendered: {sum(len(b) for e in runs.values() for b in e.values())} model-benchmark cells")


if __name__ == "__main__":
    main()
