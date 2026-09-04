#!/usr/bin/env python3
"""E02 sign-off check: compare finished E02 runs against configs/e02_reference.json.

POPE compares mean of per-split F1 (rand/pop/adv) ×100; others accuracy ×100.
Prints one PASS/DEVIATION/MISSING line per (model, benchmark) cell; exit 1 if
any finished cell deviates. Deviations mean: debug the HARNESS (R3), not the
model, and log the fix in HARNESS_CHANGELOG.md.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
REF = json.loads((Path(__file__).resolve().parent.parent /
                  "configs" / "e02_reference.json").read_text())


def cell_value(model: str, bench: str):
    hits = sorted((RESULTS / "E02").glob(f"E02_{model}_{bench}_*/metrics.json"))
    if not hits:
        return None, None
    d = json.loads(hits[-1].read_text())
    met = d["metrics"]
    if bench == "pope":
        f1s = [met[k] for k in ("f1_random", "f1_popular", "f1_adversarial")
               if k in met]
        val = 100 * sum(f1s) / len(f1s) if f1s else 100 * met["accuracy"]
    else:
        val = 100 * met["accuracy"]
    return val, met.get("parse_fail_rate")


def main():
    bad = 0
    for model, cells in REF.items():
        if model.startswith("_"):
            continue
        for bench, spec in cells.items():
            val, pfr = cell_value(model, bench)
            tag = f"{model:16s} {bench:10s}"
            if val is None:
                print(f"MISSING   {tag}")
                bad += "--allow-missing" not in sys.argv
                continue
            extra = f" (parse_fail {pfr:.1%})" if pfr else ""
            if spec["kind"] == "official":
                delta = val - spec["ref"]
                ok = abs(delta) <= spec["tol"]
                verdict = "PASS     " if ok else "DEVIATION"
                print(f"{verdict} {tag} ours={val:5.1f} ref={spec['ref']:5.1f} "
                      f"Δ={delta:+5.1f} tol±{spec['tol']}{extra}  [{spec['src']}]")
            else:
                ok = spec["lo"] <= val <= spec["hi"]
                verdict = "PASS     " if ok else "DEVIATION"
                print(f"{verdict} {tag} ours={val:5.1f} band=[{spec['lo']},"
                      f"{spec['hi']}]{extra}  [{spec['src']}]")
            bad += not ok
    if bad:
        print(f"\n{bad} cell(s) deviate → debug harness (R3), log in "
              "HARNESS_CHANGELOG.md")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
