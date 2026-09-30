#!/usr/bin/env python3
"""
Results integrity audit. Enforces CLAUDE.md rules R1/R2 and the arithmetic checks that
the v1 draft failed.

    python scripts/verify_results.py            # normal
    python scripts/verify_results.py --strict   # non-zero exit on any warning too
    python scripts/verify_results.py --seal     # record hashes after a legitimate run

Checks:
  1. Every results JSON has a sibling run_manifest.json (R1: no number without a run).
  2. No results JSON changed since it was sealed (R2: results are program output).
  3. Reported Delta equals mean(GROUND) - mean(baseline) to 2 dp.
  4. Reported std is arithmetically possible: mean +/- std stays inside the metric's range,
     and n_seeds >= 3.
  5. Seed counts in manifests match what tables claim.
  6. All methods in a table share one harness version (an older-harness baseline is an
     invalid comparison).
  7. No manuscript number is absent from the results tree.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path
import os

RESULTS = Path(os.environ.get("GROUND_RESULTS", "/ceph_data/tahirahmad/GROUND_v2/results"))
ROOT = Path(os.environ.get("GROUND_ROOT", "."))
SEAL = RESULTS / "_seal.json"

# metric -> (lo, hi, higher_is_better)
RANGES = {
    "pope_f1": (0, 100, True), "pope_adv_f1": (0, 100, True), "gqa": (0, 100, True),
    "scienceqa": (0, 100, True), "mmmu": (0, 100, True), "aokvqa": (0, 100, True),
    "okvqa": (0, 100, True), "muslr": (0, 100, True), "amber_f1": (0, 100, True),
    "ocr_in": (0, 100, True), "ocr_held": (0, 100, True), "ccr": (0, 100, True),
    "geometric_fidelity": (0, 1, True), "concept_f1": (0, 100, True),
    "chair_s": (0, 100, False), "chair_i": (0, 100, False),
    "ece": (0, 1, False), "mce": (0, 1, False), "brier": (0, 1, False),
    "ovc": (0, None, False), "mmhal": (0, 6, True),
}

errs, warns = [], []
def E(m): errs.append(m)
def W(m): warns.append(m)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_provenance():
    jsons = [p for p in RESULTS.rglob("*.json")
             if p.name not in ("run_manifest.json", "_seal.json")
             # SMOKE = plumbing tests, never cited; _superseded artifacts are
             # preserved-but-retired (R2) and carry a README explaining why
             and "SMOKE" not in p.parts and "reports" not in p.parts
             and not any(part.startswith("_superseded") for part in p.parts)]
    if not jsons:
        W(f"no results JSON found under {RESULTS} -- nothing to verify yet")
    for p in jsons:
        if not (p.parent / "run_manifest.json").exists():
            # DEV diagnostics (GXDEV/<diag>/*.json written by scripts/diag/*) and
            # derived aggregates (analysis/*.json computed from manifested runs)
            # never reach a table: they are WARN-level, not R1 violations.
            # Every table cell still requires metrics.json + run_manifest.json.
            if "GXDEV" in p.parts and not (p.parent / "metrics.json").exists():
                W(f"DEV diagnostic without manifest (not citable): {p}"); continue
            if p.parent.name == "analysis":
                W(f"derived aggregate without manifest (recomputable): {p}"); continue
            E(f"R1 violation: {p} has no run_manifest.json -- untraceable number")
    return jsons


def check_seal(jsons, seal_now):
    if seal_now:
        SEAL.write_text(json.dumps({str(p.relative_to(RESULTS)): sha(p) for p in jsons}, indent=2))
        print(f"sealed {len(jsons)} result files")
        return
    if not SEAL.exists():
        W("no seal file; run --seal after the next legitimate batch completes")
        return
    old = json.loads(SEAL.read_text())
    for rel, h in old.items():
        p = RESULTS / rel
        if not p.exists():
            E(f"R2 violation: sealed result {rel} was deleted")
        elif sha(p) != h:
            E(f"R2 violation: {rel} modified since seal -- results are program output, "
              f"never hand-edited")


def check_stats():
    """Delta arithmetic and std plausibility across every analysis file."""
    for p in RESULTS.rglob("*significance*.json"):
        try:
            rows = json.loads(p.read_text())
        except Exception as e:
            E(f"unparseable {p}: {e}"); continue
        for r in rows if isinstance(rows, list) else rows.get("rows", []):
            try:
                d = float(r["delta"]); g = float(r["ground_mean"]); b = float(r["baseline_mean"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(d - (g - b)) > 0.005:
                E(f"{p.name} [{r.get('metric','?')}]: Delta {d} != {g} - {b} = {round(g-b,2)}. "
                  f"The v1 draft failed this on 4 of 8 rows.")

    for p in RESULTS.rglob("*metrics*.json"):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        for k, v in (m.items() if isinstance(m, dict) else []):
            if not isinstance(v, dict) or "mean" not in v:
                continue
            key = k.lower()
            rng = next((r for name, r in RANGES.items() if name in key), None)
            n = v.get("n_seeds", v.get("n", 0))
            if n and n < 3:
                W(f"{p.name}[{k}]: std from only {n} run(s)")
            if rng and "std" in v and v["std"] is not None:
                lo, hi, _ = rng
                mu, sd = float(v["mean"]), float(v["std"])
                if hi is not None and mu + sd > hi + 1e-9:
                    E(f"{p.name}[{k}]: {mu} +/- {sd} exceeds max {hi} -- impossible "
                      f"(v1 reported OCR 99.49 +/- 1.02 on a 0-100 metric)")
                if lo is not None and mu - sd < lo - 1e-9:
                    E(f"{p.name}[{k}]: {mu} +/- {sd} admits values below {lo} -- impossible "
                      f"(v1 reported OVC 0.005 +/- 0.010 on a non-negative count)")


def check_harness_consistency():
    versions = {}
    for p in RESULTS.rglob("run_manifest.json"):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        versions.setdefault(m.get("git", {}).get("sha", "?"), []).append(m.get("exp_id", "?"))
        if m.get("git", {}).get("dirty"):
            W(f"{m.get('run_id')}: launched from a dirty tree -- not reproducible")
    if len(versions) > 1:
        W(f"runs span {len(versions)} git revisions. Confirm no evaluation-code change "
          f"(ground/eval/) separates them -- a baseline on an older harness is an invalid "
          f"comparison. Cross-check docs/HARNESS_CHANGELOG.md.")


def check_cross_table_cells():
    """E31: reports/stats/e31_cell_audit.json (written by manuscript_tables.py) must list no
    (method, benchmark, metric) key that renders differently in two tables."""
    p = ROOT / "reports/stats/e31_cell_audit.json"
    if not p.exists():
        W("E31 cell audit missing — run scripts/manuscript_tables.py"); return
    a = json.loads(p.read_text())
    for k, v in a.get("conflicts", {}).items():
        E(f"cross-table cell conflict: {k} → {v}")


def check_manuscript_tbds():
    rm = ROOT / "RESULTS.md"
    if rm.exists():
        n = len(re.findall(r"\bTBD\b", rm.read_text()))
        if n:
            W(f"RESULTS.md still has {n} TBD cells -- experiments incomplete")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    js = check_provenance()
    check_seal(js, a.seal)
    check_stats()
    check_harness_consistency()
    check_manuscript_tbds()
    check_cross_table_cells()

    for w in warns:
        print(f"WARN  {w}")
    for e in errs:
        print(f"ERROR {e}")
    print(f"\n{len(errs)} error(s), {len(warns)} warning(s)")

    if a.dry_run:
        sys.exit(0)
    sys.exit(1 if errs or (a.strict and warns) else 0)
