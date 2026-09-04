#!/usr/bin/env python3
"""evaluate_ocr.py — Ontology Consistency Rate (OCR) and Ontology Violation Count (OVC).

OCR: fraction of generated answers with ZERO ontology violations across 5 types:
  1. hierarchy  — "it is a X … it is a Y" where X and Y are disjoint
  2. disjoint   — two disjoint concepts co-asserted (Cat ∧ Vehicle, Mammal ∧ Fish…)
  3. role       — domain/range constraint violated (dog made of metal, vehicle is alive)
  4. multi_hop  — 3-step negation chain contradiction
  5. contradiction — antonym pair in same response

OVC: average number of violation TYPES triggered per response (0–5 per response).

Input: outputs/table2_full/results/{method}/seed_{seed}.jsonl
       OR outputs/ground_v2_trained/s3_{ds}_s{seed}.json  (for GROUND v2)

Output: outputs/table2_extended/ocr_{method}_s{seed}.json
"""
import sys, json, argparse
from pathlib import Path

sys.path.insert(0, "src")
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

from ground.ocr_v2 import (
    check_hierarchy_violation, check_disjointness_violation,
    check_role_violation, check_multi_hop_violation, check_contradiction,
)

SEEDS_DEFAULT = [13, 42, 100]
DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa_img", "mmmu", "muslr"]

# Map method key to display label
METHOD_MAP = {
    "internvl2_5":          "InternVL2.5",
    "mplug_owl3":           "mPLUG-Owl3",
    "spin":                 "SPIN",
    "vcd":                  "VCD",
    "kg_onto_rag":          "KG/Onto-RAG",
    "qwen2_5_vl":           "Qwen2.5-VL",
    "crd_only":             "CRD-only",
    "ground":               "GROUND",
    "ground_v2":            "GROUND-v2",
    "ground_v2_improved":   "GROUND-v2-Improved",
    "ground_v2_multistage": "GROUND-v2-MS",
}


# ── violation helper ──────────────────────────────────────────────────────────
def count_violations(text: str) -> dict:
    """Return dict of {type: bool} for each violation type."""
    return {
        "hierarchy":    check_hierarchy_violation(text),
        "disjoint":     check_disjointness_violation(text),
        "role":         check_role_violation(text),
        "multi_hop":    check_multi_hop_violation(text),
        "contradiction":check_contradiction(text),
    }


def score_predictions(preds: list[str]) -> dict:
    """Compute OCR and OVC from a list of prediction strings."""
    n = len(preds)
    if n == 0:
        return {"ocr": 1.0, "ovc": 0.0, "n": 0,
                "violation_rates": {k: 0.0 for k in
                                    ["hierarchy","disjoint","role","multi_hop","contradiction"]}}
    viol_counts = {"hierarchy": 0, "disjoint": 0, "role": 0,
                   "multi_hop": 0, "contradiction": 0}
    n_violations_per_sample = []
    for pred in preds:
        v = count_violations(str(pred or ""))
        n_v = sum(v.values())
        n_violations_per_sample.append(n_v)
        for k in viol_counts:
            if v[k]:
                viol_counts[k] += 1
    n_clean = sum(1 for x in n_violations_per_sample if x == 0)
    return {
        "ocr": n_clean / n,
        "ovc": sum(n_violations_per_sample) / n,
        "n": n,
        "violation_rates": {k: viol_counts[k] / n for k in viol_counts},
    }


# ── loaders ───────────────────────────────────────────────────────────────────
def _find_jsonl(method: str, seed: int, base="outputs/table2_full/results") -> Path | None:
    """Try multiple filename patterns; return first that exists."""
    root = Path(base) / method
    for name in [f"seed_{seed}.jsonl", f"seed_{seed}_test.jsonl",
                 f"seed_{seed}_full.jsonl"]:
        p = root / name
        if p.exists():
            return p
    # Also check table2_extended for ground_v2 per-example preds
    ext = Path("outputs/table2_extended") / f"preds_{method}_s{seed}.jsonl"
    if ext.exists():
        return ext
    return None


def load_jsonl_predictions(method: str, seed: int, base="outputs/table2_full/results") -> dict:
    """Load per-dataset predictions from JSONL. Returns {dataset: [pred_strings]}."""
    path = _find_jsonl(method, seed, base)
    if path is None:
        return {}
    by_ds: dict = {}
    for line in open(path):
        r = json.loads(line)
        ds = r.get("dataset", "unknown")
        by_ds.setdefault(ds, []).append(r.get("prediction", ""))
    return by_ds


def load_groundv2_ocr(seed: int, base="outputs/ground_v2_trained") -> dict:
    """Load OCR/OVC already computed for GROUND v2 from s3_*.json files."""
    ds_map = {
        "pope": "pope", "aokvqa": "aokvqa", "okvqa": "okvqa",
        "gqa": "gqa", "scienceqa_img": "scienceqa", "mmmu": "mmmu", "muslr": "muslr",
    }
    results = {}
    for table_key, file_key in ds_map.items():
        path = Path(base) / f"s3_{file_key}_s{seed}.json"
        if not path.exists():
            continue
        d = json.load(open(path))
        ds_data = list(d["datasets"].values())[0]
        n = ds_data.get("n", 600)
        v = ds_data.get("ocr_v2_violations", {})
        # Convert violation rates (%) to fractions
        vrates = {
            "hierarchy":     v.get("hierarchy", 0.0) / 100,
            "disjoint":      v.get("disjointness", 0.0) / 100,
            "role":          v.get("role", 0.0) / 100,
            "multi_hop":     0.0,  # not tracked separately in s3_*.json
            "contradiction": v.get("contradiction", 0.0) / 100,
        }
        ovc = sum(vrates.values())
        ocr = ds_data.get("ocr_v2", 100.0) / 100
        results[table_key] = {
            "ocr": ocr,
            "ovc": ovc,
            "n": n,
            "violation_rates": vrates,
            "source": "aggregate",  # from s3_*.json, not per-example
        }
    return results


# ── main evaluation ───────────────────────────────────────────────────────────
def evaluate_method(method: str, seeds: list[int]) -> dict:
    """Evaluate OCR and OVC for a method across seeds and datasets."""
    output: dict = {}

    for seed in seeds:
        # GROUND v2: prefer per-example JSONL if available, else aggregate JSON
        if method == "ground_v2":
            by_ds = load_jsonl_predictions(method, seed)
            if by_ds:
                ds_results = {ds: score_predictions(preds)
                              for ds, preds in by_ds.items()}
                output[seed] = ds_results
            else:
                ds_results = load_groundv2_ocr(seed)
                if ds_results:
                    output[seed] = ds_results
        else:
            by_ds = load_jsonl_predictions(method, seed)
            if not by_ds:
                continue
            output[seed] = {ds: score_predictions(preds)
                            for ds, preds in by_ds.items()}

    return output


def save_results(method: str, results: dict, outdir="outputs/table2_extended"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    out = {}
    for seed, ds_data in results.items():
        for ds, metrics in ds_data.items():
            out.setdefault(ds, {})[seed] = metrics
    path = Path(outdir) / f"ocr_{method}.json"
    json.dump(out, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHOD_MAP.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--outdir", default="outputs/table2_extended")
    args = ap.parse_args()

    print(f"[OCR/OVC] Evaluating {len(args.methods)} methods × {args.seeds} seeds")
    for method in args.methods:
        results = evaluate_method(method, args.seeds)
        if not results:
            print(f"  {method}: no data found — skipping")
            continue
        path = save_results(method, results, args.outdir)

        # Print summary
        all_ocr, all_ovc = [], []
        for seed_data in results.values():
            for ds_metrics in seed_data.values():
                all_ocr.append(ds_metrics["ocr"] * 100)
                all_ovc.append(ds_metrics["ovc"])
        if all_ocr:
            import statistics
            print(f"  {method:<16}: OCR={statistics.mean(all_ocr):.1f}%  "
                  f"OVC={statistics.mean(all_ovc):.4f}  -> {path.name}")

    print("[OCR/OVC] Done.")


if __name__ == "__main__":
    main()
