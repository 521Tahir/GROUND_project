#!/usr/bin/env python
"""Merge per-dataset GROUND predictions into one GROUND row, copy the existing baseline
predictions, and aggregate everything under the SAME enriched ontology (consistent OCR).

- GROUND: concat outputs/table2_perds/<ds>/results/ground/seed_S{_test}.jsonl over all
  datasets -> outputs/table2_perds/results/ground/seed_S{_test}.jsonl
- Baselines: reuse outputs/table2_full/results/<method>/* (accuracy/F1/etc are ontology-
  independent; OCR is recomputed under the enriched ontology at aggregation).
Then write summary_test.json / summary_val.json and render the final table.
"""
import glob, json, os, shutil, subprocess, sys

ROOT = "outputs/table2_perds"
FULL = "outputs/table2_full/results"
ONT = "data/ontology/ground_ontology_enriched.json"
DATASETS = ["aokvqa", "okvqa", "scienceqa_img", "gqa", "mmmu", "pope", "muslr"]
SEEDS = [13, 42, 100]
BASELINES = ["qwen2_5_vl", "crd_only", "kg_onto_rag", "vcd", "spin", "llava_1_5", "llava_next"]


def merge_ground():
    out = os.path.join(ROOT, "results", "ground")
    os.makedirs(out, exist_ok=True)
    for seed in SEEDS:
        for suffix in ["", "_test"]:
            rows = []
            for ds in DATASETS:
                f = os.path.join(ROOT, ds, "results", "ground", f"seed_{seed}{suffix}.jsonl")
                if os.path.exists(f):
                    rows.extend(open(f).read().splitlines())
            if rows:
                with open(os.path.join(out, f"seed_{seed}{suffix}.jsonl"), "w") as fh:
                    fh.write("\n".join(rows) + "\n")
                print(f"ground seed_{seed}{suffix}: {len(rows)} rows")


def copy_baselines():
    for m in BASELINES:
        src = os.path.join(FULL, m)
        dst = os.path.join(ROOT, "results", m)
        if not os.path.isdir(src):
            print(f"[warn] baseline {m} missing at {src}")
            continue
        os.makedirs(dst, exist_ok=True)
        for f in glob.glob(os.path.join(src, "seed_*.jsonl")):
            shutil.copy2(f, dst)


def main():
    merge_ground()
    copy_baselines()
    for split in ["test", "val"]:
        subprocess.run([sys.executable, "tools/aggregate_results.py",
                        "--results_dir", os.path.join(ROOT, "results"),
                        "--ontology", ONT,
                        "--out", os.path.join(ROOT, f"summary_{split}.json"),
                        "--split", split], check=True)
    print("\n=== FINAL TABLE 2 (per-dataset GROUND), TEST ===")
    subprocess.run([sys.executable, "tools/render_table2.py", os.path.join(ROOT, "summary_test.json")])


if __name__ == "__main__":
    main()
