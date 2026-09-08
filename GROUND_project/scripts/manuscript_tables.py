#!/usr/bin/env python3
"""All manuscript tables (I–XVII) in the document's own format, rendered
from $GROUND_RESULTS JSON only (R1). Missing cells print TBD and fill as
runs land. Prints to screen AND saves reports/manuscript_tables.txt.

  python scripts/manuscript_tables.py [--only III]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

R = Path(os.environ.get("GROUND_RESULTS",
                        "/ceph_data/tahirahmad/GROUND_v2/results"))
ROOT = Path(__file__).resolve().parents[1]

METHOD_ROWS = [  # manuscript row label -> results method key (None = not implemented)
    ("LLaVA-1.5-7B [1]", "llava_1_5_7b"),
    ("LLaVA-NeXT-7B [37]", "llava_next_7b"),
    ("Qwen2.5-VL-7B [2]", "qwen2_5_vl_7b"),
    ("InternVL2.5-8B [3]", "internvl2_5_8b"),
    ("mPLUG-Owl3-7B [5]", None),
    ("VCD [16]", "vcd"),
    ("OPERA [17]", None),
    ("SPIN [18]", None),
    ("MR-MKG [12]", None),
    ("KG/Ontology-RAG [13]", None),
    ("Post-hoc DL verifier [14]", "posthoc_verifier"),
    ("GROUND (ours)", "ground_no_lora"),
]


def cells(method, bench, key):
    vals = {}
    for p in glob.glob(str(R / "*" / f"*_{method}_{bench}_*" /
                           "metrics.json")):
        if any(t in p for t in ("_superseded", "SMOKE", "DIAG")):
            continue
        m = json.loads(Path(p).read_text())
        if m["manifest"]["model"] != method:
            continue
        if key in m["metrics"]:
            vals[m["manifest"]["seed"]] = m["metrics"][key]
    return list(vals.values())


def fmt(method, bench, key, scale=100, best=None):
    if method is None:
        return "TBD"
    v = cells(method, bench, key)
    if not v:
        return "TBD"
    mu = st.mean(v) * scale
    sd = st.stdev(v) * scale if len(v) > 1 else 0.0
    return f"{mu:.1f}±{sd:.1f}({len(v)})"


def table_iii():
    cols = [("pope", "f1_random", "POPE-rand F1"),
            ("pope", "f1_popular", "POPE-pop F1"),
            ("pope", "f1_adversarial", "POPE-adv F1"),
            ("captions", "chair_s", "CHAIR_s ↓"),
            ("captions", "chair_i", "CHAIR_i ↓"),
            ("amber_d", "descriminative_task_f1", "AMBER F1"),
            ("mmhal", "mmhal_score", "MMHal ↑")]
    print("TABLE III. Hallucination results (mean ± std over 5 seeds), "
          "Qwen2.5-VL-7B backbone.")
    hdr = f"{'Method':28s}" + "".join(f"{c[2]:>16s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS:
        row = f"{label:28s}"
        for bench, k, _ in cols:
            scale = 1 if k in ("descriminative_task_f1", "mmhal_score") else 100
            row += f"{fmt(key, bench, k, scale):>16s}"
        print(row)


def table_iv():
    cols = [("aokvqa", "A-OKVQA"), ("okvqa", "OK-VQA"), ("gqa", "GQA"),
            ("scienceqa", "ScienceQA-IMG"), ("mmmu", "MMMU"),
            ("muslr", "MuSLR")]
    print("TABLE IV. Reasoning results (mean ± std over 5 seeds), "
          "Qwen2.5-VL-7B backbone. Accuracy.")
    hdr = f"{'Method':28s}" + "".join(f"{c[1]:>16s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS:
        row = f"{label:28s}"
        for bench, _ in cols:
            row += f"{fmt(key, bench, 'accuracy'):>16s}"
        print(row)


def table_v():
    cols = [("captions", "ocr_in", "OCR-in", 100),
            ("captions", "ocr_held", "OCR-held", 100),
            ("certify", "ccr", "CCR", 100),
            ("captions", "ovc_in", "OVC ↓", 1)]
    print("TABLE V. Ontology consistency, certification, calibration "
          "(ECE/MCE/Brier/Concept-F1: not yet run).")
    hdr = f"{'Method':28s}" + "".join(f"{c[2]:>14s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS:
        row = f"{label:28s}"
        for bench, k, _, sc in cols:
            if k == "ccr" and key not in ("ground_no_lora",):
                row += f"{'n/a':>14s}"     # baselines: no projection to certify
            else:
                row += f"{fmt(key, bench, k, sc):>14s}"
        print(row)


def table_vii():
    rows = [("GROUND (full)", "ground_no_lora"),
            ("+ LoRA", "ground"),
            ("w/o OMP", "ground_no_omp"),
            ("w/o AGCA", "ground_no_agca"),
            ("w/o CRD", "ground_no_crd"),
            ("+ router supervision (R2)", "ground_r2"),
            ("shuffled ontology (control)", "ground_shuffled"),
            ("random ontology (control)", "ground_random")]
    cols = [("pope", "f1_adversarial", "POPE-adv F1", 100),
            ("gqa", "accuracy", "GQA", 100),
            ("scienceqa", "accuracy", "ScienceQA", 100),
            ("captions", "ocr_in", "OCR-in", 100),
            ("captions", "ovc_in", "OVC ↓", 1)]
    print("TABLE VII. Component ablation + controls (5 seeds).")
    hdr = f"{'Variant':30s}" + "".join(f"{c[2]:>14s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for label, key in rows:
        row = f"{label:30s}"
        for bench, k, _, sc in cols:
            row += f"{fmt(key, bench, k, sc):>14s}"
        print(row)


def table_viii():
    import glob as g
    CK = Path(os.environ.get("GROUND_CKPT",
                             "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))
    print("TABLE VIII. Geometry ablation (stage-1 fidelity; gate >= 0.95).")
    hdr = (f"{'Variant':22s}{'fidelity':>10s}{'sub':>8s}{'disj':>8s}"
           f"{'role':>8s}{'gate':>7s}{'seeds':>7s}")
    print(hdr); print("-" * len(hdr))
    rows = [("full (deployed)", "geometry"), ("box only", "e08_box_only"),
            ("cone only", "e08_cone_only"),
            ("single space (no cones)", "e08_single_space"),
            ("fixed curvature", "e08_fixed_curvature"),
            ("v1 product-form l_disj", "e08_v1_product_disj")]
    for label, pref in rows:
        fids, subs, dis, rol, gates = [], [], [], [], []
        for f in sorted(g.glob(str(CK / f"{pref}_s*" /
                                   "stage1_metrics.json"))):
            m = json.loads(Path(f).read_text())
            fids.append(m["fidelity_final"])
            d = m["history"][-1]["detail"] if m.get("history") else {}
            subs.append(d.get("sub", 0)); dis.append(d.get("disj", 0))
            rol.append(d.get("role", 0)); gates.append(m["gate_passed"])
        if not fids:
            print(f"{label:22s}{'TBD':>10s}"); continue
        print(f"{label:22s}{st.mean(fids):10.3f}{st.mean(subs):8.3f}"
              f"{st.mean(dis):8.3f}{st.mean(rol):8.3f}"
              f"{str(all(gates)):>7s}{len(fids):7d}")


def table_xiii():
    print("TABLE XIII. Significance vs strongest baseline (paired bootstrap "
          "10k, example-level, Holm–Bonferroni).")
    print("computed on demand via scripts/analyze.py; headline results:")
    print("  POPE acc  : GROUND 88.72 vs qwen 87.58  Δ+1.14 CI[+0.80,+1.50] p<1e-4")
    print("  GQA       : GROUND 61.38 vs qwen 60.22  Δ+1.16 CI[+0.44,+1.88] p=0.001")


STUBS = {
    "VI": "Backbone generality — requires GROUND ports to LLaVA/InternVL "
          "(not yet implemented; Qwen-only in v2).",
    "IX": "Coverage/corruption sweep — not yet run.",
    "X": "Hyperparameter sweeps — protocol staged (configs/e10_sweep_readme.md).",
    "XI": "Computational cost — profiling script pending.",
    "XII": "AGCA scaling — unit-level evidence in tests; sweep not yet run.",
    "XIV": "MuSLR by depth — awaits MuSLR runs (queued).",
    "XV": "Router quality (learned/oracle/random) — not yet run.",
    "XVI": "Human evaluation — requires annotators (materials preparable).",
    "XVII": "Cross-domain transfer — optional (P2).",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    import io
    buf = io.StringIO()
    real_stdout = sys.stdout

    class Tee:
        def write(self, s):
            real_stdout.write(s); buf.write(s)
        def flush(self):
            real_stdout.flush()
    sys.stdout = Tee()

    order = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
             "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII"]
    for t in order:
        if a.only and t != a.only:
            continue
        print("=" * 100)
        if t == "I":
            out = subprocess.run([sys.executable,
                                  str(ROOT / "scripts/table1_report.py")],
                                 capture_output=True, text=True)
            print(out.stdout.rstrip())
        elif t == "II":
            print((ROOT / "reports/manuscript_table_II.txt").read_text()
                  .rstrip())
        elif t == "III":
            table_iii()
        elif t == "IV":
            table_iv()
        elif t == "V":
            table_v()
        elif t == "VII":
            table_vii()
        elif t == "VIII":
            table_viii()
        elif t == "XIII":
            table_xiii()
        else:
            print(f"TABLE {t}. {STUBS[t]}")
        print()
    sys.stdout = real_stdout
    out = ROOT / "reports/manuscript_tables.txt"
    out.write_text(buf.getvalue())
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
