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
    # "ground"-labelled runs whose model_source is an e07_no_lora checkpoint
    # ARE the deployed no-LoRA config (provenance in run manifest) — count
    # them for ground_no_lora rather than re-running finished evals.
    pats = [f"*_{method}_{bench}_*"]
    if method == "ground_no_lora":
        pats.append(f"*_ground_{bench}_*")
    vals = {}
    for pat in pats:
        for p in glob.glob(str(R / "*" / pat / "metrics.json")):
            if any(t in p for t in ("_superseded", "SMOKE", "DIAG")):
                continue
            m = json.loads(Path(p).read_text())
            man = m["manifest"]
            ok = man["model"] == method or (
                method == "ground_no_lora" and man["model"] == "ground"
                and "e07_no_lora" in str(man.get("model_source", "")))
            if not ok or key not in m["metrics"]:
                continue
            vals.setdefault(man["seed"], m["metrics"][key])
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


def table_ix():
    print("TABLE IX. Ontology coverage / corruption (stage-1 fidelity + "
          "downstream, seed 0).")
    hdr = (f"{'T-Box variant':16s}{'fidelity':>10s}{'OCR-in':>10s}"
           f"{'OCR-held':>10s}{'POPE-adv F1':>13s}{'GQA':>10s}")
    print(hdr); print("-" * len(hdr))
    CK = Path(os.environ.get("GROUND_CKPT",
                             "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))
    for v in ("cov25", "cov50", "cov75", "cor10", "cor20"):
        f = CK / f"e09_{v}_s0" / "stage1_metrics.json"
        fid = (f"{json.loads(f.read_text())['fidelity_final']:.3f}"
               if f.exists() else "TBD")
        m = f"ground_e09_{v}"
        row = (f"{v:16s}{fid:>10s}"
               f"{fmt(m, 'captions', 'ocr_in'):>10s}"
               f"{fmt(m, 'captions', 'ocr_held'):>10s}"
               f"{fmt(m, 'pope', 'f1_adversarial'):>13s}"
               f"{fmt(m, 'gqa', 'accuracy'):>10s}")
        print(row)
    f0 = CK / "geometry_s0" / "stage1_metrics.json"
    fid0 = (f"{json.loads(f0.read_text())['fidelity_final']:.3f}"
            if f0.exists() else "TBD")
    print(f"{'full (100%/0%)':16s}{fid0:>10s}"
          f"{fmt('ground_no_lora', 'captions', 'ocr_in'):>10s}"
          f"{fmt('ground_no_lora', 'captions', 'ocr_held'):>10s}"
          f"{fmt('ground_no_lora', 'pope', 'f1_adversarial'):>13s}"
          f"{fmt('ground_no_lora', 'gqa', 'accuracy'):>10s}")


def table_x():
    print("TABLE X. Hyperparameter sweeps (gqa_dev n=500 / captions n=200, "
          "3 seeds; deployed value marked *).")
    print("  λ (ontology gate) — GQA-dev accuracy:")
    for v in ("0.0", "0.25", "0.5", "1.0", "2.0"):
        star = " *" if v == "0.5" else ""
        print(f"    λ={v:5s}{fmt(f'ground_lam{v}', 'gqa_dev', 'accuracy'):>14s}{star}")
    print("  router top-k — GQA-dev accuracy:")
    for v in ("1", "4", "8", "16", "32"):
        star = " *" if v == "8" else ""
        print(f"    k={v:6s}{fmt(f'ground_k{v}', 'gqa_dev', 'accuracy'):>14s}{star}")
    print("  CRD β₀ — OCR-in / OVC (captions n=200):")
    for v in ("1.0", "2.0", "4.0", "8.0"):
        star = " *" if v == "4.0" else ""
        print(f"    β₀={v:5s}{fmt(f'ground_b0{v}', 'captions', 'ocr_in'):>13s}"
              f"{fmt(f'ground_b0{v}', 'captions', 'ovc_in', 1):>12s}{star}")


def table_xi():
    print("TABLE XI. Computational cost (batch 1, 20 COCO images, 256 new "
          "tokens, idle A6000).")
    hdr = (f"{'Method':26s}{'prefill ms':>12s}{'ms/token':>10s}"
           f"{'tokens/s':>10s}{'peak GB':>9s}{'rel. wall':>10s}")
    print(hdr); print("-" * len(hdr))
    rows = [("Qwen2.5-VL-7B (backbone)", "qwen2_5_vl_7b"),
            ("VCD", "vcd"), ("Post-hoc DL verifier", "posthoc_verifier"),
            ("GROUND (ours)", "ground_no_lora")]
    base_wall = None
    data = {}
    for label, m in rows:
        v = cells(m, "cost", "wall_s_per_image")
        data[m] = v
        if m == "qwen2_5_vl_7b" and v:
            base_wall = st.mean(v)
    for label, m in rows:
        pf = cells(m, "cost", "prefill_ms")
        dm = cells(m, "cost", "decode_ms_per_tok")
        ts = cells(m, "cost", "tokens_per_s")
        pk = cells(m, "cost", "peak_mem_gb")
        wl = data[m]
        if not wl:
            print(f"{label:26s}{'TBD':>12s}"); continue
        rel = st.mean(wl) / base_wall if base_wall else float("nan")
        print(f"{label:26s}{st.mean(pf):12.0f}{st.mean(dm):10.1f}"
              f"{st.mean(ts):10.1f}{st.mean(pk):9.1f}{rel:10.2f}×")


def table_xii():
    fs = glob.glob(str(R / "E12" / "*agca_scaling*" / "metrics.json"))
    print("TABLE XII. AGCA scaling with ontology size (ms per call / "
          "peak GB).")
    if not fs:
        print("TBD — scale bench queued."); return
    g = json.loads(Path(fs[0]).read_text())["metrics"]
    hdr = (f"{'|C|':>9s}{'dense':>18s}{'sparse top-m':>18s}"
           f"{'rank-64 (ours)':>18s}")
    print(hdr); print("-" * len(hdr))
    for n in (1000, 10000, 30000, 100000):
        row = f"{n:9d}"
        for mode in ("dense", "sparse", "rank"):
            c = g.get(f"{mode}_{n}", {})
            row += (f"{'OOM':>18s}" if c.get("status") == "OOM" else
                    f"{c.get('ms', 0):10.2f}ms/{c.get('peak_gb', 0):4.1f}GB"
                    .rjust(18))
        print(row)


def table_xiv():
    out = subprocess.run([sys.executable,
                          str(ROOT / "scripts/table14_report.py")],
                         capture_output=True, text=True)
    print(out.stdout.rstrip() or
          f"TABLE XIV. MuSLR by depth — {out.stderr.strip()[:120]}")


def table_xv():
    print("TABLE XV. Router quality (POPE-adv F1 / GQA acc, 3 seeds).")
    hdr = f"{'Router':22s}{'POPE-adv F1':>14s}{'GQA':>12s}"
    print(hdr); print("-" * len(hdr))
    for label, m in [("learned (deployed)", "ground_router_learned"),
                     ("oracle concepts", "ground_router_oracle"),
                     ("random concepts", "ground_router_random")]:
        print(f"{label:22s}"
              f"{fmt(m, 'pope', 'f1_adversarial'):>14s}"
              f"{fmt(m, 'gqa', 'accuracy'):>12s}")


def table_xiii():
    print("TABLE XIII. GROUND vs Qwen2.5-VL-7B backbone (paired bootstrap "
          "10k, example-level, matched seeds, Holm–Bonferroni).")
    files = sorted(glob.glob(str(R / "analysis" / "table13_*.json")))
    if not files:
        print("TBD — run scripts/analyze.py"); return
    hdr = (f"{'Benchmark':12s}{'GROUND':>12s}{'backbone':>12s}{'Δ':>8s}"
           f"{'95% CI':>18s}{'p (Holm)':>10s}")
    print(hdr); print("-" * len(hdr))
    for f in files:
        j = json.loads(Path(f).read_text())
        for b, r in j["results"].items():
            if "bootstrap" not in r:
                print(f"{b:12s}{'MISSING RUNS':>12s}"); continue
            bo = r["bootstrap"]
            ci = f"[{100*bo['ci95'][0]:+.2f},{100*bo['ci95'][1]:+.2f}]"
            p = bo["p_holm"]
            print(f"{b:12s}{100*r['mean_a']:11.2f} {100*r['mean_b']:11.2f} "
                  f"{100*bo['delta']:+7.2f}{ci:>18s}"
                  f"{('<1e-4' if p < 1e-4 else f'{p:.4f}'):>10s}")


STUBS = {
    "VI": "Backbone generality — requires GROUND ports to LLaVA/InternVL "
          "(not yet implemented; Qwen-only in v2).",
    "XVI": "Human evaluation — blinded 200-item pack ready at "
           "reports/human_eval_pack/; awaits annotators.",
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
        elif t == "IX":
            table_ix()
        elif t == "X":
            table_x()
        elif t == "XI":
            table_xi()
        elif t == "XII":
            table_xii()
        elif t == "XIII":
            table_xiii()
        elif t == "XIV":
            table_xiv()
        elif t == "XV":
            table_xv()
        else:
            print(f"TABLE {t}. {STUBS[t]}")
        print()
    sys.stdout = real_stdout
    out = ROOT / "reports/manuscript_tables.txt"
    out.write_text(buf.getvalue())
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
