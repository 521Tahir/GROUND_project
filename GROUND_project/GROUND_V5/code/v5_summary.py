"""Writes GROUND_V5/results/summary_numbers_v5.md from the V5 result JSON (no number typed by hand): the deficit-resolution table (each V3 deficit
with the V5 outcome), the confirmatory hypotheses (when v5_confirmatory.json exists), per-benchmark GROUND-V5 vs best baseline vs best own variant,
acquisition and cost. Usage: python3 v5_summary.py"""
import json, os
R = "/home/tahirahmad/GROUND_project/GROUND_V5/results"; L = []
def load(f): p = f"{R}/{f}"; return json.load(open(p)) if os.path.exists(p) else None
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; ci = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
def row_set(name, R_, acck):
    g = R_["methods"]["GROUND-ONTO V5"][acck]
    bl = max(((v[acck], m) for m, v in R_["methods"].items() if m != "GROUND-ONTO V5" and not m.startswith("own variant")), default=(None, "-"))
    ov = max(((v[acck], m) for m, v in R_["methods"].items() if m.startswith("own variant")), default=(None, "-"))
    dv = R_["methods"].get(ov[1], {}); dci = ci(dv["ci95"]) if "ci95" in dv else ""
    return f"| {name} | {R_['selected']['member']} | {f2(g)} | {bl[1].replace('own variant: ', '')} {f2(bl[0]) if bl[0] is not None else ''} | {ov[1].replace('own variant: ', '')} {f2(ov[0]) if ov[0] is not None else ''} {dci} |"
L += ["# GROUND V5 — generated summary numbers", "", "Every value below is read from `GROUND_V5/results/*.json` by `v5_summary.py`.", ""]
C = load("v5_confirmatory.json")
if C:
    L += ["## Confirmatory (V5 fresh split, single run)", "", "| Hypothesis | raw p | Holm p | holds |", "|---|---|---|---|"]
    for k, v in C["preregistered"]["raw_p_one_sided"].items(): h = C["preregistered"]["holm_p"][k]; L.append(f"| {k} | {v:.2g} | {h:.2g} | {'yes' if h < 0.05 else 'no'} |")
    L += ["", "| Benchmark | deployed member | GROUND-V5 | best baseline | best own variant (Δ CI vs V5) |", "|---|---|---|---|---|"]
    L.append(row_set("PartialMix-V5", C["PartialMix-V5"], "acc3")); L.append(row_set("Bool-V5", C["Bool-V5"], "acc"))
    g = C["PartialMix-V5"]["methods"]["GROUND-ONTO V5"]; L.append(f"\nPartialMix-V5 GROUND-V5: YES recall {f1(g['yes_recall'])}, NO recall {f1(g['justified_no_recall'])}, UNKNOWN recall {f1(g['unknown_recall'])}, unjustified NO {f2(g['unjustified_no_pct'])}%, certified {f1(g['certified_share'])}% at {f1(g['certified_acc'] or 0)}% accuracy; UNKNOWN kinds {g.get('unknown_kinds')}.")
    if "HV5-4_exactness_T11_T12" in C["Bool-V5"]: e = C["Bool-V5"]["HV5-4_exactness_T11_T12"]; L.append(f"\nExactness (T11–T12, n={e['n']}): exact determinate {e['exact_determinate']}, Kleene determinate {e['kleene_determinate']}, differ {f1(e['differ_pct'])}%, accuracy on determinate: exact {f1(e['exact_determinate_acc'] or 0)} vs Kleene {f1(e['kleene_determinate_acc'] or 0)}.")
    A = C.get("acquisition_Bool-V5", {}); L.append("\nAcquisition (Bool-V5): " + ", ".join(f"{k} {f2(v['mean_queries'])}" for k, v in A.items() if isinstance(v, dict) and "mean_queries" in v) + f"; eig_det vs eig saved {f2(A['eig_det_vs_eig']['mean_queries_saved'])} {ci(A['eig_det_vs_eig']['ci95'])}.")
    L.append("")
L += ["## Post-hoc re-runs on the earlier benchmarks (inspected TEST splits)", "", "| Benchmark | deployed member | GROUND-V5 | best baseline | best own variant (Δ CI vs V5) |", "|---|---|---|---|---|"]
P3 = load("v5_confirmatory_v3.json")
if P3: L.append(row_set("PartialMix (V3)", P3["PartialMix-V5"], "acc3")); L.append(row_set("Bool-V3", P3["Bool-V5"], "acc"))
for S in ("v2", "hist"):
    Pj = load(f"v5_posthoc_{S}.json")
    if Pj:
        for b, R_ in Pj["benchmarks"].items():
            if "methods" in R_: L.append(row_set(b, R_, "acc"))
Pj = load("v5_posthoc_v2.json")
if Pj and "open_reading" in Pj["benchmarks"].get("Retail-CLOSED", {}):
    L += ["", "Retail open reading: " + "; ".join(f"{m}: unjustified NO {f1(v['unjustified_no_pct'])}%, open acc {f1(v['open_acc'])}" for m, v in Pj["benchmarks"]["Retail-CLOSED"]["open_reading"].items())]
A = load("v5_acquisition_study.json")
if A: L += ["", "Acquisition (Bool-V3, post-hoc): " + ", ".join(f"{s} {f2(v['mean_queries'])}" for s, v in A["policies"].items()) + f"; eig_det vs eig saved {f2(A['savings']['eig_det_vs_eig']['mean'])} {ci(A['savings']['eig_det_vs_eig']['ci95'])}."]
B = load("v5_batchbench.json")
if B: s = B["summary_seconds"]; L += ["", f"Batching (20 images, median s): 80 leaves sequential {s['seq80']['median']:.3f} vs batched {s['batch80']['median']:.3f}; 13 leaves {s['seq13']['median']:.3f} vs {s['batch13']['median']:.3f}; B1-c suffix {s['b1c_suffix']['median']:.3f}; prefill {s['prefill']['median']:.3f}; max |margin diff| {B['max_abs_margin_diff_batch_vs_seq']:.3f}."]
Co = load("v5_cost.json")
if Co:
    s = Co["summary_seconds"]; L += ["", "Cost (V5 DEV images, median s per image): " + "; ".join(f"{w}: V5 batched {s[w+'_onto_batched_full']['median']:.2f}, MLLM-only {s[w+'_onto_batched_mllm']['median']:.2f}, B1-c cached {s[w+'_b1c_cached' if w != 'W4' else 'W4_b1c_cached_memo']['median']:.2f}" for w in ("W1", "W2", "W3", "W4") if w + "_onto_batched_full" in s)]
for S in ("v3", "v2", "hist", "v5"):
    E = load(f"v5_evidence_{S}.json")
    if E: L += ["", f"Leaf calibration {S} TEST: " + "; ".join(f"{v} AUROC {E['variants'][v]['test']['auroc']:.4f} FNR@0.5 {E['variants'][v]['test']['fnr_at_0.5']:.3f}" for v in ("A4h", "A4", "A5", "MLLM") if v in E["variants"])]
open(f"{R}/summary_numbers_v5.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
