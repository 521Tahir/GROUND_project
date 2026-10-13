"""Phase 14: component-replacement ablation on the HISTORICAL flat benchmarks (DEV selection, TEST once).
Factors (every cell uses the SAME decision procedure and its own DEV selection):
  compiler  exact reasoner lists | B2-7B | B2-32B | B2-32B-CoT (model-generated lists) | CHiLS-name (32B, name only)
  evidence  oracle labels (perfect perception) | plain-Qwen margin | OWLv2 only | A0-fused (GROUND lens; = V1's A1 after calibration) |
            A4-plain (plain margin + OWLv2) | A4 (fused + OWLv2, V1 deployed)
            every non-oracle source is calibrated with the same pooled + per-leaf-offset logistic fitted on DEV leaf labels
  rule      V1: max_{c in L} p > tau (one DEV threshold) | V2: banded leaf decisions + exact value, band and U-policy on DEV |
            V2-abstain: V2 band, UNKNOWN kept as an abstention (selective accuracy and coverage reported)
For flat union concepts with complete evidence the exact value is T iff max_{c in L} p > hi, F iff max <= lo, U otherwise (unate formula, P8c);
this closed form is asserted against ground_onto.decide on every DEV question of the first cell of each benchmark.
Writes GROUND_V2/results/TABLE_DATA/ablation.json."""
import json, os, sys, math
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide
from ground_onto.semantics import T, F, U
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
IMG = sorted(set(LF) & set(OW) & set(PQ)); LI = {c: j for j, c in enumerate(LEAVES)}; II = {i: j for j, i in enumerate(IMG)}
DEVI = [i for i in dev_imgs if i in II]
def calibrate(feat):
    """pooled + per-leaf-offset logistic on DEV leaf labels (the A4 recipe), returns an |IMG| x |LEAVES| probability matrix"""
    X = [feat(i, c) + [1.0] for i in DEVI for c in LEAVES]; y = [c in GOLD[i] for i in DEVI for c in LEAVES]; w = fit_logistic(X, y)
    P = np.zeros((len(IMG), len(LEAVES)))
    for c in LEAVES:
        xs = np.array([feat(i, c) + [1.0] for i in IMG]); z = xs @ w
        yd = [c in GOLD[i] for i in DEVI]
        if sum(yd) >= 3:
            zd = np.array([feat(i, c) + [1.0] for i in DEVI]) @ w; wo = fit_logistic(np.c_[zd, np.ones(len(zd))], yd, l2=5.0); z = np.c_[z, np.ones(len(z))] @ wo
        P[:, LI[c]] = 1 / (1 + np.exp(-z))
    return P
EV = {"oracle labels": np.array([[float(c in GOLD[i]) for c in LEAVES] for i in IMG]),
      "plain-Qwen margin": calibrate(lambda i, c: [PQ[i][c]]), "OWLv2 only": calibrate(lambda i, c: [OW[i].get(c, 0.0)]),
      "A0 fused (GROUND lens)": calibrate(lambda i, c: [s_f(i, c)]), "A4-plain (plain margin + OWLv2)": calibrate(lambda i, c: [PQ[i][c], OW[i].get(c, 0.0)]),
      "A4 (fused + OWLv2; V1 deployed)": np.array([[prob(CAL2, feat2, i, c) for c in LEAVES] for i in IMG])}
# (V1's A1 = the A0 score with the same pooled + per-leaf calibration, i.e. identical to 'A0 fused (GROUND lens)' here; not repeated)
OUT = {"evidence_sources": list(EV), "benchmarks": {}}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages"), ("_lex", "o1-misleading"), ("_o2_lex", "o2-misleading")):
    Uo = json.load(open(f"{O}/user_ontology{sfx}.json"))
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in II]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in II]
    COMP = {"exact reasoner": {q: Uo[q]["members"] for q in Uo}}
    for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
        p = f"{O}/llm_compiled{sfx}{suf}.json"
        if os.path.exists(p): Cj = json.load(open(p)); COMP[tag] = {q: (Cj.get(f"user:{q}", {}).get("members") or []) for q in Uo}
    chp = f"{O}/chils_subclasses.json"
    if os.path.exists(chp):
        CH = json.load(open(chp)).get(sfx, {})
        if all(q in CH for q in Uo): COMP["CHiLS-name (32B, name only)"] = {q: CH[q]["members"] for q in Uo}
    gd = np.array([q["gold"] for q in qd]); gt = np.array([q["gold"] for q in qt])
    R = {"n_test": len(qt), "n_dev": len(qd), "cells": {}}
    Cref = Compiler({k: {"rules": v["rules"]} for k, v in Uo.items()}, LEAVES); checked = False
    for cn_, mem in COMP.items():
        idx = {q: [LI[c] for c in m if c in LI] for q, m in mem.items()}
        for en, P in EV.items():
            mx = lambda qs: np.array([P[II[q["image_id"]], idx[q["category"]]].max() if idx[q["category"]] else 0.0 for q in qs])
            md, mt = mx(qd), mx(qt)
            # V1 rule
            t1 = fit_tau(list(md), list(gd)); a_v1 = 100 * np.mean((mt > t1) == gt)
            # V2 banded, DEV selection over the same grid as v2_heldout / v2_m3_semantics
            lows = sorted(set(np.quantile(P[[II[i] for i in DEVI]].ravel(), np.linspace(0.80, 0.99, 25)).round(4))) if en != "oracle labels" else [0.5]
            best = None
            for lo in lows:
                for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}):
                    if hi <= lo: continue
                    ans = np.where(md > hi, 1, np.where(md <= lo, 0, -1))
                    for pol in (1, 0):
                        acc_ = np.mean(np.where(ans == -1, pol, ans) == gd)
                        if best is None or acc_ > best[0] + 1e-12: best = (acc_, lo, hi, pol)
            _, lo, hi, pol = best; at = np.where(mt > hi, 1, np.where(mt <= lo, 0, -1)); det = at != -1
            if not checked and cn_ == "exact reasoner":
                for q, a in zip(qd, np.where(md > hi, 1, np.where(md <= lo, 0, -1))):
                    dec = {c: (T if P[II[q["image_id"]], LI[c]] > hi else F if P[II[q["image_id"]], LI[c]] <= lo else U) for c in LEAVES}
                    assert {"YES": 1, "NO": 0, "UNKNOWN": -1}[decide(Cref, q["category"], dec)[0]] == a
                checked = True
            R["cells"][f"{cn_} | {en}"] = {"compiler": cn_, "evidence": en, "acc_v1_rule": a_v1, "acc_v2": 100 * np.mean(np.where(at == -1, pol, at) == gt),
                                           "v2_band": [lo, hi], "v2_u_policy": "YES" if pol else "NO", "v2_coverage": 100 * det.mean(),
                                           "v2_selective_acc": 100 * np.mean(at[det] == gt[det]) if det.any() else None}
    R["closed_form_checked_against_decide"] = checked
    OUT["benchmarks"][name] = R
    print(name, {k: round(v["acc_v2"], 2) for k, v in R["cells"].items() if v["compiler"] == "exact reasoner"}, flush=True)
json.dump(OUT, open(V2 + "/results/TABLE_DATA/ablation.json", "w"), indent=1, default=float)
