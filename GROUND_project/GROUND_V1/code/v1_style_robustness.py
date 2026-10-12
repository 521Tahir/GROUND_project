"""W10 language stress tests on o1: the SAME ontology (same compiled semantics, same gold) expressed in different surface forms.
  para     paraphrased rule templates
  shuf     member order permuted
  verbose  an unrelated category's rules appended as a distractor
  neg      exclusions phrased as negated statements
(plus the renamings neutral / misleading, analysed in v1_name_intervention.py and merged here for the summary table).
Methods whose input is the rule TEXT: B1 (rules in context), B1-c (member list in context), B2-7B and B2-32B-CoT compilers (+ the same A4 evidence and
decision rule). GROUND-ONTO consumes the structured T-Box, so a surface change of the rule text cannot change its input; it is listed with that
justification, not as a measurement.
Per style and method: TEST accuracy (all o1 questions) with (i) the ORIGINAL-style DEV threshold (pure intervention) and (ii) the style's own DEV threshold;
NI against the original style; delta error with image-clustered bootstrap CI; for compilers: categories compiled exactly.
Writes results/TABLE_DATA/style_robustness.json."""
import json, os
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
U = json.load(open(f"{O}/user_ontology.json"))
def ld(sp, st): return load(f"{O}/baselines_{sp}_user" + ("" if st == "orig" else f"_st{st}") + ".jsonl")
n_test = sum(1 for _ in open(f"{O}/test_user.jsonl")); n_dev = sum(1 for _ in open(f"{O}/dev_user.jsonl"))
base = {sp: ld(sp, "orig") for sp in ("dev", "test")}; KT = {(q["image_id"], q["category"]): q for q in base["test"]}
keys = sorted(k for k in KT if k[0] in LF and k[0] in OW); gold = [KT[k]["gold"] for k in keys]
OUT = {}
for st in ("para", "shuf", "verbose", "neg"):
    R = {}
    D = {sp: ld(sp, st) for sp in ("dev", "test")}
    if D["test"] and len(D["test"]) >= n_test and D["dev"] and len(D["dev"]) >= n_dev:
        KS = {(q["image_id"], q["category"]): q for q in D["test"]}
        for m, fld in (("B1 (rules in context)", "m_B1_rules"), ("B1-c (member list in context)", "m_B1_compiled")):
            t0 = fit_tau([q[fld] for q in base["dev"]], [q["gold"] for q in base["dev"]]); t1 = fit_tau([q[fld] for q in D["dev"]], [q["gold"] for q in D["dev"]])
            y0 = [KT[k][fld] > t0 for k in keys]; y1 = [KS[k][fld] > t0 for k in keys]; y1r = [KS[k][fld] > t1 for k in keys]
            e0 = [a != g for a, g in zip(y0, gold)]; e1 = [a != g for a, g in zip(y1, gold)]
            R[m] = {"input_unchanged": m.startswith("B1-c") and st in ("verbose", "neg"),   # compiled_text only varies for para/shuf
                    "acc_orig": 100 * (1 - np.mean(e0)), "acc_style_orig_tau": 100 * (1 - np.mean(e1)), "acc_style_own_tau": 100 * np.mean([a == g for a, g in zip(y1r, gold)]),
                    "NI": 100 * np.mean([a == b for a, b in zip(y0, y1)]), "delta_err": 100 * (np.mean(e1) - np.mean(e0)), "delta_err_ci": boot_delta([k[0] for k in keys], e0, e1)}
    else: print(st, "baselines incomplete")
    for tag, suf in (("B2-7B", ""), ("B2-32B-CoT", "_32b_cot")):
        p0, p1 = f"{O}/llm_compiled{suf}.json", f"{O}/llm_compiled{suf}_st{st}.json"
        if not os.path.exists(p1): print(st, tag, "compile missing"); continue
        C0, C1 = json.load(open(p0)), json.load(open(p1))
        sc = lambda i, c: prob(CAL2, feat2, i, c)
        f0 = lambda q: max((sc(q["image_id"], c) for c in (C0.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0)
        f1 = lambda q: max((sc(q["image_id"], c) for c in (C1.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0)
        dev = [q for q in base["dev"] if q["image_id"] in LF and q["image_id"] in OW]
        t0 = fit_tau([f0(q) for q in dev], [q["gold"] for q in dev]); t1 = fit_tau([f1(q) for q in dev], [q["gold"] for q in dev])
        y0 = [f0(KT[k]) > t0 for k in keys]; y1 = [f1(KT[k]) > t0 for k in keys]; y1r = [f1(KT[k]) > t1 for k in keys]
        e0 = [a != g for a, g in zip(y0, gold)]; e1 = [a != g for a, g in zip(y1, gold)]
        ex = lambda C: sum(bool(v["exact"]) for k, v in C.items() if k.startswith("user:"))
        R[f"{tag} + A4 evidence"] = {"acc_orig": 100 * (1 - np.mean(e0)), "acc_style_orig_tau": 100 * (1 - np.mean(e1)), "acc_style_own_tau": 100 * np.mean([a == g for a, g in zip(y1r, gold)]),
                                     "NI": 100 * np.mean([a == b for a, b in zip(y0, y1)]), "delta_err": 100 * (np.mean(e1) - np.mean(e0)), "delta_err_ci": boot_delta([k[0] for k in keys], e0, e1),
                                     "exact_orig": f"{ex(C0)}/29", "exact_style": f"{ex(C1)}/29",
                                     "compile_s_per_category": (float(np.mean([v["gen_s"] for v in C1.values() if v.get("gen_s") is not None])) if any(v.get("gen_s") for v in C1.values()) else None)}
    dev = [q for q in base["dev"] if q["image_id"] in LF and q["image_id"] in OW]
    fo = lambda q: max(prob(CAL2, feat2, q["image_id"], c) for c in U[q["category"]]["members"]); to = fit_tau([fo(q) for q in dev], [q["gold"] for q in dev])
    a = 100 * np.mean([(fo(KT[k]) > to) == g for k, g in zip(keys, gold)])
    R["GROUND-ONTO (A4)"] = {"acc_orig": a, "acc_style_orig_tau": a, "acc_style_own_tau": a, "NI": 100.0, "delta_err": 0.0, "delta_err_ci": [0.0, 0.0],
                             "note": "input is the structured T-Box; the rule text is not an input (invariance by construction, not measured)"}
    OUT[st] = R
json.dump(OUT, open(V1 + "/results/TABLE_DATA/style_robustness.json", "w"), indent=1)
for st, R in OUT.items():
    print("==", st)
    for m, r in R.items(): print(f"  {m:32s} orig {r['acc_orig']:.1f} style {r['acc_style_orig_tau']:.1f} (own tau {r['acc_style_own_tau']:.1f}) NI {r['NI']:.1f} dErr {r['delta_err']:+.2f} {[round(x, 2) for x in r['delta_err_ci']]}" + (f" exact {r['exact_orig']}->{r['exact_style']}" if 'exact_orig' in r else ""))
