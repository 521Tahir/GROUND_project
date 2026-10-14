"""V3 Phase 4: separate compilation quality from operating-point (threshold/band) effects. POST-REVIEW analysis on the V2 fresh data (Retail-CLOSED,
Bool-V2; inspected in V2) — not confirmatory.

For each benchmark, every compiler (reference = GROUND-ONTO's validating compiler; B2-7B; B2-32B; B2-32B-CoT) is evaluated in two settings:
  independent : each pipeline selects its own band and U-policy on DEV (the V2 protocol, reproduced here deterministically; the selected
                bands are now RECORDED — V2 did not record the compilers' bands);
  controlled  : every pipeline uses GROUND-ONTO V2's DEV-selected band and U-policy, the same evidence and the same exact (SAT) evaluator, so
                ONLY the compiled formula differs.
Also reported per compiler: exact formula / member-set correctness, additions and omissions (flat), questions whose answer differs from the
reference compiler's and the share of those due to compilation (by construction all of them in the controlled setting), and paired
image-clustered bootstrap CIs of accuracy differences vs the reference compiler. Writes GROUND_V3/results/TABLE_DATA/v3_compiler_matched.json."""
import json, os, sys
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula, eval3
from ground_onto.semantics import T, F, U
from ground_onto.exact_sat import equivalent
src = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(src[:src.index("# ---------------- generic evaluation of one benchmark")], H)
exec(src[src.index("def boot2"):src.index("def run(")], H)
pb = src[src.index("def _leaves_of"):src.index('run("Retail-CLOSED"')]; exec(pb, H)
P = H["p"]; LEAVES = H["LEAVES"]; OV = H["OV"]
def answers(forms, qs, lo, hi):
    out = []
    for q in qs:
        f = forms.get(q["category"])
        if f is None: out.append("NO"); continue
        dec = {c: (T if P(q["image_id"], c) > hi else F if P(q["image_id"], c) <= lo else U) for c in LEAVES}
        out.append({T: "YES", F: "NO", U: "UNKNOWN"}[eval3(f, dec, "exact")])
    return out
def select(forms, qd, lows):
    best = None
    for lo in lows:
        for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}):
            if hi <= lo: continue
            a_ = answers(forms, qd, lo, hi)
            for pol in ("YES", "NO"):
                acc = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, qd)])
                if best is None or acc > best[0] + 1e-12: best = (acc, lo, hi, pol)
    return best
OUT = {"status": "post-review analysis on V2 fresh data (inspected); not confirmatory"}
for name, onto, sfx, bmode in (("Retail-CLOSED", "user_ontology_retail_2021.json", "_retail_2021", False), ("Bool-V2", "user_ontology_boolv2.json", "_boolv2", True)):
    Uo = json.load(open(f"{OV}/{onto}")); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}, LEAVES)
    ld = lambda sp: [q for q in (json.loads(l) for l in open(f"{OV}/{sp}_user{sfx}.jsonl")) if q["image_id"] in H["READY"]]
    qd, qt = ld("dev"), ld("test"); g = np.array([q["gold"] for q in qt]); imgs = [q["image_id"] for q in qt]; cats = [q["category"] for q in qt]
    allp = np.array([P(i, c) for i in H["J"]["dev"] if i in H["READY"] for c in LEAVES]); lows = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
    cats_all = {q["category"] for q in qd + qt}
    COMP = {"reference": {q: concept_formula(C, q) for q in cats_all}}
    for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
        pth = f"{OV}/llm_compiled{sfx}{suf}.json" if not bmode else f"{OV}/llm_compiled_boolv2{suf}.json"
        Cj = json.load(open(pth)); rt = pth.replace(".json", "_retry.json")
        if os.path.exists(rt): Cj.update(json.load(open(rt)))
        F_ = {}
        for k, v in Cj.items():
            if not k.startswith("user:"): continue
            q = k[5:]
            if bmode: F_[q] = H["parse_robust"](v["raw"])
            else: F_[q] = {"or": [{"leaf": c} for c in v["members"]]} if v["members"] else None
        COMP[tag] = F_
    ref_sel = select(COMP["reference"], qd, lows); R = {"reference_band": {"lo": ref_sel[1], "hi": ref_sel[2], "u_policy": ref_sel[3]}, "compilers": {}}
    ref_ctrl = None
    for tag, forms in COMP.items():
        sel = select(forms, qd, lows)
        ind = answers(forms, qt, sel[1], sel[2]); pi = np.array([(a == "YES") or (a == "UNKNOWN" and sel[3] == "YES") for a in ind])
        ctl = answers(forms, qt, ref_sel[1], ref_sel[2]); pc = np.array([(a == "YES") or (a == "UNKNOWN" and ref_sel[3] == "YES") for a in ctl])
        if tag == "reference": ref_ctrl = pc
        correct = {q: (forms.get(q) is not None and equivalent(forms[q], concept_formula(C, q))) for q in cats_all}           # exact (SAT)
        correct_v2 = {q: (forms.get(q) is not None and H["equivalent_ref"](forms[q], concept_formula(C, q))) for q in cats_all}  # V2 harness (sampling above 16 vars)
        r = {"selected_band_independent": {"lo": sel[1], "hi": sel[2], "u_policy": sel[3]}, "acc_independent": 100 * np.mean(pi == g), "acc_controlled": 100 * np.mean(pc == g),
             "formulas_correct_test": f"{sum(correct[c] for c in set(cats))}/{len(set(cats))}", "formulas_correct_all": f"{sum(correct.values())}/{len(correct)}",
             "formulas_correct_test_v2_sampling_check": f"{sum(correct_v2[c] for c in set(cats))}/{len(set(cats))}",
             "categories_v2_check_wrongly_marked_correct": sorted(c for c in cats_all if correct_v2[c] and not correct[c])}
        if not bmode and tag != "reference":
            add = om = 0
            for c in set(cats):
                f = forms.get(c); mem = {x["leaf"] for x in f["or"]} if f else set(); ref = set(C.R[c].leaves)
                add += len(mem - ref); om += len(ref - mem)
            r.update({"added_members_test_categories": add, "omitted_members_test_categories": om})
        if tag != "reference":
            dc = (ref_ctrl == g).astype(float) - (pc == g).astype(float); bi = H["boot_img"](imgs, dc); b2 = H["boot2"](imgs, cats, dc)
            r.update({"controlled_delta_ref_minus": 100 * dc.mean(), "controlled_ci_img": [float(np.percentile(bi, 2.5)), float(np.percentile(bi, 97.5))],
                      "controlled_ci_twoway": [float(np.percentile(b2, 2.5)), float(np.percentile(b2, 97.5))],
                      "controlled_answers_differ": int((pc != ref_ctrl).sum()), "controlled_differ_in_wrong_formula_categories": int(sum(1 for i, c in enumerate(cats) if pc[i] != ref_ctrl[i] and not correct[c]))})
        R["compilers"][tag] = r
        print(name, tag, {k: v for k, v in r.items() if "ci" not in k}, flush=True)
    OUT[name] = R
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_compiler_matched.json", "w"), indent=1, default=float)
