"""GROUND V3 confirmatory analysis, exactly as frozen in GROUND_V3/experiments/manifests/V3_CONFIRMATORY_PROTOCOL.md (lock commit 9fba6f8,
2026-10-14T01:12:30Z). Data: ontocontrol/v3 (600 new val2014 images; PartialMix; Bool-V3). Evidence: plain Qwen2.5-VL-7B leaf margins + OWLv2,
calibrated with A4-plain fitted on the historical DEV leaf labels (identical recipe to V2). No trained GROUND component.
Writes GROUND_V3/results/TABLE_DATA/v3_heldout.json."""
import json, os, sys, math, random, collections
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula, eval3, _miss_leaf
from ground_onto.exact_sat import exact_value, equivalent
from ground_onto.semantics import T, F, U
src = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}
exec(src[:src.index("# ---------------- fresh evidence ----------------")], H)                 # imports, GOLD (train+val), A4-plain calibrator (historical DEV)
exec(src[src.index("def boot2"):src.index("def run(")], H); exec(src[src.index("def _leaves_of"):src.index('run("Retail-CLOSED"')], H)
LEAVES = H["LEAVES"]; GOLD = H["GOLD"]; pooled = H["pooled"]; OFF = H["OFF"]; sig = H["sig"]; fit_tau = H["fit_tau"]; boot2 = H["boot2"]; boot_img = H["boot_img"]
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; OV = W + "/ontocontrol/v3"
J = json.load(open(f"{OV}/images.json"))
PQ = {json.loads(l)["image_id"]: json.loads(l)["m"] for l in open(f"{OV}/leaves_qwen7b.jsonl")}
OW = {json.loads(l)["image_id"]: json.loads(l)["s"] for l in open(f"{OV}/owl_scores.jsonl")}
READY = {i for i in J["dev"] + J["test"] if i in PQ and i in OW}
def p(i, c):
    z = float(np.array([PQ[i][c], OW[i].get(c, 0.0), 1.0]) @ pooled)
    if c in OFF: z = float(np.array([z, 1.0]) @ OFF[c])
    return sig(z)
DEC = lambda i, lo, hi: {c: (T if p(i, c) > hi else F if p(i, c) <= lo else U) for c in LEAVES}
OUT = {"protocol": "V3_CONFIRMATORY_PROTOCOL.md (lock 9fba6f8)", "n_ready_images": len(READY), "n_images": len(J["dev"]) + len(J["test"])}
devimgs = [i for i in J["dev"] if i in READY]
allp = np.array([p(i, c) for i in devimgs for c in LEAVES]); LOWS = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
GRID = [(lo, hi) for lo in LOWS for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def pboot(d, imgs, cats, twoway=True):
    b = boot2(imgs, cats, d) if twoway else boot_img(imgs, d)
    return {"delta": 100 * float(np.mean(d)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "p_one_sided": float(max(1e-4, np.mean(b <= 0)))}
# ======================= PartialMix (three-state) =======================
PM = json.load(open(f"{OV}/user_ontology_partialmix.json")); CPM = Compiler(tb(PM), LEAVES)
ld = lambda sp, sfx: [q for q in (json.loads(l) for l in open(f"{OV}/{sp}_user_{sfx}.jsonl")) if q["image_id"] in READY]
qd, qt = ld("dev", "partialmix"), ld("test", "partialmix")
def v3_three(qs, lo, hi): return [decide(CPM, q["category"], DEC(q["image_id"], lo, hi))[0] for q in qs]
def acc3(pred, qs): return float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
best = max(GRID, key=lambda b: (acc3(v3_three(qd, *b), qd), -b[0]))
pm_v3 = v3_three(qt, *best); OUTPM = {"n_test": len(qt), "n_dev": len(qd), "v3_band": list(best)}
def metrics(pred, qs):
    g = [q["gold3"] for q in qs]; n = len(g); P = collections.Counter(pred)
    def prec(c): s = [a == b for a, b in zip(pred, g) if a == c]; return 100 * float(np.mean(s)) if s else None
    def rec(c): s = [a == b for a, b in zip(pred, g) if b == c]; return 100 * float(np.mean(s)) if s else None
    det = [i for i, a in enumerate(pred) if a != "UNKNOWN"]
    return {"acc3": 100 * float(np.mean([a == b for a, b in zip(pred, g)])), "yes_precision": prec("YES"), "yes_recall": rec("YES"), "no_precision": prec("NO"),
            "justified_no_recall": rec("NO"), "unknown_precision": prec("UNKNOWN"), "unknown_recall": rec("UNKNOWN"),
            "unjustified_no_pct": 100 * float(np.mean([a == "NO" and b != "NO" for a, b in zip(pred, g)])), "unknown_freq": 100 * P["UNKNOWN"] / n,
            "coverage": 100 * len(det) / n, "selective_acc": 100 * float(np.mean([pred[i] == g[i] for i in det])) if det else None,
            "macro_f1": float(np.mean([2 * (prec(c) or 0) * (rec(c) or 0) / ((prec(c) or 0) + (rec(c) or 0)) if (prec(c) or 0) + (rec(c) or 0) else 0 for c in ("YES", "NO", "UNKNOWN")]))}
IC = {(r["image_id"], r["category"]): r for r in map(json.loads, open(f"{OV}/partialmix_incontext.jsonl"))} if os.path.exists(f"{OV}/partialmix_incontext.jsonl") else {}
CTRL = {}
if IC and all((q["image_id"], q["category"]) in IC for q in qd + qt):
    K = lambda q: (q["image_id"], q["category"])
    tau = fit_tau([IC[K(q)]["m_bin"] for q in qd], [q["gold3"] == "YES" for q in qd])         # binary: YES vs not-YES on DEV
    binp = ["YES" if IC[K(q)]["m_bin"] > tau else "NO" for q in qt]
    CTRL["(a) B1-c-open binary (forced)"] = binp
    CTRL["(b) (a) with NO read as UNKNOWN"] = ["YES" if a == "YES" else "UNKNOWN" for a in binp]
    CTRL["(c) three-way prompt (argmax)"] = [max(("YES", "NO", "UNKNOWN"), key=lambda k: IC[K(q)]["tri"][k.lower()]) for q in qt]
    cov = np.mean([a != "UNKNOWN" for a in pm_v3]); m = np.array([IC[K(q)]["m_bin"] for q in qt]); keep = set(np.argsort(-np.abs(m - tau))[:int(round(cov * len(qt)))])
    CTRL["(d) (a) + confidence abstention at V3 coverage"] = [binp[i] if i in keep else "UNKNOWN" for i in range(len(qt))]
    OUTPM["incontext_threshold_dev"] = float(tau)
else: OUTPM["controls_missing"] = True
ROWS = {"GROUND-ONTO V3 (exact, three-state)": pm_v3, "GROUND-ONTO V3 with strong-Kleene only (ablation)": [{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(concept_formula(CPM, q["category"]), DEC(q["image_id"], *best), "kleene")] for q in qt]}
ROWS.update(CTRL); OUTPM["methods"] = {k: metrics(v, qt) for k, v in ROWS.items()}
imgs = [q["image_id"] for q in qt]; cats = [q["category"] for q in qt]; ref = np.array([a == q["gold3"] for a, q in zip(pm_v3, qt)], float)
FAM = {}
for tag, key in (("HV3-2a", "(b) (a) with NO read as UNKNOWN"), ("HV3-2b", "(c) three-way prompt (argmax)"), ("HV3-2c", "(d) (a) + confidence abstention at V3 coverage")):
    if key in CTRL:
        c = np.array([a == q["gold3"] for a, q in zip(CTRL[key], qt)], float); r = pboot(ref - c, imgs, cats); OUTPM["methods"][key]["vs_v3"] = r; FAM[f"{tag}: V3 > {key}"] = r["p_one_sided"]
OUTPM["by_gold_state"] = {s: {k: 100 * float(np.mean([a == s for a, q in zip(v, qt) if q["gold3"] == s])) for k, v in ROWS.items()} for s in ("YES", "NO", "UNKNOWN")}
OUT["PartialMix"] = OUTPM
print("PartialMix", {k: round(v["acc3"], 2) for k, v in OUTPM["methods"].items()}, flush=True)
# ======================= Bool-V3 =======================
BV = json.load(open(f"{OV}/user_ontology_boolv3.json")); CB = Compiler(tb(BV), LEAVES)
bd, bt = ld("dev", "boolv3"), ld("test", "boolv3"); gb = np.array([q["gold"] for q in bt]); bimgs = [q["image_id"] for q in bt]; bcats = [q["category"] for q in bt]
def ans(forms, qs, lo, hi):
    o = []
    for q in qs:
        f = forms.get(q["category"])
        if f is None: o.append("NO"); continue
        o.append({T: "YES", F: "NO", U: "UNKNOWN"}[eval3(f, DEC(q["image_id"], lo, hi), "exact")])
    return o
def sel(forms):
    bb = None
    for lo, hi in GRID:
        a_ = ans(forms, bd, lo, hi)
        for pol in ("YES", "NO"):
            acc = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, bd)])
            if bb is None or acc > bb[0] + 1e-12: bb = (acc, lo, hi, pol)
    return bb
force = lambda a_, pol: np.array([(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in a_])
REF = {q: concept_formula(CB, q) for q in {x["category"] for x in bd + bt}}
_, blo, bhi, bpol = sel(REF); pv3 = force(ans(REF, bt, blo, bhi), bpol); OB = {"n_test": len(bt), "n_dev": len(bd), "v3_rule": {"lo": blo, "hi": bhi, "u_policy": bpol}, "methods": {}}
OB["methods"]["GROUND-ONTO V3"] = {"acc": 100 * float(np.mean(pv3 == gb))}
cv3 = (pv3 == gb).astype(float)
bl = {sp: f"{OV}/baselines_{sp}_user_boolv3.jsonl" for sp in ("dev", "test")}
if all(os.path.exists(x) for x in bl.values()):
    BL = {sp: {(r["image_id"], r["category"]): r for r in map(json.loads, open(bl[sp]))} for sp in bl}
    for m, fld in (("B0", "m_B0"), ("B1 (rules in context)", "m_B1_rules"), ("B1-c (compiled definition in context)", "m_B1_compiled")):
        t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in bd], [q["gold"] for q in bd]); pr = np.array([BL["test"][(q["image_id"], q["category"])][fld] > t_ for q in bt])
        r = {"acc": 100 * float(np.mean(pr == gb))}; r.update(pboot(cv3 - (pr == gb).astype(float), bimgs, bcats)); OB["methods"][m] = r
    FAM["HV3-3: V3 > B1-c on Bool-V3"] = OB["methods"]["B1-c (compiled definition in context)"]["p_one_sided"]
cp = f"{OV}/llm_compiled_boolv3_32b_cot.json"
if os.path.exists(cp):
    Cj = json.load(open(cp))
    if os.path.exists(cp.replace(".json", "_retry.json")): Cj.update(json.load(open(cp.replace(".json", "_retry.json"))))
    FORM = {k[5:]: H["parse_robust"](v["raw"]) for k, v in Cj.items() if k.startswith("user:")}
    corr = {q: (FORM.get(q) is not None and equivalent(FORM[q], REF[q])) for q in REF}
    tcats = sorted(set(bcats)); _, clo, chi, cpol = sel(FORM)
    pc_ind = force(ans(FORM, bt, clo, chi), cpol); pc_ctl = force(ans(FORM, bt, blo, bhi), bpol)
    r_ind = {"acc": 100 * float(np.mean(pc_ind == gb)), "band": [clo, chi, cpol]}; r_ind.update(pboot(cv3 - (pc_ind == gb).astype(float), bimgs, bcats))
    r_ctl = {"acc": 100 * float(np.mean(pc_ctl == gb))}; r_ctl.update(pboot(cv3 - (pc_ctl == gb).astype(float), bimgs, bcats))
    OB["methods"]["B2-32B-CoT (independently tuned)"] = r_ind; OB["methods"]["B2-32B-CoT (controlled: V3 band and evaluator)"] = r_ctl
    OB["formula_correct_test"] = {"reference": f"{len(tcats)}/{len(tcats)}", "B2-32B-CoT": f"{sum(corr[c] for c in tcats)}/{len(tcats)}", "parsed": sum(FORM.get(c) is not None for c in tcats),
                                  "wrong": sorted(c for c in tcats if not corr[c]), "at_cap": sum((v.get("gen_tokens") or 0) >= 2400 for v in Cj.values() if isinstance(v, dict))}
dp = f"{OV}/direct_cot_boolv3.jsonl"
if os.path.exists(dp):
    DC = {(r["image_id"], r["category"]): r for r in map(json.loads, open(dp))}; ks = [i for i, q in enumerate(bt) if (q["image_id"], q["category"]) in DC]
    dcc = np.array([(DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] is not None and DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] == bt[i]["gold"]) for i in ks], float)
    r = {"n": len(ks), "acc": 100 * float(dcc.mean()), "v3_same_subset": 100 * float(cv3[ks].mean()), "unparsed": sum(DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] is None for i in ks),
         "at_1024": sum(DC[(bt[i]["image_id"], bt[i]["category"])]["gen_tokens"] >= 1024 for i in ks)}
    r.update(pboot(cv3[ks] - dcc, [bimgs[i] for i in ks], [bcats[i] for i in ks])); OB["methods"]["Direct CoT 7B (subset)"] = r
OUT["Bool-V3"] = OB; print("Bool-V3", {k: round(v["acc"], 2) for k, v in OB["methods"].items()}, flush=True)
# ======================= HV3-1: proof-guided acquisition on Bool-V3 TEST =======================
PREV = {c: float(np.mean([c in GOLD[i] for i in devimgs])) for c in LEAVES}
def lv(f, acc=None):
    acc = [] if acc is None else acc; k = next(iter(f))
    if k == "leaf":
        if f["leaf"] not in acc: acc.append(f["leaf"])
    elif k == "not": lv(f["not"], acc)
    elif k in ("and", "or"): [lv(x, acc) for x in f[k]]
    return acc
def acquire(f, full, strat, rng):
    L = lv(f); g = _miss_leaf(f); acq = {}; n = 0
    st = lambda: {c: acq.get(c, U) for c in L}; v = eval3(f, st(), "exact"); order = sorted(L, key=lambda c: -PREV[c]) if strat != "random" else rng.sample(L, len(L))
    while (v == U or strat == "exhaustive") and len(acq) < len(L):
        if strat == "proof":
            _, mt, mf = exact_value(g, st(), want_models=True); diff = [c for c in L if c not in acq and mt.get(c) != mf.get(c)]
            nxt = max(diff, key=lambda c: PREV[c]) if diff else next(c for c in order if c not in acq)
        else: nxt = next(c for c in order if c not in acq)
        acq[nxt] = full[nxt]; n += 1; v = eval3(f, st(), "exact")
    return v, n
AQ = {s: [] for s in ("exhaustive", "prevalence", "random", "proof")}; agree = collections.Counter()
for q in bt:
    f = REF[q["category"]]; full = DEC(q["image_id"], blo, bhi); refv = eval3(f, full, "exact")
    for s in AQ:
        v, n = acquire(f, full, s, random.Random(f"{q['image_id']}|{q['category']}")); AQ[s].append(n); agree[s] += (v == refv)
sav = np.array(AQ["prevalence"], float) - np.array(AQ["proof"], float); r = pboot(sav / 100.0, bimgs, bcats, twoway=False)      # pboot reports 100*mean
OUT["acquisition_Bool-V3"] = {s: {"mean_queries": float(np.mean(v)), "agree_with_full_evidence": f"{agree[s]}/{len(bt)}"} for s, v in AQ.items()}
OUT["acquisition_Bool-V3"]["saving_proof_vs_prevalence"] = {"mean": float(sav.mean()), "ci95_images": r["ci95"], "p_one_sided": r["p_one_sided"],
                                                             "questions_fewer": int((sav > 0).sum()), "questions_more": int((sav < 0).sum())}
FAM["HV3-1: proof-guided < prevalence queries (Bool-V3)"] = r["p_one_sided"] if agree["proof"] == len(bt) else 1.0
print("acquisition", OUT["acquisition_Bool-V3"], flush=True)
# ======================= Holm =======================
ks_ = sorted(FAM, key=FAM.get); adj = {}; run = 0.0
for j, k in enumerate(ks_): run = max(run, min(1.0, (len(ks_) - j) * FAM[k])); adj[k] = run
OUT["preregistered"] = {"raw_p_one_sided": FAM, "holm_p": adj, "family_size": len(FAM)}
print(json.dumps(OUT["preregistered"], indent=1))
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_heldout.json", "w"), indent=1, default=float)
