"""GROUND V5 confirmatory analysis (locked with GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md before any model output exists on the V5 images).
Run exactly once after all outputs exist; stdout archived. OC_V5_DRY=1 redirects every TEST read to DEV (dry run; TEST never touched).
OC_V5_OV=<dir> / OC_V5_CAL=<prefix> point at another benchmark directory and calibration tables (used only for the pre-lock dry run on V3 data).

Inputs (ontocontrol/v5): {dev,test}_user_partialmix.jsonl, {dev,test}_user_boolv3.jsonl (= Bool-V5), user_ontology_*.json, images.json,
  calib/v5_<variant>.json (v5_evidence.py), evidence/v5_owl_coco.jsonl (detector prior for acquisition),
  partialmix_incontext.jsonl (oc_v3_partial.py, OC_PM_SET=v5), baselines_{dev,test}_user_boolv3.jsonl, llm_compiled_boolv3_32b_cot.json,
  direct_cot_boolv3.jsonl (oc_bool_gpu.py with OC_ODIR=.../v5 OC_BOOL_SFX=boolv3).
Decision family and selection: GROUND_V5/prereg/v5_rule_config.json (locked). Writes GROUND_V5/results/v5_confirmatory.json."""
import json, os, sys, math, random, collections, itertools, time
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import GroundV5, Agg, bounds, three_state, forced, leaves_of, externals_of, next_leaf
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula, _miss_leaf
from ground_onto.exact_sat import exact_value, equivalent
from ground_onto.semantics import T, F, U
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; OV = os.environ.get("OC_V5_OV", f"{W}/ontocontrol/v5"); CALP = os.environ.get("OC_V5_CAL", f"{W}/ontocontrol/v5/calib/v5")
EVP = os.environ.get("OC_V5_EVID", f"{W}/ontocontrol/v5/evidence/v5"); DRY = bool(os.environ.get("OC_V5_DRY"))
CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json")); NB = int(os.environ.get("OC_V5_NB", 10000))
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}
exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H)       # LEAVES, GOLD, fit_tau, parse_robust, ...
exec(V2src[V2src.index("def boot2"):V2src.index("def run(")], H)
LEAVES, GOLD, fit_tau, boot2, boot_img = H["LEAVES"], H["GOLD"], H["fit_tau"], H["boot2"], H["boot_img"]
J = json.load(open(f"{OV}/images.json")); DEV, TEST = J["dev"], J["test"]; TESTSP = "dev" if DRY else "test"
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def ld(sp, sfx): return [json.loads(l) for l in open(f"{OV}/{sp}_user_{sfx}.jsonl")]
def pboot(d, imgs, cats, twoway=True, thresh=0.0):
    b = boot2(imgs, cats, d) if twoway else boot_img(imgs, d)
    return {"delta": 100 * float(np.mean(d)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "p_one_sided": float(max(1e-4, np.mean(b <= thresh)))}
OUT = {"protocol": "V5_CONFIRMATORY_PROTOCOL.md", "dry_run": DRY, "benchmark_dir": OV, "config": CFG, "nb": NB}
# ---------------- calibrated leaf probabilities (DEV-fitted tables; v5_evidence.py) ----------------
calv = CFG["calibrator"] if os.path.exists(f"{CALP}_{CFG['calibrator']}.json") else CFG["calibrator_fallback"]
P = {int(i): v for i, v in json.load(open(f"{CALP}_{calv}.json")).items()}; OUT["calibrator_used"] = calv
def p(i, c): return P[i][c]
def scores_of(i, f): return {c: P[i][c] for c in leaves_of(f)}
DEV = [i for i in DEV if i in P]; TEST = [i for i in TEST if i in P]
cal_s = np.array([P[i][c] for i in DEV for c in LEAVES]); cal_y = np.array([int(c in GOLD[i]) for i in DEV for c in LEAVES]); cal_g = np.array([c for i in DEV for c in LEAVES])
allp = np.array([p(i, c) for i in DEV for c in LEAVES]); LOWS = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
GRID = [(lo, hi) for lo in LOWS for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]
DECb = lambda i, lo, hi: {c: (T if p(i, c) > hi else F if p(i, c) <= lo else U) for c in LEAVES}
AGGS = [Agg(k["kind"], k.get("L", 1.0)) for k in CFG["agg_candidates"]]
def agg_name(agg): return agg.kind if agg.kind != "frank" else f"frank:{agg.L:g}"
def family_rank(name):
    base = name.split(":")[0] if not name.startswith("hybrid") else "hybrid_" + name.split("_", 1)[1].split(":")[0]
    return CFG["family_order"].index(base) if base in CFG["family_order"] else 99
# ===================================================== PartialMix-V5 =====================================================
PM = json.load(open(f"{OV}/user_ontology_partialmix.json")); CPM = Compiler(tb(PM), LEAVES)
qd = [q for q in ld("dev", "partialmix") if q["image_id"] in P]; qt = [q for q in ld(TESTSP, "partialmix") if q["image_id"] in P]
PMf = {q["category"]: concept_formula(CPM, q["category"]) for q in qd + qt}; imgs_pm = [q["image_id"] for q in qt]; cats_pm = [q["category"] for q in qt]
def acc3(pred, qs): return float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
def metrics(pred, qs):
    g = [q["gold3"] for q in qs]; n = len(g)
    def rec(c): s = [a == b for a, b in zip(pred, g) if b == c]; return 100 * float(np.mean(s)) if s else None
    det = [i for i, a in enumerate(pred) if a != "UNKNOWN"]
    return {"acc3": 100 * acc3(pred, qs), "yes_recall": rec("YES"), "justified_no_recall": rec("NO"), "unknown_recall": rec("UNKNOWN"),
            "unjustified_no_pct": 100 * float(np.mean([a == "NO" and b != "NO" for a, b in zip(pred, g)])), "coverage": 100 * len(det) / n,
            "selective_acc": 100 * float(np.mean([pred[i] == g[i] for i in det])) if det else None}
def pm_band(qs, lo, hi): return [A3[eval3(PMf[q["category"]], DECb(q["image_id"], lo, hi), "exact")] for q in qs]
def pm_bounds(qs, agg): return [bounds(PMf[q["category"]], scores_of(q["image_id"], PMf[q["category"]]), agg) for q in qs]
def best_ab(Bd, keep=None):
    best = None
    for a in CFG["a_grid"]:
        for b in CFG["b_grid"]:
            if b > a: continue
            pr = [three_state(x[0], x[1], a, b) if (keep is None or keep[k] == "UNKNOWN") else keep[k] for k, x in enumerate(Bd)]; s = acc3(pr, qd)
            if best is None or s > best[0] + 1e-12: best = (s, a, b)
    return best
# every family member: DEV selection -> (dev_acc, op, predictor for a question list)
CAND = {}
tc = max(LOWS + [0.5], key=lambda t: (acc3(pm_band(qd, t, t), qd), -t)); CAND["crisp"] = (acc3(pm_band(qd, tc, tc), qd), {"tau": tc}, lambda qs: pm_band(qs, tc, tc))
bb = max(GRID, key=lambda b_: (acc3(pm_band(qd, *b_), qd), -b_[0])); CAND["band"] = (acc3(pm_band(qd, *bb), qd), {"band": list(bb)}, lambda qs, bb=bb: pm_band(qs, *bb))
vbd = pm_band(qd, *bb)
for agg in AGGS:
    Bd = pm_bounds(qd, agg); s, a, b = best_ab(Bd)
    CAND[agg_name(agg)] = (s, {"agg": agg.describe(), "a": a, "b": b}, lambda qs, agg=agg, a=a, b=b: [three_state(x[0], x[1], a, b) for x in pm_bounds(qs, agg)])
    if agg.kind in ("product", "godel") or (agg.kind == "frank" and agg.L == 3.0):
        s2, a2, b2 = best_ab(Bd, keep=vbd)
        CAND["hybrid_" + agg_name(agg)] = (s2, {"band": list(bb), "agg": agg.describe(), "a": a2, "b": b2},
            lambda qs, agg=agg, a=a2, b=b2, bb=bb: [v if v != "UNKNOWN" else three_state(x[0], x[1], a, b) for v, x in zip(pm_band(qs, *bb), pm_bounds(qs, agg))])
order = sorted(CAND, key=lambda n: (-round(CAND[n][0], 12), family_rank(n), n)); SEL_PM = order[0]
pred_pm = CAND[SEL_PM][2](qt); ref_pm = np.array([a == q["gold3"] for a, q in zip(pred_pm, qt)], float)
# certified flag (credal_first): exact value under per-leaf CRC decisions at alpha is determinate and agrees with the deployed answer
SYS = GroundV5({"agg": "product", "a": 0.5, "b": 0.5, "t": 0.5, "alpha": CFG["alpha"], "tier_policy": "credal_first"}); SYS.fit_crc(cal_s, cal_y, cal_g, LEAVES)
def certified(f, i, ans): v = eval3(f, SYS.crc_decisions(scores_of(i, f)), "exact"); return v != U and A3[v] == ans
cert_pm = [certified(PMf[q["category"]], q["image_id"], a) for q, a in zip(qt, pred_pm)]
def unknown_kind(f, i): crisp = {c: (T if p(i, c) > 0.5 else F) for c in leaves_of(f)}; return "definitional" if eval3(f, crisp, "exact") == U else "perceptual"
OUTPM = {"n_test": len(qt), "n_dev": len(qd), "selected": {"member": SEL_PM, "op": CAND[SEL_PM][1], "dev_acc3": 100 * CAND[SEL_PM][0]},
         "dev_selection": [{"member": n, "dev_acc3": 100 * CAND[n][0], "op": CAND[n][1]} for n in order], "methods": {}}
OUTPM["methods"]["GROUND-ONTO V5"] = {**metrics(pred_pm, qt), "certified_share": 100 * float(np.mean(cert_pm)), "certified_acc": 100 * float(np.mean([c_ for c_, ok in zip(ref_pm, cert_pm) if ok])) if any(cert_pm) else None,
    "risk_bound_mean": float(np.mean([min(1.0, len(leaves_of(PMf[q["category"]])) * CFG["alpha"]) for q, ok in zip(qt, cert_pm) if ok])) if any(cert_pm) else None,
    "unknown_kinds": dict(collections.Counter(unknown_kind(PMf[q["category"]], q["image_id"]) for q, a in zip(qt, pred_pm) if a == "UNKNOWN"))}
FAM = {}
def add(name, pred, test_key=None, thresh=0.0, extra=None):
    c = np.array([a == q["gold3"] for a, q in zip(pred, qt)], float); r = {**metrics(pred, qt), **pboot(ref_pm - c, imgs_pm, cats_pm, thresh=thresh), **(extra or {})}
    OUTPM["methods"][name] = r
    if test_key: FAM[test_key] = r["p_one_sided"]
    return r
for n in order[1:]:   # own variants with their own DEV operating points; HV5-2: non-inferiority of the selected member at 1 point
    key = {"product": "HV5-2a: V5 non-inferior to WMC (1pt)", "crisp": "HV5-2b: V5 non-inferior to crisp (1pt)"}.get(n)
    add(f"own variant: {n}", CAND[n][2](qt), key, thresh=-0.01 if key else 0.0, extra={"op": CAND[n][1]})
if SEL_PM in ("product", "crisp"):   # the selected member is itself one of the two reference variants: the test is trivially satisfied (delta = 0)
    FAM["HV5-2a: V5 non-inferior to WMC (1pt)" if SEL_PM == "product" else "HV5-2b: V5 non-inferior to crisp (1pt)"] = 1e-4
icp = f"{OV}/partialmix_incontext.jsonl"
if os.path.exists(icp):
    IC = {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(icp))}; K = lambda q: (q["image_id"], q["category"])
    if all(K(q) in IC for q in qd + qt):
        tau = fit_tau([IC[K(q)]["m_bin"] for q in qd], [q["gold3"] == "YES" for q in qd]); binp = ["YES" if IC[K(q)]["m_bin"] > tau else "NO" for q in qt]
        add("(a) B1-c-open binary (forced)", binp)
        add("(b) (a) with NO read as UNKNOWN", ["YES" if a == "YES" else "UNKNOWN" for a in binp], "HV5-1a: V5 > (b)")
        add("(c) three-way prompt (argmax)", [max(("YES", "NO", "UNKNOWN"), key=lambda k: IC[K(q)]["tri"][k.lower()]) for q in qt], "HV5-1b: V5 > (c)")
        cov = OUTPM["methods"]["GROUND-ONTO V5"]["coverage"] / 100; m = np.array([abs(IC[K(q)]["m_bin"] - tau) for q in qt]); cut = np.quantile(m, 1 - cov)
        add("(d) (a) + confidence abstention at V5 coverage", ["UNKNOWN" if abs(IC[K(q)]["m_bin"] - tau) < cut else a for a, q in zip(binp, qt)], "HV5-1c: V5 > (d)")
        part = {k: CPM.R[k].status == "partial" for k in PM}
        add("B1-c, NO read as UNKNOWN if concept partial", ["UNKNOWN" if (a == "NO" and part[q["category"]]) else a for a, q in zip(binp, qt)])
    else: OUTPM["incontext"] = "incomplete"
OUT["PartialMix-V5"] = OUTPM; print("PartialMix-V5 selected", SEL_PM, CAND[SEL_PM][1], {k: round(v["acc3"], 2) for k, v in OUTPM["methods"].items()}, flush=True)
# ===================================================== Bool-V5 (forced) =====================================================
BV = json.load(open(f"{OV}/user_ontology_boolv3.json")); CB = Compiler(tb(BV), LEAVES)
bd = [q for q in ld("dev", "boolv3") if q["image_id"] in P]; bt = [q for q in ld(TESTSP, "boolv3") if q["image_id"] in P]
gb = np.array([q["gold"] for q in bt]); imgs_b = [q["image_id"] for q in bt]; cats_b = [q["category"] for q in bt]
REF = {q: concept_formula(CB, q) for q in {x["category"] for x in bd + bt}}
def b_band(forms, qs, lo, hi): return [("NO" if forms.get(q["category"]) is None else A3[eval3(forms[q["category"]], DECb(q["image_id"], lo, hi), "exact")]) for q in qs]
force = lambda a_, pol: np.array([(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in a_])
def facc(pr, qs): return float(np.mean([bool(x) == q["gold"] for x, q in zip(pr, qs)]))
def b_bounds(forms, qs, agg): return [None if forms.get(q["category"]) is None else bounds(forms[q["category"]], scores_of(q["image_id"], forms[q["category"]]), agg) for q in qs]
def best_t(Bd, keep=None):
    best = None
    for t in CFG["t_grid"]:
        pr = [(False if x is None else forced(x[0], x[1], t)) if (keep is None or keep[k] == "UNKNOWN") else (keep[k] == "YES") for k, x in enumerate(Bd)]; s = facc(pr, bd)
        if best is None or s > best[0] + 1e-12: best = (s, t)
    return best
BC = {}
cb_ = max([(t, pol) for t in LOWS + [0.5] for pol in ("YES", "NO")], key=lambda x: (facc(force(b_band(REF, bd, x[0], x[0]), x[1]), bd), -x[0]))
BC["crisp"] = (facc(force(b_band(REF, bd, cb_[0], cb_[0]), cb_[1]), bd), {"tau": cb_[0], "u_policy": cb_[1]}, lambda forms, qs, x=cb_: force(b_band(forms, qs, x[0], x[0]), x[1]))
bb_ = max([(lo, hi, pol) for lo, hi in GRID for pol in ("YES", "NO")], key=lambda x: (facc(force(b_band(REF, bd, x[0], x[1]), x[2]), bd), -x[0]))
BC["band"] = (facc(force(b_band(REF, bd, bb_[0], bb_[1]), bb_[2]), bd), {"band": [bb_[0], bb_[1]], "u_policy": bb_[2]}, lambda forms, qs, x=bb_: force(b_band(forms, qs, x[0], x[1]), x[2]))
bbd = b_band(REF, bd, bb_[0], bb_[1])
for agg in AGGS:
    Bd = b_bounds(REF, bd, agg); s, t = best_t(Bd)
    BC[agg_name(agg)] = (s, {"agg": agg.describe(), "t": t}, lambda forms, qs, agg=agg, t=t: np.array([False if x is None else forced(x[0], x[1], t) for x in b_bounds(forms, qs, agg)]))
    if agg.kind in ("product", "godel") or (agg.kind == "frank" and agg.L == 3.0):
        s2, t2 = best_t(Bd, keep=bbd)
        BC["hybrid_" + agg_name(agg)] = (s2, {"band": [bb_[0], bb_[1]], "agg": agg.describe(), "t": t2},
            lambda forms, qs, agg=agg, t=t2, x=bb_: np.array([(v == "YES") if v != "UNKNOWN" else (False if bnd is None else forced(bnd[0], bnd[1], t)) for v, bnd in zip(b_band(forms, qs, x[0], x[1]), b_bounds(forms, qs, agg))]))
orderb = sorted(BC, key=lambda n: (-round(BC[n][0], 12), family_rank(n), n)); SEL_B = orderb[0]
pb = np.asarray(BC[SEL_B][2](REF, bt), bool); ref_b = (pb == gb).astype(float)
cert_b = [certified(REF[q["category"]], q["image_id"], "YES" if a else "NO") for q, a in zip(bt, pb)]
OUTB = {"n_test": len(bt), "n_dev": len(bd), "selected": {"member": SEL_B, "op": BC[SEL_B][1], "dev_acc": 100 * BC[SEL_B][0]},
        "dev_selection": [{"member": n, "dev_acc": 100 * BC[n][0], "op": BC[n][1]} for n in orderb], "methods": {}}
OUTB["methods"]["GROUND-ONTO V5"] = {"acc": 100 * float(ref_b.mean()), "certified_share": 100 * float(np.mean(cert_b)), "certified_acc": 100 * float(np.mean([c_ for c_, ok in zip(ref_b, cert_b) if ok])) if any(cert_b) else None}
def addb(name, pr, test_key=None, thresh=0.0, extra=None):
    pr = np.asarray(pr, bool); r = {"acc": 100 * float(np.mean(pr == gb)), **pboot(ref_b - (pr == gb).astype(float), imgs_b, cats_b, thresh=thresh), **(extra or {})}; OUTB["methods"][name] = r
    if test_key: FAM[test_key] = r["p_one_sided"]
    return r
for n in orderb[1:]:
    key = "HV5-3b: V5 non-inferior to WMC (1pt)" if n == "product" else None
    addb(f"own variant: {n}", BC[n][2](REF, bt), key, thresh=-0.01 if key else 0.0, extra={"op": BC[n][1]})
if SEL_B == "product": FAM["HV5-3b: V5 non-inferior to WMC (1pt)"] = 1e-4
bl = {sp: f"{OV}/baselines_{sp}_user_boolv3.jsonl" for sp in ("dev", TESTSP)}
if all(os.path.exists(x) for x in bl.values()):
    BL = {sp: {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(bl[sp]))} for sp in bl}
    if all((q["image_id"], q["category"]) in BL["dev"] for q in bd) and all((q["image_id"], q["category"]) in BL[TESTSP] for q in bt):
        for m, fld, key in (("B0", "m_B0", None), ("B1 (rules in context)", "m_B1_rules", None), ("B1-c (compiled definition in context)", "m_B1_compiled", "HV5-3a: V5 > B1-c")):
            t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in bd], [q["gold"] for q in bd])
            addb(m, [BL[TESTSP][(q["image_id"], q["category"])][fld] > t_ for q in bt], key)
    else: OUTB["baselines"] = "incomplete"
cp = f"{OV}/llm_compiled_boolv3_32b_cot.json"
if os.path.exists(cp):
    Cj = json.load(open(cp)); FORM = {k[5:]: H["parse_robust"](v["raw"]) for k, v in Cj.items() if k.startswith("user:")}
    corr = {q: (FORM.get(q) is not None and equivalent(FORM[q], REF[q])) for q in REF}; tcats = sorted(set(cats_b))
    addb("B2-32B-CoT (controlled: V5 selected rule)", BC[SEL_B][2](FORM, bt))
    # independently tuned: the translator's own DEV operating point within the same family member
    if SEL_B in ("crisp", "band"):
        x_ = max([(t, pol) for t in LOWS + [0.5] for pol in ("YES", "NO")], key=lambda x: facc(force(b_band(FORM, bd, x[0], x[0]), x[1]), bd)) if SEL_B == "crisp" else max([(lo, hi, pol) for lo, hi in GRID for pol in ("YES", "NO")], key=lambda x: facc(force(b_band(FORM, bd, x[0], x[1]), x[2]), bd))
        pr_i = force(b_band(FORM, bt, x_[0], x_[0] if SEL_B == "crisp" else x_[1]), x_[-1]); op_i = list(x_)
    else:
        agg_i = Agg(BC[SEL_B][1]["agg"]["kind"], BC[SEL_B][1]["agg"]["L"]); s_i, t_i = best_t(b_bounds(FORM, bd, agg_i)); pr_i = [False if x is None else forced(x[0], x[1], t_i) for x in b_bounds(FORM, bt, agg_i)]; op_i = [t_i]
    addb("B2-32B-CoT (independently tuned)", pr_i, extra={"op": op_i})
    OUTB["formula_correct_test"] = {"B2-32B-CoT": f"{sum(corr[c] for c in tcats)}/{len(tcats)}", "parsed": sum(FORM.get(c) is not None for c in tcats), "wrong": sorted(c for c in tcats if not corr[c])}
dp = f"{OV}/direct_cot_boolv3.jsonl"
if os.path.exists(dp):
    DC = {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(dp))}; ks = [i for i, q in enumerate(bt) if (q["image_id"], q["category"]) in DC]
    if ks:
        dcc = np.array([(DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] is not None and DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] == bt[i]["gold"]) for i in ks], float)
        OUTB["methods"]["Direct CoT 7B (subset)"] = {"n": len(ks), "acc": 100 * float(dcc.mean()), "v5_same_subset": 100 * float(ref_b[ks].mean()), **pboot(ref_b[ks] - dcc, [imgs_b[i] for i in ks], [cats_b[i] for i in ks])}
tmpl = {k: v["template"] for k, v in BV.items() if v.get("scene")}; OUTB["per_template"] = {}
for tname in sorted(set(tmpl.values())):
    ks = [i for i, q in enumerate(bt) if tmpl[q["category"]] == tname]
    if ks: OUTB["per_template"][tname] = {"n": len(ks), "acc": 100 * float(ref_b[ks].mean())}
# HV5-4 exactness on T11-T12 under the certified-tier (CRC) leaf decisions: exact vs Kleene determinacy and accuracy on determinate answers
ks = [i for i, q in enumerate(bt) if tmpl[q["category"]] in ("T11", "T12")]
if ks:
    dE, dK, cE, cK = [], [], [], []
    for i in ks:
        q = bt[i]; f = REF[q["category"]]; dec = SYS.crc_decisions(scores_of(q["image_id"], f)); ve, vk = eval3(f, dec, "exact"), eval3(f, dec, "kleene")
        dE.append(ve != U); dK.append(vk != U); cE.append(((ve == T) == q["gold"]) if ve != U else np.nan); cK.append(((vk == T) == q["gold"]) if vk != U else np.nan)
    dE, dK = np.array(dE, float), np.array(dK, float); diff = int(np.sum(dE != dK)); r = pboot(dE - dK, [imgs_b[i] for i in ks], [cats_b[i] for i in ks])
    OUTB["HV5-4_exactness_T11_T12"] = {"n": len(ks), "exact_determinate": int(dE.sum()), "kleene_determinate": int(dK.sum()), "differ": diff, "differ_pct": 100 * diff / len(ks),
        "exact_determinate_acc": 100 * float(np.nanmean(cE)) if dE.sum() else None, "kleene_determinate_acc": 100 * float(np.nanmean(cK)) if dK.sum() else None, "determinacy_gain": r}
    FAM["HV5-4: exact determinate > Kleene determinate on T11-T12 (>1% differ)"] = r["p_one_sided"] if diff / len(ks) > 0.01 else 1.0
OUT["Bool-V5"] = OUTB; print("Bool-V5 selected", SEL_B, BC[SEL_B][1], {k: round(v["acc"], 2) for k, v in OUTB["methods"].items()}, flush=True)
# ===================================================== HV5-5: acquisition (oracle = CRC leaf decisions; every policy answer-preserving) =====================================================
OWp = f"{EVP}_owl_coco.jsonl"
if os.path.exists(OWp):
    OW = {json.loads(l)["image_id"]: json.loads(l)["s"] for l in open(OWp)}; PREV = {c: float(np.mean([c in GOLD[i] for i in DEV])) for c in LEAVES}
    ds = np.array([OW[i].get(c, 0.0) for i in DEV for c in LEAVES]); dd = [SYS.crc_decisions({c: P[i][c]})[c] for i in DEV for c in LEAVES]
    edges = np.unique(np.quantile(ds, np.linspace(0, 1, 21))[1:-1]); cnt = np.zeros((len(edges) + 1, 3)) + 0.5
    for s_, d_ in zip(ds, dd): cnt[int(np.searchsorted(edges, s_, side="right")), {T: 0, F: 1, U: 2}[d_]] += 1
    PB = cnt / cnt.sum(1, keepdims=True)
    def det_prior(i, c): pt, pf, pu = PB[int(np.searchsorted(edges, OW[i].get(c, 0.0), side="right"))]; return pt / (pt + pf)
    def acquire(f, full, strat, prior):
        L = leaves_of(f); g = _miss_leaf(f); acq = {}; n = 0; st = lambda: {c: acq.get(c, U) for c in L}; v = eval3(f, st(), "exact")
        while v == U and len(acq) < len(L):
            rest = [c for c in L if c not in acq]
            if strat == "prevalence": nxt = max(rest, key=lambda c: PREV[c])
            elif strat == "proof":
                _, mt, mf = exact_value(g, st(), want_models=True); diff = [c for c in rest if mt.get(c) != mf.get(c)]; nxt = max(diff or rest, key=lambda c: PREV[c])
            else: nxt = next_leaf(f, st(), prior)
            acq[nxt] = full[nxt]; n += 1; v = eval3(f, st(), "exact")
        return v, n
    AQ = {s: [] for s in ("prevalence", "proof", "eig", "eig_det")}; agree = collections.Counter()
    for q in bt:
        f = REF[q["category"]]; full = SYS.crc_decisions(scores_of(q["image_id"], f)); refv = eval3(f, full, "exact")
        for s in AQ:
            v, n = acquire(f, full, s, {c: det_prior(q["image_id"], c) for c in LEAVES} if s == "eig_det" else PREV); AQ[s].append(n); agree[s] += (v == refv)
    def saving(a, b): d = (np.array(AQ[a], float) - np.array(AQ[b], float)) / 100.0; r = pboot(d, imgs_b, cats_b, twoway=False); return {"mean_queries_saved": r["delta"], "ci95": r["ci95"], "p_one_sided": r["p_one_sided"]}
    OUT["acquisition_Bool-V5"] = {s: {"mean_queries": float(np.mean(v)), "agree_with_full_evidence": f"{agree[s]}/{len(bt)}"} for s, v in AQ.items()}
    OUT["acquisition_Bool-V5"]["eig_det_vs_eig"] = saving("eig", "eig_det"); OUT["acquisition_Bool-V5"]["eig_det_vs_proof"] = saving("proof", "eig_det")
    FAM["HV5-5a: eig_det < eig queries"] = OUT["acquisition_Bool-V5"]["eig_det_vs_eig"]["p_one_sided"] if agree["eig_det"] == len(bt) else 1.0
    FAM["HV5-5b: eig_det < proof queries"] = OUT["acquisition_Bool-V5"]["eig_det_vs_proof"]["p_one_sided"] if agree["eig_det"] == len(bt) else 1.0
    print("acquisition", OUT["acquisition_Bool-V5"], flush=True)
# ---------------- Holm ----------------
ks_ = sorted(FAM, key=FAM.get); adj = {}; run = 0.0
for j, k in enumerate(ks_): run = max(run, min(1.0, (len(ks_) - j) * FAM[k])); adj[k] = run
OUT["preregistered"] = {"raw_p_one_sided": FAM, "holm_p": adj, "family_size": len(FAM)}
out_p = f"{V5}/results/v5_confirmatory{'_dry' if DRY else ''}{'' if OV.endswith('/v5') else '_' + os.path.basename(OV)}.json"
json.dump(OUT, open(out_p, "w"), indent=1); print(json.dumps(OUT["preregistered"], indent=1)); print("wrote", out_p)
