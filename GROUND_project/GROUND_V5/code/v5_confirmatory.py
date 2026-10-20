"""GROUND V5 confirmatory analysis (locked with GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md before any model output exists on the V5 images).
Run exactly once after all outputs exist; stdout archived. OC_V5_DRY=1 redirects every TEST read to DEV (synthetic dry run; never on TEST).

Inputs (ontocontrol/v5): {dev,test}_user_partialmix.jsonl, {dev,test}_user_boolv3.jsonl (Bool-V5), user_ontology_*.json, images.json,
  calib/v5_<variant>.json (v5_evidence.py: calibrated leaf probabilities, DEV-fitted), evidence/v5_owl_coco.jsonl (detector prior),
  partialmix_incontext.jsonl (oc_v3_partial.py, OC_PM_SET=v5), baselines_{dev,test}_user_boolv3.jsonl, llm_compiled_boolv3_32b_cot.json,
  direct_cot_boolv3.jsonl (oc_bool_gpu.py, OC_ODIR=.../v5 OC_BOOL_SFX=boolv3).
Rule configuration: GROUND_V5/prereg/v5_rule_config.json (locked). Writes GROUND_V5/results/v5_confirmatory.json."""
import json, os, sys, math, random, collections, itertools, hashlib, time
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import GroundV5, Agg, bounds, three_state, forced, leaves_of, externals_of, next_leaf, h2, value
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula, _miss_leaf
from ground_onto.exact_sat import exact_value, equivalent
from ground_onto.semantics import T, F, U
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; OV = f"{W}/ontocontrol/v5"; DRY = bool(os.environ.get("OC_V5_DRY"))
CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json")); NB = int(os.environ.get("OC_V5_NB", 10000)); RNG = np.random.default_rng(0)
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}
exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H)       # LEAVES, GOLD, fit_tau, parse_robust ...
exec(V2src[V2src.index("def boot2"):V2src.index("def run(")], H)
LEAVES, GOLD, fit_tau, boot2, boot_img = H["LEAVES"], H["GOLD"], H["fit_tau"], H["boot2"], H["boot_img"]
J = json.load(open(f"{OV}/images.json")); DEV, TEST = J["dev"], J["test"]
TESTSP = "dev" if DRY else "test"
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def ld(sp, sfx): return [json.loads(l) for l in open(f"{OV}/{sp}_user_{sfx}.jsonl")]
def pboot(d, imgs, cats, twoway=True, thresh=0.0):
    b = boot2(imgs, cats, d) if twoway else boot_img(imgs, d)
    return {"delta": 100 * float(np.mean(d)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "p_one_sided": float(max(1e-4, np.mean(b <= thresh)))}
OUT = {"protocol": "V5_CONFIRMATORY_PROTOCOL.md", "dry_run": DRY, "config": CFG, "nb": NB}
# ---------------- calibrated leaf probabilities (DEV-fitted tables) ----------------
PT = {k: {int(i): v for i, v in json.load(open(f"{OV}/calib/v5_{k}.json")).items()} for k in (CFG["calibrator"], "A4", "MLLM") if os.path.exists(f"{OV}/calib/v5_{k}.json")}
P = PT[CFG["calibrator"]]
def p(i, c): return P[i][c]
def scores_of(i, f): return {c: P[i][c] for c in leaves_of(f)}
cal_s = np.array([P[i][c] for i in DEV for c in LEAVES]); cal_y = np.array([int(c in GOLD[i]) for i in DEV for c in LEAVES]); cal_g = np.array([c for i in DEV for c in LEAVES])
# ---------------- PartialMix-V5 ----------------
PM = json.load(open(f"{OV}/user_ontology_partialmix.json")); CPM = Compiler(tb(PM), LEAVES)
qd, qt = ld("dev", "partialmix"), ld(TESTSP, "partialmix"); PMf = {q["category"]: concept_formula(CPM, q["category"]) for q in qd + qt}
imgs_pm = [q["image_id"] for q in qt]; cats_pm = [q["category"] for q in qt]
def acc3(pred, qs): return float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
def metrics(pred, qs):
    g = [q["gold3"] for q in qs]; n = len(g)
    def rec(c): s = [a == b for a, b in zip(pred, g) if b == c]; return 100 * float(np.mean(s)) if s else None
    det = [i for i, a in enumerate(pred) if a != "UNKNOWN"]
    return {"acc3": 100 * acc3(pred, qs), "yes_recall": rec("YES"), "justified_no_recall": rec("NO"), "unknown_recall": rec("UNKNOWN"),
            "unjustified_no_pct": 100 * float(np.mean([a == "NO" and b != "NO" for a, b in zip(pred, g)])), "coverage": 100 * len(det) / n,
            "selective_acc": 100 * float(np.mean([pred[i] == g[i] for i in det])) if det else None}
def pm_bounds(qs, agg): return [bounds(PMf[q["category"]], scores_of(q["image_id"], PMf[q["category"]]), agg) for q in qs]
def select_three(Bd):
    best = None
    for a in CFG["a_grid"]:
        for b in CFG["b_grid"]:
            if b > a: continue
            s = acc3([three_state(x[0], x[1], a, b) for x in Bd], qd)
            if best is None or s > best[0] + 1e-12: best = (s, a, b)
    return best
AGGS = [Agg(k["kind"], k.get("L", 1.0)) for k in CFG["agg_candidates"]]
sel = []
for agg in AGGS:
    Bd = pm_bounds(qd, agg); s, a, b = select_three(Bd); sel.append((s, agg, a, b, Bd))
sel.sort(key=lambda x: -x[0]); s_dev, AGG_PM, a_pm, b_pm, _ = sel[0]
Bt = pm_bounds(qt, AGG_PM); pred_pm = [three_state(x[0], x[1], a_pm, b_pm) for x in Bt]
SYS_PM = GroundV5({"agg": AGG_PM.kind, "L": AGG_PM.L, "a": a_pm, "b": b_pm, "t": 0.5, "alpha": CFG["alpha"], "tier_policy": CFG["tier_policy"]}); SYS_PM.fit_crc(cal_s, cal_y, cal_g, LEAVES)
ans_pm = [SYS_PM.answer(CPM, q["category"], scores_of(q["image_id"], PMf[q["category"]]), mode="three", certify=False) for q in qt]
assert all(x["answer"] == y for x, y in zip(ans_pm, pred_pm)) or CFG["tier_policy"] != "credal_first"
pred_pm = [x["answer"] for x in ans_pm]; ref_pm = np.array([a == q["gold3"] for a, q in zip(pred_pm, qt)], float)
OUTPM = {"n_test": len(qt), "n_dev": len(qd), "selected": {"agg": AGG_PM.describe(), "a": a_pm, "b": b_pm, "dev_acc3": 100 * s_dev,
         "dev_by_agg": [{"agg": g.describe(), "dev_acc3": 100 * s, "a": a, "b": b} for s, g, a, b, _ in sel]}, "methods": {}}
OUTPM["methods"]["GROUND-ONTO V5"] = {**metrics(pred_pm, qt), "certified_share": 100 * float(np.mean([x["tier"] == "certified" for x in ans_pm])),
    "certified_acc": 100 * float(np.mean([x["answer"] == q["gold3"] for x, q in zip(ans_pm, qt) if x["tier"] == "certified"])) if any(x["tier"] == "certified" for x in ans_pm) else None,
    "unknown_kinds": dict(collections.Counter(x.get("unknown_kind") for x in ans_pm if x["answer"] == "UNKNOWN"))}
FAM = {}
def add(name, pred, test_key=None, thresh=0.0):
    c = np.array([a == q["gold3"] for a, q in zip(pred, qt)], float); r = {**metrics(pred, qt), **pboot(ref_pm - c, imgs_pm, cats_pm, thresh=thresh)}
    OUTPM["methods"][name] = r
    if test_key: FAM[test_key] = r["p_one_sided"]
    return r
# own variants, each with its own DEV operating point (HV5-2: non-inferiority at 1 point -> p = P(boot delta <= -1pt))
Bd = pm_bounds(qd, Agg("product")); _, a_w, b_w = select_three(Bd); Bt_w = pm_bounds(qt, Agg("product"))
r = add("WMC (product, own a,b)", [three_state(x[0], x[1], a_w, b_w) for x in Bt_w], "HV5-2a: V5 non-inferior to WMC (1pt)", thresh=-0.01); r["op"] = [a_w, b_w]
allp = np.array([p(i, c) for i in DEV for c in LEAVES]); LOWS = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4))) + [0.5]
DECb = lambda i, lo, hi: {c: (T if p(i, c) > hi else F if p(i, c) <= lo else U) for c in LEAVES}
def pm_band(qs, lo, hi): return [A3[eval3(PMf[q["category"]], DECb(q["image_id"], lo, hi), "exact")] for q in qs]
tc = max(LOWS, key=lambda t: (acc3(pm_band(qd, t, t), qd), -t)); r = add("crisp threshold (own tau)", pm_band(qt, tc, tc), "HV5-2b: V5 non-inferior to crisp (1pt)", thresh=-0.01); r["op"] = [tc]
GRID = [(lo, hi) for lo in LOWS[:-1] for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]
bb = max(GRID, key=lambda b_: (acc3(pm_band(qd, *b_), qd), -b_[0])); r = add("V3 band (own band)", pm_band(qt, *bb)); r["op"] = list(bb)
# in-context controls (a)-(d) and status-aware hybrid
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
OUT["PartialMix-V5"] = OUTPM; print("PartialMix-V5", {k: round(v["acc3"], 2) for k, v in OUTPM["methods"].items()}, flush=True)
# ---------------- Bool-V5 (forced) ----------------
BV = json.load(open(f"{OV}/user_ontology_boolv3.json")); CB = Compiler(tb(BV), LEAVES)
bd, bt = ld("dev", "boolv3"), ld(TESTSP, "boolv3"); gb = np.array([q["gold"] for q in bt]); imgs_b = [q["image_id"] for q in bt]; cats_b = [q["category"] for q in bt]
REF = {q: concept_formula(CB, q) for q in {x["category"] for x in bd + bt}}
def b_bounds(forms, qs, agg): return [None if forms.get(q["category"]) is None else bounds(forms[q["category"]], scores_of(q["image_id"], forms[q["category"]]), agg) for q in qs]
def select_t(Bd):
    return float(max(CFG["t_grid"], key=lambda t: (float(np.mean([(False if x is None else forced(x[0], x[1], t)) == q["gold"] for x, q in zip(Bd, bd)])), -t)))
selb = []
for agg in AGGS:
    Bd = b_bounds(REF, bd, agg); t = select_t(Bd); s = float(np.mean([forced(x[0], x[1], t) == q["gold"] for x, q in zip(Bd, bd)])); selb.append((s, agg, t))
selb.sort(key=lambda x: -x[0]); sb_dev, AGG_B, t_b = selb[0]
Bt = b_bounds(REF, bt, AGG_B); pb = np.array([forced(x[0], x[1], t_b) for x in Bt]); ref_b = (pb == gb).astype(float)
SYS_B = GroundV5({"agg": AGG_B.kind, "L": AGG_B.L, "a": 0.5, "b": 0.5, "t": t_b, "alpha": CFG["alpha"], "tier_policy": CFG["tier_policy"]}); SYS_B.fit_crc(cal_s, cal_y, cal_g, LEAVES)
ans_b = [SYS_B.answer(CB, q["category"], scores_of(q["image_id"], REF[q["category"]]), mode="forced", certify=False) for q in bt]
OUTB = {"n_test": len(bt), "n_dev": len(bd), "selected": {"agg": AGG_B.describe(), "t": t_b, "dev_acc": 100 * sb_dev, "dev_by_agg": [{"agg": g.describe(), "dev_acc": 100 * s, "t": t} for s, g, t in selb]}, "methods": {}}
OUTB["methods"]["GROUND-ONTO V5"] = {"acc": 100 * float(ref_b.mean()), "certified_share": 100 * float(np.mean([x["tier"] == "certified" for x in ans_b])),
                                     "certified_acc": 100 * float(np.mean([(x["answer"] == "YES") == q["gold"] for x, q in zip(ans_b, bt) if x["tier"] == "certified"]))}
def addb(name, pr, test_key=None, thresh=0.0):
    pr = np.asarray(pr, bool); r = {"acc": 100 * float(np.mean(pr == gb)), **pboot(ref_b - (pr == gb).astype(float), imgs_b, cats_b, thresh=thresh)}; OUTB["methods"][name] = r
    if test_key: FAM[test_key] = r["p_one_sided"]
    return r
Bd = b_bounds(REF, bd, Agg("product")); t_w = select_t(Bd); r = addb("WMC (product, own t)", [forced(x[0], x[1], t_w) for x in b_bounds(REF, bt, Agg("product"))], "HV5-3b: V5 non-inferior to WMC (1pt)", thresh=-0.01); r["op"] = [t_w]
def b_band(forms, qs, lo, hi): return [("NO" if forms.get(q["category"]) is None else A3[eval3(forms[q["category"]], DECb(q["image_id"], lo, hi), "exact")]) for q in qs]
force = lambda a_, pol: np.array([(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in a_])
def sel_band(forms):
    bb_ = None
    for lo, hi in GRID + [(t, t) for t in LOWS]:
        a_ = b_band(forms, bd, lo, hi)
        for pol in ("YES", "NO"):
            acc = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, bd)])
            if bb_ is None or acc > bb_[0] + 1e-12: bb_ = (acc, lo, hi, pol)
    return bb_
_, blo, bhi, bpol = sel_band(REF); r = addb("V3 band (own band, U-policy)", force(b_band(REF, bt, blo, bhi), bpol)); r["op"] = [blo, bhi, bpol]
cb_ = max([(t, pol) for t in LOWS for pol in ("YES", "NO")], key=lambda x: float(np.mean([((a == "YES") or (a == "UNKNOWN" and x[1] == "YES")) == q["gold"] for a, q in zip(b_band(REF, bd, x[0], x[0]), bd)])))
r = addb("crisp threshold (own tau, U-policy)", force(b_band(REF, bt, *cb_[:1], cb_[0]), cb_[1])); r["op"] = list(cb_)
bl = {sp: f"{OV}/baselines_{sp}_user_boolv3.jsonl" for sp in ("dev", TESTSP)}
if all(os.path.exists(x) for x in bl.values()):
    BL = {sp: {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(bl[sp]))} for sp in bl}
    for m, fld, key in (("B0", "m_B0", None), ("B1 (rules in context)", "m_B1_rules", None), ("B1-c (compiled definition in context)", "m_B1_compiled", "HV5-3a: V5 > B1-c")):
        t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in bd], [q["gold"] for q in bd])
        addb(m, [BL[TESTSP][(q["image_id"], q["category"])][fld] > t_ for q in bt], key)
cp = f"{OV}/llm_compiled_boolv3_32b_cot.json"
if os.path.exists(cp):
    Cj = json.load(open(cp)); FORM = {k[5:]: H["parse_robust"](v["raw"]) for k, v in Cj.items() if k.startswith("user:")}
    corr = {q: (FORM.get(q) is not None and equivalent(FORM[q], REF[q])) for q in REF}; tcats = sorted(set(cats_b))
    Bc = b_bounds(FORM, bt, AGG_B); r = addb("B2-32B-CoT (controlled: V5 rule)", [False if x is None else forced(x[0], x[1], t_b) for x in Bc])
    t_i = select_t(b_bounds(FORM, bd, AGG_B)); r2 = addb("B2-32B-CoT (independently tuned t)", [False if x is None else forced(x[0], x[1], t_i) for x in Bc]); r2["op"] = [t_i]
    OUTB["formula_correct_test"] = {"B2-32B-CoT": f"{sum(corr[c] for c in tcats)}/{len(tcats)}", "parsed": sum(FORM.get(c) is not None for c in tcats), "wrong": sorted(c for c in tcats if not corr[c])}
dp = f"{OV}/direct_cot_boolv3.jsonl"
if os.path.exists(dp):
    DC = {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(dp))}; ks = [i for i, q in enumerate(bt) if (q["image_id"], q["category"]) in DC]
    if ks:
        dcc = np.array([(DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] is not None and DC[(bt[i]["image_id"], bt[i]["category"])]["answer"] == bt[i]["gold"]) for i in ks], float)
        OUTB["methods"]["Direct CoT 7B (subset)"] = {"n": len(ks), "acc": 100 * float(dcc.mean()), "v5_same_subset": 100 * float(ref_b[ks].mean()), **pboot(ref_b[ks] - dcc, [imgs_b[i] for i in ks], [cats_b[i] for i in ks])}
# per template, incl. HV5-4 exactness on T11-T12 under the certified-tier (CRC) leaf decisions
tmpl = {k: v["template"] for k, v in BV.items() if v.get("scene")}
OUTB["per_template"] = {}
for tname in sorted(set(tmpl.values())):
    ks = [i for i, q in enumerate(bt) if tmpl[q["category"]] == tname]
    if ks: OUTB["per_template"][tname] = {"n": len(ks), "acc": 100 * float(ref_b[ks].mean())}
ks = [i for i, q in enumerate(bt) if tmpl[q["category"]] in ("T11", "T12")]
if ks:
    dK = []; dE = []; cE = []; cK = []
    for i in ks:
        q = bt[i]; f = REF[q["category"]]; dec = SYS_B.crc_decisions(scores_of(q["image_id"], f)); ve, vk = eval3(f, dec, "exact"), eval3(f, dec, "kleene")
        dE.append(ve != U); dK.append(vk != U); cE.append((ve == T) == q["gold"] if ve != U else np.nan); cK.append((vk == T) == q["gold"] if vk != U else np.nan)
    dE, dK = np.array(dE, float), np.array(dK, float); diff = int(np.sum(dE != dK))
    r = pboot(dE - dK, [imgs_b[i] for i in ks], [cats_b[i] for i in ks])
    OUTB["HV5-4_exactness_T11_T12"] = {"n": len(ks), "exact_determinate": int(dE.sum()), "kleene_determinate": int(dK.sum()), "differ": diff, "differ_pct": 100 * diff / len(ks),
        "exact_certified_acc": 100 * float(np.nanmean(cE)) if dE.sum() else None, "kleene_certified_acc": 100 * float(np.nanmean(cK)) if dK.sum() else None, "coverage_gain": r}
    FAM["HV5-4: exact determinate > Kleene determinate on T11-T12 (>1% differ)"] = r["p_one_sided"] if diff / len(ks) > 0.01 else 1.0
OUT["Bool-V5"] = OUTB; print("Bool-V5", {k: round(v["acc"], 2) for k, v in OUTB["methods"].items()}, flush=True)
# ---------------- HV5-5: acquisition on Bool-V5 TEST (oracle = certified-tier CRC decisions; every policy answer-preserving) ----------------
OW = {json.loads(l)["image_id"]: json.loads(l)["s"] for l in open(f"{OV}/evidence/v5_owl_coco.jsonl")}
PREV = {c: float(np.mean([c in GOLD[i] for i in DEV])) for c in LEAVES}
ds = np.array([OW[i].get(c, 0.0) for i in DEV for c in LEAVES]); dd = [SYS_B.crc_decisions({c: P[i][c]})[c] for i in DEV for c in LEAVES]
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
    f = REF[q["category"]]; full = SYS_B.crc_decisions(scores_of(q["image_id"], f)); refv = eval3(f, full, "exact")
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
out_p = f"{V5}/results/v5_confirmatory{'_dry' if DRY else ''}.json"; json.dump(OUT, open(out_p, "w"), indent=1); print(json.dumps(OUT["preregistered"], indent=1)); print("wrote", out_p)
