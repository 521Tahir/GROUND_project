"""POST-HOC re-run of GROUND-ONTO V5 on the earlier benchmarks whose TEST splits were inspected in V1-V3 (reported as post-hoc, never as
confirmatory): historical o1 / o2 / WordNet / Open Images / o1-misleading / o2-misleading / o1-Bool (train2014 images) and the first
confirmatory Retail-CLOSED / Retail-OPEN / Bool-V2 (fresh val2014 images). Evidence: the V5 calibration tables of the set (v5_evidence.py,
DEV-fitted). For every benchmark: the V5 family member and operating point selected on that benchmark's DEV (forced accuracy), the
non-selected members as own variants, the in-context baselines B0 / B1 / B1-c with their own DEV thresholds (existing margin files), the
LLM translators with the SAME selected rule (controlled) and with their own DEV operating point within the same member, and direct CoT
subsets where they exist. Retail-OPEN: the selected member answered three-state on the open ontology (every concept gains one external
name; a = the forced threshold t, NO is never possible), scored as in V2. Paired two-way (image x category) bootstrap intervals.
Usage: python3 v5_posthoc_prior.py <set: hist|v2> [calibrator variant, default A5]  -> GROUND_V5/results/v5_posthoc_<set>.json"""
import json, os, sys, ast, collections
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import Agg, bounds, three_state, forced, leaves_of
from ground_v5.family import Family, agg_name
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula
from ground_onto.exact_sat import equivalent
from ground_onto.semantics import T, F, U
SET = sys.argv[1]; VAR = sys.argv[2] if len(sys.argv) > 2 else "A5"
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; O = f"{W}/ontocontrol"; OV = O if SET == "hist" else f"{O}/v2"
CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json")); NB = int(os.environ.get("OC_V5_NB", 10000))
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}
exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H); exec(V2src[V2src.index("def boot2"):V2src.index("def run(")], H)
LEAVES, GOLD, fit_tau, boot2, boot_img, parse_robust = H["LEAVES"], H["GOLD"], H["fit_tau"], H["boot2"], H["boot_img"], H["parse_robust"]
calp = f"{O}/v5/calib/{SET}_{VAR}.json"
if not os.path.exists(calp): calp = f"{O}/v5/calib/{SET}_A4.json"
P = {int(i): v for i, v in json.load(open(calp)).items()}; p = lambda i, c: P[i][c]
EXCL = set(json.load(open(f"{OV}/lvis_overlap_ids.json"))["lvis_overlap_ids"]) if SET == "v2" and os.path.exists(f"{OV}/lvis_overlap_ids.json") else set()
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def pboot(d, imgs, cats, twoway=True):
    b = boot2(imgs, cats, d) if twoway else boot_img(imgs, d)
    return {"delta": 100 * float(np.mean(d)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "p_one_sided": float(max(1e-4, np.mean(b <= 0)))}
def ld(sp, sfx): return [q for q in (json.loads(l) for l in open(f"{OV}/{sp}_user{sfx}.jsonl")) if q["image_id"] in P and q["image_id"] not in EXCL]
BENCH = ({"o1": ("", "user_ontology.json"), "o2": ("_o2", "user_ontology_o2.json"), "WordNet": ("_wn", "user_ontology_wn.json"), "Open Images": ("_oi", "user_ontology_oi.json"),
          "o1-misleading": ("_lex", "user_ontology_lex.json"), "o2-misleading": ("_o2_lex", "user_ontology_o2_lex.json"), "o1-Bool": ("_bool", "user_ontology_bool.json")} if SET == "hist"
         else {"Retail-CLOSED": ("_retail_2021", "user_ontology_retail_2021.json"), "Bool-V2": ("_boolv2", "user_ontology_boolv2.json")})
def compiler_formulas(path, bool_mode, REF):
    """formula per category from a translator output file: Bool -> parse the raw formula; flat -> union of the listed members (vocabulary only)."""
    if not os.path.exists(path): return None
    Cj = json.load(open(path)); rt = path.replace(".json", "_retry.json")
    if os.path.exists(rt): Cj.update(json.load(open(rt)))
    out = {}
    for k, v in Cj.items():
        if not k.startswith("user:"): continue
        cat = k[5:]
        if bool_mode: out[cat] = parse_robust(v["raw"]) if isinstance(v, dict) and "raw" in v else None
        else:
            raw = v.get("members") if isinstance(v, dict) else None
            try: mem = [m for m in (ast.literal_eval(raw) if isinstance(raw, str) else (raw or [])) if m in LEAVES]
            except Exception: mem = []
            out[cat] = {"or": [{"leaf": m} for m in mem]} if mem else None
    return out
OUT = {"set": SET, "calibrator_table": os.path.basename(calp), "note": "post-hoc on inspected TEST splits; every operating point on the benchmark's DEV only", "benchmarks": {}}
for name, (sfx, onto) in BENCH.items():
    Uo = json.load(open(f"{OV}/{onto}")); C = Compiler(tb(Uo), LEAVES); qd, qt = ld("dev", sfx), ld("test", sfx)
    if not qd or not qt: OUT["benchmarks"][name] = {"skipped": "no questions with evidence"}; continue
    REF = {q["category"]: concept_formula(C, q["category"]) for q in qd + qt}; devimgs = sorted({q["image_id"] for q in qd})
    bool_mode = any(v.get("formula") or v.get("scene") for v in Uo.values()) and not name.startswith("Retail")
    FM = Family(CFG, p, REF, LEAVES); BC, order, lows, grid = FM.select_forced(qd, devimgs); SEL = order[0]
    gb = np.array([q["gold"] for q in qt]); imgs = [q["image_id"] for q in qt]; cats = [q["category"] for q in qt]
    pr = np.asarray(BC[SEL][2](qt), bool); ref = (pr == gb).astype(float)
    R = {"n_test": len(qt), "n_dev": len(qd), "selected": {"member": SEL, "op": BC[SEL][1], "dev_acc": 100 * BC[SEL][0]},
         "dev_selection": [{"member": n, "dev_acc": 100 * BC[n][0], "op": BC[n][1]} for n in order], "methods": {"GROUND-ONTO V5": {"acc": 100 * float(ref.mean())}}}
    def addb(m, pred, extra=None):
        pred = np.asarray(pred, bool); c = (pred == gb).astype(float); r = {"acc": 100 * float(c.mean()), **pboot(ref - c, imgs, cats), **(extra or {})}; R["methods"][m] = r; return r
    for n in order[1:]: addb(f"own variant: {n}", BC[n][2](qt), {"op": BC[n][1]})
    bl = {sp: f"{OV}/baselines_{sp}_user{sfx}.jsonl" for sp in ("dev", "test")}
    if all(os.path.exists(x) for x in bl.values()):
        BL = {sp: {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(bl[sp]))} for sp in bl}
        if all((q["image_id"], q["category"]) in BL["dev"] for q in qd) and all((q["image_id"], q["category"]) in BL["test"] for q in qt):
            for m, fld in (("B0 (no definition)", "m_B0"), ("B1 (rules in context)", "m_B1_rules"), ("B1-c (compiled definition in context)", "m_B1_compiled")):
                t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in qd], [q["gold"] for q in qd]); addb(m, [BL["test"][(q["image_id"], q["category"])][fld] > t_ for q in qt])
        else: R["baselines"] = "incomplete"
    for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
        FORM = compiler_formulas(f"{OV}/llm_compiled{sfx}{suf}.json", bool_mode, REF)
        if FORM is None: continue
        tcats = sorted({q["category"] for q in qt}); corr = {c: (FORM.get(c) is not None and equivalent(FORM[c], REF[c])) for c in tcats}
        r = addb(f"{tag} (controlled: V5 selected rule)", BC[SEL][2](qt, FORM)); r["formulas_exact"] = f"{sum(corr.values())}/{len(tcats)}"; r["parsed"] = sum(FORM.get(c) is not None for c in tcats)
        FMc = Family(CFG, p, FORM, LEAVES); BCc, orderc, _, _ = FMc.select_forced(qd, devimgs)   # independently tuned within the same member
        if SEL in BCc: r2 = addb(f"{tag} (independently tuned)", BCc[SEL][2](qt, FORM), {"op": BCc[SEL][1]})
    dp = f"{OV}/direct_cot{sfx}.jsonl"
    if os.path.exists(dp):
        DC = {(r_["image_id"], r_["category"]): r_ for r_ in map(json.loads, open(dp))}; ks = [i for i, q in enumerate(qt) if (q["image_id"], q["category"]) in DC]
        if ks:
            dcc = np.array([(DC[(qt[i]["image_id"], qt[i]["category"])]["answer"] is not None and DC[(qt[i]["image_id"], qt[i]["category"])]["answer"] == qt[i]["gold"]) for i in ks], float)
            R["methods"]["Direct CoT 7B (subset)"] = {"n": len(ks), "acc": 100 * float(dcc.mean()), "v5_same_subset": 100 * float(ref[ks].mean()), **pboot(ref[ks] - dcc, [imgs[i] for i in ks], [cats[i] for i in ks])}
    # breakdowns: prior-conflict questions (historical) and Bool families
    conf = [i for i, q in enumerate(qt) if q.get("conflict")]
    if conf: R["prior_conflict"] = {"n": len(conf), "GROUND-ONTO V5": 100 * float(ref[conf].mean())}
    fams = collections.defaultdict(list)
    for i, q in enumerate(qt): fams[q.get("family", "all")].append(i)
    R["per_family"] = {f_: {"n": len(ix), "GROUND-ONTO V5": 100 * float(ref[ix].mean())} for f_, ix in sorted(fams.items())}
    # Retail-OPEN (V2 construction): every concept gains one external name -> partial; YES iff lower > a (a = t), never NO; gold YES if present else UNKNOWN
    if name == "Retail-CLOSED":
        tb_open = {k: {"rules": [{"type": "union", "of": v["rules"][0]["of"] + [f"unmapped product types of {k}"]}]} for k, v in Uo.items()}
        Co = Compiler(tb_open, LEAVES); REFo = {q["category"]: concept_formula(Co, q["category"]) for q in qt}; op = BC[SEL][1]
        if "agg" in op:
            agg = Agg(op["agg"]["kind"], op["agg"]["L"]); a = op["t"]; ao = [three_state(*bounds(REFo[q["category"]], {c: p(q["image_id"], c) for c in leaves_of(REFo[q["category"]])}, agg), a, 0.0) for q in qt]
            if "band" in op:   # hybrid: band-determinate first
                ab_ = [A3[eval3(REFo[q["category"]], FM.dec(q["image_id"], *op["band"]), "exact")] for q in qt]; ao = [v if v != "UNKNOWN" else x for v, x in zip(ab_, ao)]
        else:
            lo, hi = (op["tau"], op["tau"]) if "tau" in op else op["band"]; ao = [A3[eval3(REFo[q["category"]], FM.dec(q["image_id"], lo, hi), "exact")] for q in qt]
        def open_stats(ans):
            no = np.array([x == "NO" for x in ans], float); yes = [x == "YES" for x in ans]; ok = [(x == "YES") if y else (x == "UNKNOWN") for x, y in zip(ans, gb)]
            return {"unjustified_no_pct": 100 * float(no.mean()), "open_acc": 100 * float(np.mean(ok)), "yes_recall_on_present": 100 * float(np.mean([x for x, y in zip(yes, gb) if y])),
                    "yes_precision": 100 * float(np.mean([y for x, y in zip(yes, gb) if x])) if any(yes) else None}
        OP = {"GROUND-ONTO V5 (open ontology, three-state)": open_stats(ao)}
        # forced methods read as binary and as NO->UNKNOWN (reference), recomputed from their predictions
        for m, fld in (("B1-c (compiled definition in context)", "m_B1_compiled"),):
            if all(os.path.exists(x) for x in bl.values()) and "baselines" not in R:
                t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in qd], [q["gold"] for q in qd]); prb = [BL["test"][(q["image_id"], q["category"])][fld] > t_ for q in qt]
                OP[m + " (forced binary)"] = open_stats(["YES" if x else "NO" for x in prb]); OP[m + " (NO read as UNKNOWN; reference)"] = open_stats(["YES" if x else "UNKNOWN" for x in prb])
        OP["GROUND-ONTO V5 (forced, NO read as UNKNOWN; reference)"] = open_stats(["YES" if x else "UNKNOWN" for x in pr])
        R["open_reading"] = OP
    OUT["benchmarks"][name] = R; print(name, "selected", SEL, BC[SEL][1], {m: round(v["acc"], 2) for m, v in R["methods"].items()}, flush=True)
json.dump(OUT, open(f"{V5}/results/v5_posthoc_{SET}.json", "w"), indent=1); print("wrote", f"{V5}/results/v5_posthoc_{SET}.json")
