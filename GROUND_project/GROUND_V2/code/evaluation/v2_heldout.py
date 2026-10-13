"""Confirmatory evaluation on the fresh val2014 images, exactly as frozen in experiments/manifests/CONFIRMATORY_PROTOCOL.md (commit efd908f).
Evidence: plain Qwen2.5-VL-7B leaf margins (ontocontrol/v2/leaves_qwen7b.jsonl) + OWLv2 (ontocontrol/v2/owl_scores.jsonl); calibrator A4-plain
fitted on the HISTORICAL OntoControl DEV leaf labels (train2014, 150 images) with the historical plain-Qwen margins; applied unchanged here.
Writes GROUND_V2/results/TABLE_DATA/heldout.json."""
import json, os, re, sys, zipfile, collections, random, math
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula
from ground_onto.semantics import T, F, U
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; OV = O + "/v2"; D = "/ceph_data/tahirahmad/GROUND_v2/data"
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("def boot_delta")])
src = open(V1 + "/code/v1_paired_vs_compiler.py").read(); exec(src[src.index("def mcnemar"):src.index("OUT = {}")])
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z:
    tr = json.loads(z.read("annotations/instances_train2014.json")); va = json.loads(z.read("annotations/instances_val2014.json"))
LEAVES = sorted(c["name"] for c in tr["categories"]); LEAVES_ = LEAVES; VOC = sorted(LEAVES, key=len, reverse=True)
src = open(V1 + "/code/v1_bool.py").read(); exec(src[src.index("VOC = sorted"):src.index("ALLIMG = sorted")].replace("VOC = sorted(LEAVES", "VOC = sorted(LEAVES_"))
GOLD = collections.defaultdict(set)
for inst in (tr, va):
    cn = {c["id"]: c["name"] for c in inst["categories"]}
    for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
def sig(z): return 1 / (1 + math.exp(-z))
def fit_lr(X, y, l2=1.0, iters=200):
    X = np.asarray(X, float); y = np.asarray(y, float); b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); g = X.T @ (p - y) + l2 * np.r_[b[:-1], 0]; Hm = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[np.ones(len(b) - 1), 0]) + 1e-6 * np.eye(len(b)); b -= np.linalg.solve(Hm, g)
    return b
# ---------------- calibrator A4-plain from HISTORICAL DEV ----------------
PQh = {json.loads(l)["image_id"]: json.loads(l)["m"] for l in open(f"{O}/gen_qwen2_5_vl_7b_leaves.jsonl")}
OWh = {json.loads(l)["image_id"]: json.loads(l)["s"] for l in open(f"{O}/owl_scores.jsonl")}
LFh = {json.loads(l)["image_id"]: json.loads(l)["split"] for l in open(f"{O}/leafscores_fast_gx23_s0.jsonl")}
hdev = sorted(i for i, s in LFh.items() if s == "dev" and i in PQh and i in OWh)
X = [[PQh[i][c], OWh[i].get(c, 0.0), 1.0] for i in hdev for c in LEAVES]; Y = [c in GOLD[i] for i in hdev for c in LEAVES]; pooled = fit_lr(X, Y); OFF = {}
for c in LEAVES:
    xs = [[PQh[i][c], OWh[i].get(c, 0.0), 1.0] for i in hdev]; ys = [c in GOLD[i] for i in hdev]
    if sum(ys) >= 3: OFF[c] = fit_lr(np.c_[np.asarray(xs) @ pooled, np.ones(len(xs))], ys, l2=5.0)
# ---------------- fresh evidence ----------------
J = json.load(open(f"{OV}/images.json")); PQ = {json.loads(l)["image_id"]: json.loads(l)["m"] for l in open(f"{OV}/leaves_qwen7b.jsonl")} if os.path.exists(f"{OV}/leaves_qwen7b.jsonl") else {}
OW = {json.loads(l)["image_id"]: json.loads(l)["s"] for l in open(f"{OV}/owl_scores.jsonl")} if os.path.exists(f"{OV}/owl_scores.jsonl") else {}
# Protocol erratum (2026-10-13, before any fresh output was inspected): 5 fresh images also occur in the V1 LVIS split (COCO 2017 keeps 2014 ids);
# the frozen protocol excludes every OntoControl image, so they are dropped for every method (ontocontrol/v2/lvis_overlap_ids.json).
LVIS_OV = set(json.load(open(f"{OV}/lvis_overlap_ids.json"))["lvis_overlap_ids"])
READY = {i for i in J["dev"] + J["test"] if i in PQ and i in OW and i not in LVIS_OV}
print("fresh images with evidence:", len(READY), "of", len(J["dev"]) + len(J["test"]))
def p(i, c):
    z = float(np.array([PQ[i][c], OW[i].get(c, 0.0), 1.0]) @ pooled)
    if c in OFF: z = float(np.array([z, 1.0]) @ OFF[c])
    return sig(z)
OUT = {"n_ready_images": len(READY), "calibrator": "A4-plain fitted on historical DEV (train2014)"}
# ---------------- calibration under shift ----------------
def cal(imgs):
    P = np.array([p(i, c) for i in imgs for c in LEAVES]); Yv = np.array([c in GOLD[i] for i in imgs for c in LEAVES], float); Pc = np.clip(P, 1e-6, 1 - 1e-6)
    idx = np.minimum((P * 15).astype(int), 14)
    return {"brier": float(np.mean((P - Yv) ** 2)), "nll": float(-np.mean(Yv * np.log(Pc) + (1 - Yv) * np.log(1 - Pc))),
            "ece15": float(sum(abs(P[idx == b].mean() - Yv[idx == b].mean()) * (idx == b).mean() for b in range(15) if (idx == b).any())), "mean_p_pos": float(P[Yv == 1].mean())}
OUT["calibration_shift"] = {"historical_test": None, "fresh_test": cal([i for i in J["test"] if i in READY]) if READY else None}
# ---------------- generic evaluation of one benchmark ----------------
def boot2(keys_img, keys_cat, d, B=10000, seed=0):
    ims = sorted(set(keys_img)); cats = sorted(set(keys_cat)); ii = np.array([ims.index(x) for x in keys_img]); cc = np.array([cats.index(x) for x in keys_cat]); r = []; rng = np.random.default_rng(seed)
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ims), len(ims)), minlength=len(ims))[ii] * np.bincount(rng.integers(0, len(cats), len(cats)), minlength=len(cats))[cc]
        r.append(100 * (w * d).sum() / w.sum() if w.sum() else 0.0)
    return np.array(r)
def boot_img(keys_img, d, B=10000):
    ims = sorted(set(keys_img)); ii = np.array([ims.index(x) for x in keys_img]); s = np.bincount(ii, weights=d, minlength=len(ims)); n = np.bincount(ii, minlength=len(ims))
    R_ = np.random.default_rng(0).integers(0, len(ims), size=(B, len(ims))); return 100 * s[R_].sum(1) / n[R_].sum(1)
def run(name, onto_path, sfx, bool_mode):
    if not READY: return
    Uo = json.load(open(onto_path)); tbox = {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}; C = Compiler(tbox, LEAVES)
    load = lambda sp: [q for q in (json.loads(l) for l in open(f"{OV}/{sp}_user{sfx}.jsonl")) if q["image_id"] in READY]
    qd, qt = load("dev"), load("test"); g = [q["gold"] for q in qt]; R = {"n_test": len(qt), "n_dev": len(qd), "n_test_images": len({q['image_id'] for q in qt}), "n_categories_test": len({q['category'] for q in qt})}
    def v2_answers(qs, lo, hi):
        out = []
        for q in qs:
            dec = {c: (T if p(q["image_id"], c) > hi else F if p(q["image_id"], c) <= lo else U) for c in LEAVES}
            out.append(decide(C, q["category"], dec)[0])
        return out
    allp = np.array([p(i, c) for i in J["dev"] if i in READY for c in LEAVES]); lows = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
    best = None; cache = {}
    for lo in lows:
        for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}):
            if hi <= lo: continue
            a_ = v2_answers(qd, lo, hi); cache[(lo, hi)] = a_
            for pol in ("YES", "NO"):
                acc_ = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, qd)])
                if best is None or acc_ > best[0] + 1e-12: best = (acc_, lo, hi, pol)
    _, lo, hi, pol = best; at = v2_answers(qt, lo, hi); pv2 = [(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in at]
    PRED = {"GROUND-ONTO V2": pv2}; R["v2_rule"] = {"lo": lo, "hi": hi, "u_policy": pol, "determinate_pct": 100 * np.mean([a != "UNKNOWN" for a in at]),
                                                   "acc_determinate": 100 * np.mean([(a == "YES") == y for a, y in zip(at, g) if a != "UNKNOWN"])}
    # V1 rule (A4 max or min/max) with fresh-DEV threshold
    def v1score(q):
        f = concept_formula(C, q["category"])
        return fz(f, lambda c: p(q["image_id"], c))
    tv1 = fit_tau([v1score(q) for q in qd], [q["gold"] for q in qd]); PRED["GROUND-ONTO V1 rule"] = [v1score(q) > tv1 for q in qt]
    # baselines (in-context, 7B)
    bl = {sp: f"{OV}/baselines_{sp}_user{sfx}.jsonl" for sp in ("dev", "test")}
    if all(os.path.exists(x) for x in bl.values()):
        BL = {sp: {(r["image_id"], r["category"]): r for r in map(json.loads, open(bl[sp]))} for sp in bl}
        if all((q["image_id"], q["category"]) in BL["test"] for q in qt) and all((q["image_id"], q["category"]) in BL["dev"] for q in qd):
            for m, fld in (("B0 (no definition)", "m_B0"), ("B1 (rules in context)", "m_B1_rules"), ("B1-c (compiled definition in context)", "m_B1_compiled")):
                t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in qd], [q["gold"] for q in qd]); PRED[m] = [BL["test"][(q["image_id"], q["category"])][fld] > t_ for q in qt]
        else: R["baselines_incomplete"] = True
    # compilers with the SAME V2 evidence and rule
    for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
        pth = f"{OV}/llm_compiled{sfx}{suf}.json" if not bool_mode else f"{OV}/llm_compiled_boolv2{suf}.json"
        if not os.path.exists(pth): continue
        Cj = json.load(open(pth)); FORM = {}
        RT = json.load(open(pth.replace(".json", "_retry.json"))) if os.path.exists(pth.replace(".json", "_retry.json")) else {}
        Cj.update(RT)   # budget-truncated compiles re-generated with a larger budget (HARNESS_CHANGELOG 2026-10-13)
        R.setdefault("compiler_truncated_at_cap", {})[tag] = [k for k, v in Cj.items() if isinstance(v, dict) and k not in RT and (v.get("gen_tokens") or 0) >= (2400 if bool_mode and suf == "_32b_cot" else 900 if suf == "_32b_cot" else 300 if bool_mode else 160)]
        if RT: R.setdefault("compiler_regenerated", {})[tag] = {k: v.get("gen_tokens") for k, v in RT.items()}
        for k, v in Cj.items():
            if not k.startswith("user:"): continue
            q = k[5:]
            if bool_mode: FORM[q] = parse_robust(v["raw"])
            else: FORM[q] = {"or": [{"leaf": c} for c in v["members"]]} if v["members"] else None
        correct = {q: (f is not None and set(_leaves_of(f)) >= set() and equivalent_ref(f, concept_formula(C, q))) for q, f in FORM.items() if q in C.R}
        def comp_ans(qs, lo_, hi_):
            out = []
            for q in qs:
                f = FORM.get(q["category"])
                if f is None: out.append("NO"); continue
                dec = {c: (T if p(q["image_id"], c) > hi_ else F if p(q["image_id"], c) <= lo_ else U) for c in LEAVES}
                from ground_onto.decide import eval3
                v = eval3(f, dec, "exact"); out.append({T: "YES", F: "NO", U: "UNKNOWN"}[v])
            return out
        # same DEV selection procedure for the compiler pipeline
        bb = None
        for lo_ in lows:
            for hi_ in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo_, 4)}):
                if hi_ <= lo_: continue
                a_ = comp_ans(qd, lo_, hi_)
                for pol_ in ("YES", "NO"):
                    acc_ = np.mean([((a == "YES") or (a == "UNKNOWN" and pol_ == "YES")) == q["gold"] for a, q in zip(a_, qd)])
                    if bb is None or acc_ > bb[0] + 1e-12: bb = (acc_, lo_, hi_, pol_)
        _, lo_, hi_, pol_ = bb; ac = comp_ans(qt, lo_, hi_); PRED[f"{tag} + same evidence and rule"] = [(a == "YES") or (a == "UNKNOWN" and pol_ == "YES") for a in ac]
        R.setdefault("compilers", {})[tag] = {"correct": sum(correct.values()), "n": len(correct), "parsed": sum(f is not None for f in FORM.values()),
                                              "test_correct": sum(v for q, v in correct.items() if q in {x["category"] for x in qt}), "test_n": len({x["category"] for x in qt}),
                                              "_wrong_test_concepts": sorted(q for q, v in correct.items() if not v and q in {x["category"] for x in qt})}
    # CHiLS-style (Novack et al., 2023), adapted; same calibrated leaf evidence p(i, c); DEV thresholds. Subclass sets: (a) 32B from the category
    # NAME only (CHiLS without a hierarchy), (b) the compiled leaves (CHiLS given the true hierarchy). Superclass reweighting: x sigma(m_B0).
    if not bool_mode:
        CH = json.load(open(f"{O}/chils_subclasses.json")).get(sfx, {}) if os.path.exists(f"{O}/chils_subclasses.json") else {}
        sub = {"name": lambda q: CH.get(q, {}).get("members") or [], "hier": lambda q: sorted(C.R[q].leaves)}
        have_b0 = "B0 (no definition)" in PRED
        for tag, S_ in sub.items():
            if tag == "name" and not all(q["category"] in CH for q in qd + qt): R.setdefault("chils_missing", []).append(tag); continue
            for rw in ((False, True) if have_b0 else (False,)):
                def sc(q, sp, S_=S_, rw=rw):
                    m = max((p(q["image_id"], c) for c in S_(q["category"])), default=0.0)
                    return m * sig(BL[sp][(q["image_id"], q["category"])]["m_B0"]) if rw else m
                t_ = fit_tau([sc(q, "dev") for q in qd], [q["gold"] for q in qd])
                PRED[f"CHiLS ({'name-only 32B subclasses' if tag == 'name' else 'compiled leaves'}{', B0 reweighting' if rw else ''})"] = [sc(q, "test") > t_ for q in qt]
        if CH: R["chils_exact_sets"] = f"{sum(set(CH[q]['members']) == set(C.R[q].leaves) for q in CH if q in C.R)}/{sum(q in C.R for q in CH)}"
    # direct CoT 7B
    dp = f"{OV}/direct_cot{sfx}.jsonl" if not bool_mode else f"{OV}/direct_cot_boolv2.jsonl"
    if os.path.exists(dp):
        DC = {(r["image_id"], r["category"]): r for r in map(json.loads, open(dp))}; ks = [i for i, q in enumerate(qt) if (q["image_id"], q["category"]) in DC]
        if len(ks) >= 750:
            dc = [DC[(qt[i]["image_id"], qt[i]["category"])] for i in ks]
            R["direct_cot_7b"] = {"n": len(ks), "acc": 100 * np.mean([r["answer"] is not None and r["answer"] == qt[i]["gold"] for r, i in zip(dc, ks)]),
                                  "v2_same_subset": 100 * np.mean([pv2[i] == g[i] for i in ks]), "unparsed": sum(r["answer"] is None for r in dc),
                                  "sec_per_q": float(np.mean([r["seconds"] for r in dc])), "gen_tokens": float(np.mean([r["gen_tokens"] for r in dc]))}
    # ---- added AFTER review (not pre-registered) ----
    # (a) evidence confound: V2 semantics on the plain MLLM margin only (no detector, no supervised calibrator; p = sigmoid(margin)), DEV band
    pm = lambda i, c: sig(PQ[i][c])
    def v2_plain(qs, lo_, hi_): return [decide(C, q["category"], {c: (T if pm(q["image_id"], c) > hi_ else F if pm(q["image_id"], c) <= lo_ else U) for c in LEAVES})[0] for q in qs]
    allpm = np.array([pm(i, c) for i in J["dev"] if i in READY for c in LEAVES]); lows_pm = sorted(set(np.quantile(allpm, np.linspace(0.80, 0.99, 25)).round(4)))
    bpm = None
    for lo_ in lows_pm:
        for hi_ in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo_, 4)}):
            if hi_ <= lo_: continue
            a_ = v2_plain(qd, lo_, hi_)
            for pol_ in ("YES", "NO"):
                acc_ = np.mean([((a == "YES") or (a == "UNKNOWN" and pol_ == "YES")) == q["gold"] for a, q in zip(a_, qd)])
                if bpm is None or acc_ > bpm[0] + 1e-12: bpm = (acc_, lo_, hi_, pol_)
    _, lo_, hi_, pol_ = bpm; apm = v2_plain(qt, lo_, hi_)
    PRED["GROUND-ONTO V2, plain margin only (post-review)"] = [(a == "YES") or (a == "UNKNOWN" and pol_ == "YES") for a in apm]
    # (b) matched-coverage selective comparison: each scored baseline abstains on its questions closest to its DEV threshold, at V2's coverage
    cov = np.mean([a != "UNKNOWN" for a in at]); R["selective_matched"] = {"v2_coverage": 100 * cov, "v2_selective_acc": 100 * np.mean([(a == "YES") == y for a, y in zip(at, g) if a != "UNKNOWN"])}
    if "BL" in dir() and all(os.path.exists(x) for x in bl.values()):
        for m, fld in (("B1-c (compiled definition in context)", "m_B1_compiled"), ("B1 (rules in context)", "m_B1_rules")):
            t_ = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in qd], [q["gold"] for q in qd])
            sc_ = np.array([BL["test"][(q["image_id"], q["category"])][fld] for q in qt]); keep = np.argsort(-np.abs(sc_ - t_))[:int(round(cov * len(qt)))]
            R["selective_matched"][m] = 100 * np.mean([(sc_[i] > t_) == g[i] for i in keep])
    # (c) per-category accuracy: V2 vs every compiler row (explains Retail B2-32B)
    R["per_category"] = {c: {m: 100 * np.mean([PRED[m][i] == g[i] for i, q in enumerate(qt) if q["category"] == c]) for m in PRED if m.startswith(("GROUND-ONTO V2", "B2-"))}
                         for c in sorted({q["category"] for q in qt})}
    R["per_category_n"] = {c: sum(q["category"] == c for q in qt) for c in sorted({q["category"] for q in qt})}
    # ---- added AFTER review (not pre-registered): VL-32B baselines on fixed subsets, paired with V2 on the same questions ----
    K_ = lambda q: (q["image_id"], q["category"]); vx = {}
    bl32 = {sp: f"{OV}/baselines_{sp}_user{sfx}_vl32b.jsonl" for sp in ("dev", "test")}
    if all(os.path.exists(x) for x in bl32.values()):
        B32 = {sp: {(r["image_id"], r["category"]): r for r in map(json.loads, open(bl32[sp]))} for sp in bl32}
        qd32 = [q for q in qd if K_(q) in B32["dev"]]; it32 = [i for i, q in enumerate(qt) if K_(q) in B32["test"]]
        for m, fld in (("B0 VL-32B", "m_B0"), ("B1 VL-32B", "m_B1_rules"), ("B1-c VL-32B", "m_B1_compiled")):
            t_ = fit_tau([B32["dev"][K_(q)][fld] for q in qd32], [q["gold"] for q in qd32])
            vx[m] = {i: B32["test"][K_(qt[i])][fld] > t_ for i in it32}
    dp32 = f"{OV}/direct_cot{sfx}_vl32b.jsonl" if not bool_mode else f"{OV}/direct_cot_boolv2_vl32b.jsonl"
    if os.path.exists(dp32):
        D32 = {(r["image_id"], r["category"]): r for r in map(json.loads, open(dp32))}
        if os.path.exists(dp32.replace(".jsonl", "_retry.jsonl")):   # outputs truncated at 1,024 tokens, re-generated with 2,048 (HARNESS_CHANGELOG)
            D32.update({(r["image_id"], r["category"]): r for r in map(json.loads, open(dp32.replace(".jsonl", "_retry.jsonl")))})
        vx["Direct CoT VL-32B"] = {i: D32[K_(q)]["answer"] for i, q in enumerate(qt) if K_(q) in D32}   # None = unparsed, scored wrong
        R["direct_cot_vl32b_meta"] = {"n": len(vx["Direct CoT VL-32B"]), "unparsed": sum(r["answer"] is None for r in D32.values()), "at_1024": sum(r["gen_tokens"] >= 1024 for r in D32.values()),
                                      "sec_per_q": float(np.mean([r["seconds"] for r in D32.values()])), "gen_tokens": float(np.mean([r["gen_tokens"] for r in D32.values()]))}
    R["vl32b_subset"] = {}
    for m, P_ in vx.items():
        ii = sorted(P_); 
        if len(ii) < 700: R["vl32b_subset"][m] = {"n": len(ii), "status": "incomplete"}; continue
        cm = np.array([(P_[i] is not None and P_[i] == g[i]) for i in ii], float); cv = np.array([pv2[i] == g[i] for i in ii], float)
        im_ = [qt[i]["image_id"] for i in ii]; ca_ = [qt[i]["category"] for i in ii]; bi_ = boot_img(im_, cv - cm); b2_ = boot2(im_, ca_, cv - cm)
        R["vl32b_subset"][m] = {"n": len(ii), "acc": 100 * cm.mean(), "v2_same_subset": 100 * cv.mean(), "delta_v2_minus": 100 * (cv - cm).mean(),
                                "ci_img": [float(np.percentile(bi_, 2.5)), float(np.percentile(bi_, 97.5))], "ci_twoway": [float(np.percentile(b2_, 2.5)), float(np.percentile(b2_, 97.5))],
                                "p_twoway": float(max(1e-4, min(1, 2 * min(np.mean(b2_ <= 0), np.mean(b2_ >= 0))))), "discordant": [int(((cv == 1) & (cm == 0)).sum()), int(((cv == 0) & (cm == 1)).sum())]}
    ref = np.array([a == y for a, y in zip(pv2, g)], float); imgs = [q["image_id"] for q in qt]; cats = [q["category"] for q in qt]
    R["methods"] = {}
    for m, pr in PRED.items():
        c = np.array([a == y for a, y in zip(pr, g)], float)
        r = {"acc": 100 * c.mean(), "fpr": 100 * np.mean([a for a, y in zip(pr, g) if not y]), "fnr": 100 * np.mean([not a for a, y in zip(pr, g) if y]),
             "by_family": {f: 100 * np.mean([c[i] for i, q in enumerate(qt) if q["family"] == f]) for f in sorted({q["family"] for q in qt})}}
        if m != "GROUND-ONTO V2":
            bi = boot_img(imgs, ref - c); b2 = boot2(imgs, cats, ref - c)
            r.update({"delta_v2_minus": 100 * (ref - c).mean(), "ci_img": [float(np.percentile(bi, 2.5)), float(np.percentile(bi, 97.5))],
                      "ci_twoway": [float(np.percentile(b2, 2.5)), float(np.percentile(b2, 97.5))], "ci90_twoway": [float(np.percentile(b2, 5)), float(np.percentile(b2, 95))],
                      "p_img": float(max(1e-4, min(1, 2 * min(np.mean(bi <= 0), np.mean(bi >= 0))))),
                      "p_twoway": float(max(1e-4, min(1, 2 * min(np.mean(b2 <= 0), np.mean(b2 >= 0))))),
                      "mcnemar": mcnemar(int(((ref == 1) & (c == 0)).sum()), int(((ref == 0) & (c == 1)).sum())), "discordant": [int(((ref == 1) & (c == 0)).sum()), int(((ref == 0) & (c == 1)).sum())]})
        R["methods"][m] = r
    # H3: OPEN reading (Retail). Every concept also contains product types without visual vocabulary -> one external name each -> PARTIAL.
    # Correct output: YES if a member is present, UNKNOWN otherwise; NO is never correct. V2 uses the band chosen on fresh DEV (closed reading).
    if not bool_mode:
        tb_open = {k: {"rules": [{"type": "union", "of": v["rules"][0]["of"] + [f"unmapped product types of {k}"]}]} for k, v in Uo.items()}
        Co = Compiler(tb_open, LEAVES); assert all(Co.R[k].status == "partial" for k in Uo)
        ao = []
        for q in qt:
            dec = {c: (T if p(q["image_id"], c) > hi else F if p(q["image_id"], c) <= lo else U) for c in LEAVES}; ao.append(decide(Co, q["category"], dec)[0])
        def open_stats(ans):
            no = np.array([a == "NO" for a in ans], float); yes = [a == "YES" for a in ans]
            ok = [(a == "YES") if y else (a == "UNKNOWN") for a, y in zip(ans, g)]
            return {"unjustified_no_pct": 100 * no.mean(), "open_acc": 100 * np.mean(ok), "yes_recall_on_present": 100 * np.mean([a for a, y in zip(yes, g) if y]),
                    "yes_precision": 100 * np.mean([y for a, y in zip(yes, g) if a]) if any(yes) else None, "_no": no}
        H3 = {"GROUND-ONTO V2 (open ontology, partial)": open_stats(ao)}
        for m, pr in PRED.items(): H3[m + " (forced binary)"] = open_stats(["YES" if a else "NO" for a in pr])
        for m in ("B1-c (compiled definition in context)", "B2-32B-CoT + same evidence and rule"):   # reference (added after review): a trivial rule that never says NO
            if m in PRED: H3[m + " (NO read as UNKNOWN; reference)"] = open_stats(["YES" if a else "UNKNOWN" for a in PRED[m]])
        ref_no = H3["GROUND-ONTO V2 (open ontology, partial)"]["_no"]
        for m, r in H3.items():
            if m.startswith("GROUND-ONTO V2 (open"): continue
            bi = boot_img(imgs, r["_no"] - ref_no); r["delta_no_vs_v2"] = 100 * (r["_no"] - ref_no).mean(); r["ci_img"] = [float(np.percentile(bi, 2.5)), float(np.percentile(bi, 97.5))]
            r["p_img"] = float(max(1e-4, min(1, 2 * min(np.mean(bi <= 0), np.mean(bi >= 0)))))
        for r in H3.values(): r.pop("_no")
        R["open_reading_H3"] = H3
    OUT[name] = R
    print("==", name, {k: v for k, v in R.items() if k not in ("methods",)})
    for m, r in R["methods"].items(): print(f"  {m:42s} acc {r['acc']:.1f}" + (f" Δ {r['delta_v2_minus']:+.2f} img{[round(x,2) for x in r['ci_img']]} 2way{[round(x,2) for x in r['ci_twoway']]}" if "ci_img" in r else ""))
def _leaves_of(f):
    k = next(iter(f))
    if k == "leaf": return [f["leaf"]]
    if k in ("missing",): return []
    if k == "not": return _leaves_of(f["not"])
    return [x for y in f[k] for x in _leaves_of(y)]
def equivalent_ref(f, g):
    import itertools
    L = sorted(set(_leaves_of(f)) | set(_leaves_of(g)))
    def bev(h, P):
        k = next(iter(h))
        if k == "leaf": return h["leaf"] in P
        if k == "missing": return False
        if k == "not": return not bev(h["not"], P)
        if k == "and": return all(bev(x, P) for x in h["and"])
        return any(bev(x, P) for x in h["or"])
    if len(L) <= 16: it = (set(x for x, b in zip(L, bits) if b) for bits in itertools.product([0, 1], repeat=len(L)))
    else:
        rr = random.Random(0); it = (set(x for x in L if rr.random() < 0.5) for _ in range(50000))
    return all(bev(f, A) == bev(g, A) for A in it)
def fz(f, pf):
    k = next(iter(f))
    if k == "leaf": return pf(f["leaf"])
    if k == "missing": return 0.0
    if k == "not": return 1 - fz(f["not"], pf)
    if k == "and": return min(fz(x, pf) for x in f["and"])
    return max(fz(x, pf) for x in f["or"])
run("Retail-CLOSED", f"{OV}/user_ontology_retail_2021.json", "_retail_2021", False)
run("Bool-V2", f"{OV}/user_ontology_boolv2.json", "_boolv2", True)
# ---------------- pre-registered family H1-H3, Holm ----------------
def _tost(bench, comp, margin=1.0):
    r = OUT.get(bench, {}).get("methods", {}).get(comp)
    if not r: return None
    # delta = V2 - comp; equivalence iff the 90% two-way interval lies inside (-margin, +margin)
    lo90, hi90 = r["ci90_twoway"]; return {"delta": r["delta_v2_minus"], "ci90_twoway": [lo90, hi90], "margin": margin, "equivalent": bool(-margin < lo90 and hi90 < margin)}
FAM = {}
for b in ("Retail-CLOSED", "Bool-V2"):
    r = OUT.get(b, {}).get("methods", {}).get("B1-c (compiled definition in context)")
    if r: FAM[f"H1 {b}: V2 > B1-c"] = r["p_img"] if r["delta_v2_minus"] > 0 else 1.0
r = OUT.get("Bool-V2", {}).get("methods", {}).get("B2-32B-CoT + same evidence and rule")
# protocol: H2 Bool-V2 accuracy uses the TWO-WAY bootstrap (corrected after review: the first runs used the image-only p, which favoured V2)
if r: FAM["H2 Bool-V2 accuracy: V2 > B2-32B-CoT (two-way)"] = r["p_twoway"] if r["delta_v2_minus"] > 0 else 1.0
cpc = OUT.get("Bool-V2", {}).get("compilers", {}).get("B2-32B-CoT")
if cpc:   # protocol: H2 Bool-V2 formula correctness, category-level bootstrap over TEST concepts (V2's compiled formula is exact for every concept, P1/P8a)
    w = np.array([1.0 if c in set(cpc["_wrong_test_concepts"]) else 0.0 for c in range(0)] + [1.0] * len(cpc["_wrong_test_concepts"]) + [0.0] * (cpc["test_n"] - len(cpc["_wrong_test_concepts"])))
    bs = np.random.default_rng(0).choice(w, size=(10000, len(w))).mean(1)
    FAM["H2 Bool-V2 formula correctness: V2 > B2-32B-CoT (category bootstrap)"] = float(max(1e-4, np.mean(bs <= 0)))
    OUT["Bool-V2"]["formula_correctness_test"] = {"v2_correct": cpc["test_n"], "cot_correct": cpc["test_n"] - len(cpc["_wrong_test_concepts"]), "n": cpc["test_n"],
                                                  "cot_wrong_share_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
r = OUT.get("Retail-CLOSED", {}).get("open_reading_H3", {}).get("B1-c (compiled definition in context) (forced binary)")
if r: FAM["H3 Retail-OPEN: B1-c NO rate > V2"] = r["p_img"] if r["delta_no_vs_v2"] > 0 else 1.0
ks = sorted(FAM, key=FAM.get); m_ = len(ks); adj = {}; run_max = 0
for j, k in enumerate(ks): run_max = max(run_max, min(1.0, (m_ - j) * FAM[k])); adj[k] = run_max
OUT["preregistered"] = {"raw_p": FAM, "holm_p": adj, "H2_Retail_TOST": _tost("Retail-CLOSED", "B2-32B-CoT + same evidence and rule"),
                        "note": "H2-Retail is an equivalence test (TOST, 90% two-way interval within the pre-stated +-1.0 point margin), reported beside the Holm family."}
print(json.dumps(OUT["preregistered"], indent=1, default=float))
json.dump(OUT, open(V2 + "/results/TABLE_DATA/heldout.json", "w"), indent=1, default=float)
