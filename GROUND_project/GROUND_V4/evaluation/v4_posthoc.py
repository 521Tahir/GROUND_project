"""GROUND-V4 descriptive tables T8 (VLM-panel validation) and T9 (renaming), and the panel-gold column of T1. Not confirmatory; run once
after v4_confirmatory.py, reading its operating points from the confirmatory JSON (never re-selecting them).
T8  for each panel model and for the panel majority (>= 2 of 3; otherwise no majority): confusion against the formal gold, Cohen's kappa
    (all items / determinate items), agreement on UNKNOWN, pairwise kappa between panel models, and disagreement with the formal gold broken
    down by item pattern (benchmark family and gold state).
T1  panel-gold column: every method that answers the 900 validation items scored against the panel majority where one exists.
T9  every complete method on PartialMix-H / PartialMix-W / Bool-V4 TEST broken down by name condition (real / neutral / misleading / nonce);
    95% image-cluster bootstrap CIs (10,000 resamples) per cell.
Writes GROUND_V4/results/v4_posthoc.json."""
import json, os, sys, glob, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_confirmatory as vc
CONF = json.load(open(os.environ.get("OC_V4_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json")))
RES = os.environ.get("OC_V4_PH_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_posthoc.json"); NB = vc.NB; RNG = np.random.default_rng(0)
ITEMS = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V4/benchmarks_v4/annotation/items.json")); MP = {"YES": "YES", "NO": "NO", "CANNOT_DECIDE": "UNKNOWN"}
OUT = {}
# ---------------- GROUND-V4 predictions at the confirmatory operating points ----------------
p = vc.P(); ctx = {"p": p, "thr": vc.crc_per_leaf(p, vc.ALPHA), "iv": vc.va_per_leaf(p)}; vc.HYP_VA = vc.make_hyp_va()
a, b_ = CONF["ab_selected"]; ah, bh = CONF["ab_world"]["rho_hat"]
OURS = {"partialmix_h": [r[0] for r in vc.run_bench("partialmix_h", ctx=ctx, a=a, b_=b_)],
        "partialmix_w": [r[0] for r in vc.run_bench("partialmix_w", ctx=ctx, a=ah, b_=bh)]}
OURS["bool_v4"] = vc.run_bool(ctx, CONF["bool_v4"]["t"])
vc.ATTR_P, vc.ATTR_THR = vc.fit_attr()
for b in ("count_v4", "attr_v4"): OURS[b] = vc.run_smt(b, ctx)
if CONF.get("partialmix_lvis"):
    lc = vc.lvis_ctx(); Cl = vc.Compiler(vc.tb(vc.onto("partialmix_lvis")["ontology"]), vc.LVIS); la, lb = CONF["partialmix_lvis"]["ab_selected"]
    OURS["partialmix_lvis"] = [(vc.ground_v4(f, q["image_id"], lc, lambda c: 1.0, la, lb)[0] if (f := vc.concept_formula(Cl, q["category"])) is not None else "REJECTED")
                               for q in vc.qs("partialmix_lvis", "test")]
BASE = vc.load_baselines()
def preds(b):
    out = {"GROUND-V4": OURS[b]} if b in OURS else {}
    for k, v in BASE.get(b, {}).items():
        if isinstance(v, dict) and "_pred" in v: out[k] = v["_pred"]
    return out
def gold(b, q): return ("YES" if q["gold"] else "NO") if b == "bool_v4" else q["gold3_world" if b == "partialmix_w" else "gold3"]
def boot_ci(imgs, ok):
    imgs = np.asarray(imgs); ok = np.asarray(ok, float); u, inv = np.unique(imgs, return_inverse=True)
    s = np.bincount(inv, ok, len(u)); n = np.bincount(inv, None, len(u)); bs = []
    for _ in range(NB):
        w = np.bincount(RNG.integers(0, len(u), len(u)), minlength=len(u)); bs.append((w * s).sum() / max(1, (w * n).sum()))
    return [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
# ---------------- T1 / T2 confidence intervals: accuracy per method (image-cluster bootstrap) and GROUND-V4 minus method (two-way) ----------------
CI = {}
for b in ("partialmix_h", "partialmix_w", "partialmix_lvis", "bool_v4", "count_v4", "attr_v4"):
    Tq = vc.qs(b, "test"); imgs = [q["image_id"] for q in Tq]; cats = [q["category"] for q in Tq]; g = [gold(b, q) for q in Tq]; CI[b] = {}
    P_ = preds(b); ours_ok = [x == y for x, y in zip(P_["GROUND-V4"], g)] if "GROUND-V4" in P_ else None
    for meth, pr in P_.items():
        ok = [x == y for x, y in zip(pr, g)]; CI[b][meth] = {"acc": 100 * float(np.mean(ok)), "ci95": boot_ci(imgs, ok)}
        if ours_ok is not None and meth != "GROUND-V4": CI[b][meth]["ground_minus_method"] = vc.pdiff(imgs, cats, ours_ok, ok)
    print("CI", b, len(CI[b]), flush=True)
OUT["T1_ci"] = CI
# ---------------- T9 ----------------
T9 = {}
for b in ("partialmix_h", "partialmix_w", "bool_v4"):
    Tq = vc.qs(b, "test"); conds = sorted({q.get("name_cond") for q in Tq}); T9[b] = {}
    for meth, pr in preds(b).items():
        T9[b][meth] = {}
        for c in conds:
            idx = [k for k, q in enumerate(Tq) if q.get("name_cond") == c]; ok = [pr[k] == gold(b, Tq[k]) for k in idx]
            T9[b][meth][c] = {"n": len(idx), "acc": 100 * float(np.mean(ok)), "ci95": boot_ci([Tq[k]["image_id"] for k in idx], ok)}
    print("T9", b, len(T9[b]), "methods", flush=True)
OUT["T9"] = T9
# ---------------- T8 ----------------
FG = {it["item_id"]: it["formal_gold"] for it in ITEMS}; META = {it["item_id"]: it for it in ITEMS}; PAN = {}
for p_ in sorted(glob.glob(f"{vc.BLD}/panel_*.jsonl")):
    nm = os.path.basename(p_)[len("panel_"):-6]
    if nm.endswith("_smoke"): continue
    PAN[nm] = {json.loads(l)["item_id"]: MP.get(json.loads(l)["answer"], "UNPARSED") for l in open(p_)}
def pattern(it):
    q = next((x for x in vc.qs(it["bench"], "dev") + vc.qs(it["bench"], "test") if x["image_id"] == it["image_id"] and x["category"] == it["item_id"].split("|", 2)[2]), {})
    return q.get("family", it["bench"])
PAT = {k: pattern(it) for k, it in META.items()}
def agreement(A):
    ks = [k for k in FG if k in A]; g = [FG[k] for k in ks]; x = [A[k] for k in ks]; cm = collections.Counter(zip(g, x))
    by = collections.defaultdict(lambda: [0, 0])
    for k in ks: by[f"{PAT[k]}|{FG[k]}"][0] += 1; by[f"{PAT[k]}|{FG[k]}"][1] += FG[k] != A[k]
    return {"n": len(ks), "confusion": {f"{u}->{v}": n for (u, v), n in sorted(cm.items())}, "kappa_all": vc.kappa(g, x),
            "kappa_determinate": vc.kappa([u for u in g if u != "UNKNOWN"], [v for u, v in zip(g, x) if u != "UNKNOWN"]),
            "agreement_unknown": float(np.mean([v == "UNKNOWN" for u, v in zip(g, x) if u == "UNKNOWN"])) if "UNKNOWN" in g else None,
            "disagreement_by_pattern": {k: {"n": n, "disagree": d} for k, (n, d) in sorted(by.items())}}
T8 = {nm: agreement(A) for nm, A in PAN.items()}
if len(PAN) >= 2:
    MAJ = {}
    for k in FG:
        votes = collections.Counter(A[k] for A in PAN.values() if k in A and A[k] != "UNPARSED"); top = votes.most_common(1)
        if top and top[0][1] >= 2: MAJ[k] = top[0][0]
    T8["panel_majority"] = agreement(MAJ); T8["panel_majority"]["items_with_majority"] = len(MAJ)
    names = sorted(PAN); T8["pairwise_kappa"] = {}
    for i_, x in enumerate(names):
        for y in names[i_ + 1:]:
            ks = [k for k in FG if k in PAN[x] and k in PAN[y]]; T8["pairwise_kappa"][f"{x}|{y}"] = vc.kappa([PAN[x][k] for k in ks], [PAN[y][k] for k in ks])
    # T1 panel-gold column: methods scored against the panel majority on the validation items
    PG = {}
    for b in ("partialmix_h", "bool_v4"):
        Tq = vc.qs(b, "test") + vc.qs(b, "dev"); pos = {(q["image_id"], q["category"]): k for k, q in enumerate(vc.qs(b, "test"))}
        its = [it for it in ITEMS if it["bench"] == b and it["item_id"] in MAJ]
        for meth, pr in preds(b).items():
            ok = [pr[pos[(it["image_id"], it["item_id"].split("|", 2)[2])]] == MAJ[it["item_id"]] for it in its if (it["image_id"], it["item_id"].split("|", 2)[2]) in pos]
            if ok: PG.setdefault(b, {})[meth] = {"n": len(ok), "acc": 100 * float(np.mean(ok))}
    OUT["T1_panel_gold"] = PG
OUT["T8"] = T8
os.makedirs(os.path.dirname(RES), exist_ok=True); json.dump(OUT, open(RES, "w"), indent=1, default=float); print("wrote", RES)
