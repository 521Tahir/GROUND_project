"""Equivalence analysis GROUND-ONTO V1 vs B2-32B-CoT (identical V1 evidence), added after the preliminary review.
(1) Two-way cluster bootstrap: resample images AND categories independently (pigeonhole/product bootstrap; 10,000 draws); a question is kept
    with multiplicity m_img * m_cat. Categories are the unit at which compilation differs, so this interval is the relevant one.
(2) TOST equivalence at a pre-stated margin of 1.0 accuracy point (two one-sided 5% tests via the 90% percentile interval of the two-way bootstrap):
    equivalent iff the 90% interval lies inside [-1, +1].
(3) Smallest margin m for which equivalence holds (= max |90% bound|), i.e. "the difference is at most m points with 95% one-sided confidence".
Also the 5-checkpoint mean difference. Writes results/TABLE_DATA/equivalence.json."""
import json, os
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
SD = json.load(open(V1 + "/results/TABLE_DATA/seeds_v1.json")); OUT = {"margin": 1.0}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages"), ("_lex", "o1-misleading"), ("_o2_lex", "o2-misleading")):
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); C = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot.json"))
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    sc = lambda i, c: prob(CAL2, feat2, i, c)
    def pred(mem):
        f = lambda q: max((sc(q["image_id"], c) for c in mem(q)), default=-99.0); t = fit_tau([f(q) for q in qd], [q["gold"] for q in qd]); return np.array([(f(q) > t) == q["gold"] for q in qt], float)
    a = pred(lambda q: U[q["category"]]["members"]); b = pred(lambda q: C.get(f"user:{q['category']}", {}).get("members") or [])
    ims = sorted({q["image_id"] for q in qt}); cats = sorted({q["category"] for q in qt}); ii = np.array([ims.index(q["image_id"]) for q in qt]); cc = np.array([cats.index(q["category"]) for q in qt])
    rng = np.random.default_rng(0); d = a - b; res = []
    for _ in range(10000):
        wi = np.bincount(rng.integers(0, len(ims), len(ims)), minlength=len(ims)); wc = np.bincount(rng.integers(0, len(cats), len(cats)), minlength=len(cats))
        w = wi[ii] * wc[cc]; res.append(100 * (w * d).sum() / w.sum() if w.sum() else 0.0)
    res = np.array(res); lo90, hi90 = np.percentile(res, [5, 95]); lo95, hi95 = np.percentile(res, [2.5, 97.5])
    key = {"o1": "o1", "o2": "o2", "WordNet": "WordNet", "OpenImages": "OpenImages"}.get(name)
    OUT[name] = {"delta": 100 * d.mean(), "ci95_twoway": [float(lo95), float(hi95)], "ci90_twoway": [float(lo90), float(hi90)],
                 "equivalent_at_1pt": bool(-1.0 < lo90 and hi90 < 1.0), "max_abs_diff_95_onesided": float(max(abs(lo90), abs(hi90))),
                 "n_categories": len(cats), "discordant": [int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())],
                 "five_checkpoint_mean_delta": (SD[key]["GROUND-ONTO (A4)"]["mean"] - SD[key]["B2-32B-CoT (A4)"]["mean"]) if key else None}
json.dump(OUT, open(V1 + "/results/TABLE_DATA/equivalence.json", "w"), indent=1)
for n, r in OUT.items():
    if n == "margin": continue
    print(f"{n:14s} Δ {r['delta']:+.2f} two-way 95% {[round(x, 2) for x in r['ci95_twoway']]} 90% {[round(x, 2) for x in r['ci90_twoway']]} equiv@1pt {r['equivalent_at_1pt']} |Δ|≤{r['max_abs_diff_95_onesided']:.2f} disc {r['discordant']} 5ckpt {r['five_checkpoint_mean_delta']}")
