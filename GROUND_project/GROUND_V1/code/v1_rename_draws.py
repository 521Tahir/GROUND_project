"""Renaming with several draws and a bidirectional name prior (added after the preliminary review), o1 nonce categories (F1-F3).
Conditions: neutral (nonce -> fresh nonce; draws _neu, _neud1, _neud2), misleading-absent (LVIS non-COCO object names that are rarely present;
_lex, _lexd1, _lexd2), misleading-present (frequent non-COCO LVIS objects, a 'yes' prior; _pre, _pred1). Methods: B1, B1-c (7B, original-DEV
threshold), compilers where available. For each draw: delta error with a two-way (image x category) cluster bootstrap CI, NI, yes->no and no->yes
flips, and the error change separately on gold-yes and gold-no questions (the name prior should push absent-names towards false 'no' and
present-names towards false 'yes'). Across draws: mean and range of delta error per condition. Writes results/TABLE_DATA/rename_draws.json."""
import json, os
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
COND = {"neutral": ["_neu", "_neud1", "_neud2"], "misleading-absent": ["_lex", "_lexd1", "_lexd2"], "misleading-present": ["_pre", "_pred1"]}
U0 = json.load(open(f"{O}/user_ontology.json")); D0 = {sp: load(f"{O}/baselines_{sp}_user.jsonl") for sp in ("dev", "test")}; T0 = {key(q): q for q in D0["test"]}
def twoway(keys, e0, e1, B=10000):
    ims = sorted({k[0] for k in keys}); cats = sorted({k[1] for k in keys}); ii = np.array([ims.index(k[0]) for k in keys]); cc = np.array([cats.index(k[1]) for k in keys])
    d = np.array(e1, float) - np.array(e0, float); rng = np.random.default_rng(0); r = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ims), len(ims)), minlength=len(ims))[ii] * np.bincount(rng.integers(0, len(cats), len(cats)), minlength=len(cats))[cc]
        r.append(100 * (w * d).sum() / w.sum() if w.sum() else 0.0)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
OUT = {"draws": {}, "conditions": {}}
for cond, vs in COND.items():
    for v in vs:
        D1 = {sp: load(f"{O}/baselines_{sp}_user{v}.jsonl") for sp in ("dev", "test")}
        n_exp = sum(1 for _ in open(f"{O}/test_user{v}.jsonl")); n_dev = sum(1 for _ in open(f"{O}/dev_user{v}.jsonl"))
        if not D1["test"] or len(D1["test"]) < n_exp or not D1["dev"] or len(D1["dev"]) < n_dev: print(v, "incomplete"); continue
        T1 = {key(q): q for q in D1["test"] if U0[q.get("original_category", q["category"])]["family"] in ("F1", "F2", "F3")}
        keys = sorted(k for k in T1 if k in T0); gold = [T0[k]["gold"] for k in keys]; R = {}
        tb0 = fit_tau([q["m_B0"] for q in D1["dev"]], [q["gold"] for q in D1["dev"]]); probe = [T1[k]["m_B0"] > tb0 for k in keys]
        for m, fld in (("B1 (rules in context)", "m_B1_rules"), ("B1-c (member list in context)", "m_B1_compiled")):
            t = fit_tau([q[fld] for q in D0["dev"]], [q["gold"] for q in D0["dev"]])
            y0 = [T0[k][fld] > t for k in keys]; y1 = [T1[k][fld] > t for k in keys]
            e0 = [a != g for a, g in zip(y0, gold)]; e1 = [a != g for a, g in zip(y1, gold)]
            gy = [i for i, g in enumerate(gold) if g]; gn = [i for i, g in enumerate(gold) if not g]
            R[m] = {"n": len(keys), "acc_orig": 100 * (1 - np.mean(e0)), "acc_ren": 100 * (1 - np.mean(e1)), "delta_err": 100 * (np.mean(e1) - np.mean(e0)),
                    "ci_twoway": twoway(keys, e0, e1), "NI": 100 * np.mean([a == b for a, b in zip(y0, y1)]),
                    "yes_to_no": int(sum(a and not b for a, b in zip(y0, y1))), "no_to_yes": int(sum(b and not a for a, b in zip(y0, y1))),
                    "delta_err_gold_yes": 100 * (np.mean([e1[i] for i in gy]) - np.mean([e0[i] for i in gy])),
                    "delta_err_gold_no": 100 * (np.mean([e1[i] for i in gn]) - np.mean([e0[i] for i in gn])),
                    "prior_consistent_share_gold_yes": 100 * np.mean([y1[i] == probe[i] for i in gy if e1[i]]) if any(e1[i] for i in gy) else None,
                    "prior_consistent_share_gold_no": 100 * np.mean([y1[i] == probe[i] for i in gn if e1[i]]) if any(e1[i] for i in gn) else None,
                    "probe_yes_rate": 100 * np.mean(probe)}
        OUT["draws"][v] = {"condition": cond, **R}
for cond, vs in COND.items():
    got = [OUT["draws"][v] for v in vs if v in OUT["draws"]]
    if not got: continue
    OUT["conditions"][cond] = {m: {"n_draws": len(got), "delta_err_mean": float(np.mean([g[m]["delta_err"] for g in got])), "delta_err_range": [float(min(g[m]["delta_err"] for g in got)), float(max(g[m]["delta_err"] for g in got))],
                                   "NI_mean": float(np.mean([g[m]["NI"] for g in got])), "d_gold_yes_mean": float(np.mean([g[m]["delta_err_gold_yes"] for g in got])),
                                   "d_gold_no_mean": float(np.mean([g[m]["delta_err_gold_no"] for g in got])), "probe_yes_rate_mean": float(np.mean([g[m]["probe_yes_rate"] for g in got]))}
                               for m in ("B1 (rules in context)", "B1-c (member list in context)")}
json.dump(OUT, open(V1 + "/results/TABLE_DATA/rename_draws.json", "w"), indent=1)
for c, R in OUT["conditions"].items():
    for m, r in R.items(): print(f"{c:20s} {m:30s} draws {r['n_draws']} dErr {r['delta_err_mean']:+.2f} range {[round(x, 2) for x in r['delta_err_range']]} NI {r['NI_mean']:.1f} d(gold-yes) {r['d_gold_yes_mean']:+.1f} d(gold-no) {r['d_gold_no_mean']:+.1f} probe-yes {r['probe_yes_rate_mean']:.0f}%")
