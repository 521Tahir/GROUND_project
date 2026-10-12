"""Instruction-strengthened in-context prompt (added after the preliminary review). Same B1 / B1-c inputs, plus: 'Use only the definition given
above, even if it differs from the usual meaning of the word "Q". Check each kind of object that counts as "Q" under this definition, and answer yes
if and only if at least one of them is visible.' Own DEV threshold; TEST once. o1 and o1-misleading (renamed questions and all questions), paired
image-clustered bootstrap vs the standard prompt and vs GROUND-ONTO V1. Writes results/TABLE_DATA/strong_prompt.json."""
import json, os
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
U0 = json.load(open(f"{O}/user_ontology.json")); OUT = {}
for sfx, name in (("", "o1"), ("_lex", "o1-misleading")):
    S = {sp: load(f"{O}/baselines_{sp}_user{sfx}.jsonl") for sp in ("dev", "test")}; K = {sp: load(f"{O}/baselines_{sp}_user{sfx}_strong.jsonl") for sp in ("dev", "test")}
    if not K["test"] or len(K["test"]) < len(S["test"]) or len(K["dev"]) < len(S["dev"]): print(name, "strong incomplete"); continue
    KT = {(q["image_id"], q["category"]): q for q in K["test"]}; ST = {(q["image_id"], q["category"]): q for q in S["test"]}
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); keys = sorted(k for k in ST if k[0] in LF and k[0] in OW); gold = [ST[k]["gold"] for k in keys]
    fo = lambda k: max(prob(CAL2, feat2, k[0], c) for c in U[k[1]]["members"])
    dq = [q for q in S["dev"] if q["image_id"] in LF and q["image_id"] in OW]; to = fit_tau([fo((q["image_id"], q["category"])) for q in dq], [q["gold"] for q in dq])
    onto = [(fo(k) > to) == g for k, g in zip(keys, gold)]
    ren = [i for i, k in enumerate(keys) if U0[ST[k].get("original_category", k[1])]["family"] in ("F1", "F2", "F3")]
    conf = [i for i, k in enumerate(keys) if ST[k].get("conflict")]
    R = {}
    for m, fld in (("B1 (rules in context)", "m_B1_rules"), ("B1-c (member list in context)", "m_B1_compiled")):
        ts = fit_tau([q[fld] for q in S["dev"]], [q["gold"] for q in S["dev"]]); tk = fit_tau([q[fld] for q in K["dev"]], [q["gold"] for q in K["dev"]])
        cs = [(ST[k][fld] > ts) == g for k, g in zip(keys, gold)]; ck = [(KT[k][fld] > tk) == g for k, g in zip(keys, gold)]
        sub = lambda c, idx: 100 * np.mean([c[i] for i in idx])
        R[m] = {"acc_standard": 100 * np.mean(cs), "acc_strong": 100 * np.mean(ck), "delta_strong_minus_standard": 100 * (np.mean(ck) - np.mean(cs)),
                "ci_strong_minus_standard": boot_delta([k[0] for k in keys], [not x for x in ck], [not x for x in cs]),
                "renamed_standard": sub(cs, ren), "renamed_strong": sub(ck, ren), "conflict_standard": sub(cs, conf) if conf else None, "conflict_strong": sub(ck, conf) if conf else None,
                "onto_minus_strong": 100 * (np.mean(onto) - np.mean(ck)), "ci_onto_minus_strong": boot_delta([k[0] for k in keys], [not x for x in onto], [not x for x in ck])}
    R["GROUND-ONTO (A4)"] = {"acc": 100 * np.mean(onto), "renamed": 100 * np.mean([onto[i] for i in ren]), "conflict": 100 * np.mean([onto[i] for i in conf]) if conf else None}
    OUT[name] = R
json.dump(OUT, open(V1 + "/results/TABLE_DATA/strong_prompt.json", "w"), indent=1)
for n, R in OUT.items():
    for m, r in R.items(): print(n, m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
