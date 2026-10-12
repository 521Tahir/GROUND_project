"""W4 compute-matched comparison on the pre-registered 800-question TEST subsets (identical question set for every method; stratified by
(family, conflict); seed string fixed before any result was seen; see oc_direct_cot.py / oc_baselines.py OC_SUBSET).
Benchmarks: o1, o1-misleading (same questions, misleading names), Open Images. Methods (one row each):
  GROUND-ONTO (A0 / A4)            same leaf evidence, DEV thresholds, compiled by the reasoner
  B2-32B-CoT + A4 evidence         strongest compiler, same evidence and rule
  B1-c 7B (member list in context) Qwen2.5-VL-7B, DEV threshold
  B1-c VL-32B                      Qwen2.5-VL-32B (4-bit) in context, threshold fitted on its pre-registered 500-question DEV subset
  B1 VL-32B (rules in context)     idem
  Direct CoT 7B / VL-32B           image + rules + question, step-by-step, parsed 'Final answer'; no threshold; unparseable = wrong
Cost columns (measured): per-question GPU seconds and generated tokens where the method generates. For GROUND-ONTO the evidence is per image and
amortised over the questions asked of that image (measured unit costs from COST_PER_QUESTION.json); answering is CPU-only.
Paired statistics vs GROUND-ONTO (A4): accuracy difference with image-clustered bootstrap CI and exact McNemar.
Writes results/TABLE_DATA/compute_matched.json."""
import json, os, math
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
src = open(V1 + "/code/v1_paired_vs_compiler.py").read(); exec(src[src.index("def mcnemar"):src.index("OUT = {}")])
CPQ = json.load(open(f"{O}/COST_PER_QUESTION.json"))
import re as _re   # OWLv2 marginal cost per image (80 class queries) from the VNOWL job log: progress lines 'k/450 Ts' (excludes model load)
_pr = [tuple(map(float, m)) for m in _re.findall(r"^(\d+)/450 (\d+)s", open("/ceph_data/tahirahmad/GROUND_v2/logs/VNOWL_b83203f4b5_s0.log").read(), _re.M)]
OWL_S = (_pr[-1][1] - _pr[0][1]) / (_pr[-1][0] - _pr[0][0])
OUT = {}
for sfx, name in (("", "o1"), ("_lex", "o1-misleading"), ("_oi", "OpenImages")):
    sub_p = f"{O}/direct_cot_subset{sfx}.json"
    if not os.path.exists(sub_p): print(name, "subset not yet materialised (direct CoT not run)"); continue
    SUB = [tuple(x) for x in json.load(open(sub_p))]
    U = json.load(open(f"{O}/user_ontology{sfx}.json"))
    TQ = {(q["image_id"], q["category"]): q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl"))}
    DQ = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    keys = [k for k in SUB if k[0] in LF and k[0] in OW]; gold = [TQ[k]["gold"] for k in keys]
    rows, preds = {}, {}
    sc4 = lambda i, c: prob(CAL2, feat2, i, c)
    for ev, sc in (("A0", lambda i, c: s_f(i, c)), ("A4", sc4)):
        f = lambda q: max(sc(q["image_id"], c) for c in U[q["category"]]["members"]); t = fit_tau([f(q) for q in DQ], [q["gold"] for q in DQ])
        preds[f"GROUND-ONTO ({ev})"] = [f(TQ[k]) > t for k in keys]
    n_leaf_img = len({c for v in U.values() for c in v["members"]})          # union of leaves this ontology needs (cold cache, one ontology)
    per_img = CPQ["mean"]["prefill_s"] + n_leaf_img * CPQ["mean"]["leaf_s_mean"]; q_per_img = len(TQ) / len({k[0] for k in TQ})
    for m, extra in (("GROUND-ONTO (A0)", 0.0), ("GROUND-ONTO (A4)", OWL_S)):
        rows[m] = {"gpu_s_per_q": (per_img + extra) / q_per_img, "gen_tokens_per_q": 0, "cost_note": f"cold evidence {per_img + extra:.2f}s/image ({n_leaf_img} leaves{' + OWLv2 %.2fs' % extra if extra else ''}) over {q_per_img:.1f} q/image; warm cache: 0 GPU s"}
    cpath = f"{O}/llm_compiled{sfx}_32b_cot.json"
    if os.path.exists(cpath):
        CL = json.load(open(cpath)); f = lambda q: max((sc4(q["image_id"], c) for c in (CL.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0)
        t = fit_tau([f(q) for q in DQ], [q["gold"] for q in DQ]); preds["B2-32B-CoT + A4 evidence"] = [f(TQ[k]) > t for k in keys]
        gs = [v.get("gen_s") for k, v in CL.items() if k.startswith("user:") and v.get("gen_s") is not None]
        rows["B2-32B-CoT + A4 evidence"] = {"gpu_s_per_q": (per_img + OWL_S) / q_per_img, "compile_s_per_category": float(np.mean(gs)) if gs else None, "cost_note": "evidence as GROUND-ONTO + one-off compile per category"}
    B7 = {sp: load(f"{O}/baselines_{sp}_user{sfx}.jsonl") for sp in ("dev", "test")}
    if B7["test"]:
        K7 = {(q["image_id"], q["category"]): q for q in B7["test"]}
        if all(k in K7 for k in keys):
            t = fit_tau([q["m_B1_compiled"] for q in B7["dev"]], [q["gold"] for q in B7["dev"]]); preds["B1-c 7B (member list in context)"] = [K7[k]["m_B1_compiled"] > t for k in keys]
            rows["B1-c 7B (member list in context)"] = {"gpu_s_per_q": CPQ["b1_per_question_s_prefix_shared"], "cost_note": "prefix-shared, measured in COST_PER_QUESTION"}
    BV = {sp: load(f"{O}/baselines_{sp}_user{sfx}_vl32b.jsonl") for sp in ("dev", "test")}
    if BV["test"] and BV["dev"]:
        KV = {(q["image_id"], q["category"]): q for q in BV["test"]}
        if all(k in KV for k in keys):
            for fld, m in (("m_B1_compiled", "B1-c VL-32B (member list in context)"), ("m_B1_rules", "B1 VL-32B (rules in context)"), ("m_B0", "B0 VL-32B (no definition)")):
                t = fit_tau([q[fld] for q in BV["dev"]], [q["gold"] for q in BV["dev"]]); preds[m] = [KV[k][fld] > t for k in keys]
                s = [KV[k].get("s_" + fld[2:]) for k in keys]
                rows[m] = {"gpu_s_per_q": float(np.mean(s)) if all(x is not None for x in s) else None, "cost_note": "VL-32B 4-bit, one forward per question"}
        else: print(name, "VL-32B baselines incomplete", len(KV), len(keys))
    for tag, fn in (("Direct CoT 7B", f"direct_cot{sfx}.jsonl"), ("Direct CoT VL-32B", f"direct_cot{sfx}_vl32b.jsonl")):
        D = load(f"{O}/{fn}")
        if not D: continue
        KD = {(q["image_id"], q["category"]): q for q in D}
        if not all(k in KD for k in keys): print(name, tag, "incomplete", len(KD), len(keys)); continue
        preds[tag] = [KD[k]["answer"] for k in keys]
        rows[tag] = {"gpu_s_per_q": float(np.mean([KD[k]["seconds"] for k in keys])), "gen_tokens_per_q": float(np.mean([KD[k]["gen_tokens"] for k in keys])),
                     "unparsed": int(sum(KD[k]["answer"] is None for k in keys))}
    ref = [p == g for p, g in zip(preds["GROUND-ONTO (A4)"], gold)]; imgs = [k[0] for k in keys]
    for m, p in preds.items():
        c = [x is not None and x == g for x, g in zip(p, gold)]
        conf = [k for k, x, g in zip(keys, p, gold) if TQ[k].get("conflict")]
        r = rows.setdefault(m, {}); r.update({"n": len(keys), "acc": 100 * np.mean(c),
                                              "acc_conflict": 100 * np.mean([x is not None and x == g for k, x, g in zip(keys, p, gold) if TQ[k].get("conflict")]) if conf else None,
                                              "n_conflict": len(conf)})
        if m != "GROUND-ONTO (A4)":
            b = sum(a and not bb for a, bb in zip(ref, c)); cc = sum(bb and not a for a, bb in zip(ref, c))
            ci = boot_delta(imgs, [not x for x in ref], [not x for x in c])      # mean(err(m) - err(ONTO)) = acc(ONTO) - acc(m)
            r["delta_onto_minus_method"] = 100 * (np.mean(ref) - np.mean(c)); r["delta_ci"] = ci; r["mcnemar_p"] = mcnemar(b, cc); r["onto_only"] = b; r["method_only"] = cc
    OUT[name] = rows
json.dump(OUT, open(V1 + "/results/TABLE_DATA/compute_matched.json", "w"), indent=1)
for n, R in OUT.items():
    print("==", n)
    for m, r in R.items():
        print(f"  {m:38s} acc {r.get('acc', float('nan')):.1f} conflict {r.get('acc_conflict') if r.get('acc_conflict') is None else round(r['acc_conflict'], 1)} "
              f"Δ(ONTO−m) {r.get('delta_onto_minus_method', 0):+.2f} {[round(x, 2) for x in r.get('delta_ci', [])]} p={r.get('mcnemar_p', float('nan')):.3g} s/q {r.get('gpu_s_per_q')} tok/q {r.get('gen_tokens_per_q')}")
