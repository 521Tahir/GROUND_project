"""W1 counterfactual name intervention. For o1 and o2, every nonce user concept (families F1-F3) is renamed by a bijection pi applied to the query,
every rule and every cross-reference; leaves and gold are untouched (build_lexical.py). Two renamings:
  neutral     nonce -> fresh nonce            (control: should change nothing for a definition-following model)
  misleading  nonce -> unrelated real object name that appears nowhere in the ontology (LVIS non-COCO names)
Each renamed TEST question is aligned with its original by (image_id, original_category). For each method we report on the renamed questions:
  acc_orig, acc_ren, delta_err = err(ren) - err(orig) with an image-clustered paired bootstrap 95% CI (10,000 resamples),
  NI = P[f(orig) = f(ren)], transitions yes->no / no->yes, name-attributable flips (correct->wrong, wrong->correct), per family,
  prior-consistent errors under the renaming: errors whose answer equals the prior probe b = B0(renamed name) (observational).
Threshold protocol (pure intervention): each thresholded method uses ONE threshold fitted on the DEV split of the ORIGINAL-name benchmark and
applies it to both versions, so only the name differs. Secondary: accuracy with the renamed benchmark's own DEV threshold ("realistic").
Generative methods (direct CoT, VL-32B) need no threshold; they are evaluated on the pre-registered 800-question subset when available.
Writes results/TABLE_DATA/name_intervention.json."""
import json, os, collections
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
def fit_tau(scores, gold):
    c = sorted(set(round(x, 4) for x in scores)); P = sorted(zip(scores, gold)); n = len(P); npos = sum(gold); bt, ba, i, nl, pl = None, -1, 0, 0, 0
    for t in c:
        while i < n and P[i][0] <= t: pl += P[i][1]; nl += (not P[i][1]); i += 1
        if nl + npos - pl > ba: ba, bt = nl + npos - pl, t
    return bt
def load(path):
    if not os.path.exists(path): return None
    R = [json.loads(l) for l in open(path)]
    rp = path.replace(".jsonl", "_retry.jsonl")      # V1: outputs truncated at the token cap, re-generated with a larger budget (greedy -> same as full re-run)
    if os.path.basename(path).startswith("direct_cot") and os.path.exists(rp):
        ov = {(r["image_id"], r["category"]): r for r in map(json.loads, open(rp))}
        R = [ov.get((r["image_id"], r["category"]), r) for r in R]
    return R
def key(q): return (q["image_id"], q.get("original_category", q["category"]))
def boot_delta(imgs, e0, e1, B=10000):
    ims = sorted(set(imgs)); ix = {m: j for j, m in enumerate(ims)}; k = np.array([ix[m] for m in imgs])
    d = np.bincount(k, weights=np.array(e1, float) - np.array(e0, float), minlength=len(ims)); n = np.bincount(k, minlength=len(ims))
    r = np.random.default_rng(0).integers(0, len(ims), size=(B, len(ims))); x = 100 * d[r].sum(1) / n[r].sum(1)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
OUT = {}
for base, bn in (("", "o1"), ("_o2", "o2")):
    U0 = json.load(open(f"{O}/user_ontology{base}.json"))
    for ren, rn in (("_neu", "neutral"), ("_lex", "misleading"), ("_pre", "misleading-present")):
        sfx1 = base + ren
        D0 = {sp: load(f"{O}/baselines_{sp}_user{base}.jsonl") for sp in ("dev", "test")}; D1 = {sp: load(f"{O}/baselines_{sp}_user{sfx1}.jsonl") for sp in ("dev", "test")}
        n_exp = sum(1 for _ in open(f"{O}/test_user{sfx1}.jsonl")) if os.path.exists(f"{O}/test_user{sfx1}.jsonl") else -1
        n_exp_dev = sum(1 for _ in open(f"{O}/dev_user{sfx1}.jsonl")) if os.path.exists(f"{O}/dev_user{sfx1}.jsonl") else -1
        if D1["test"] is None or len(D1["test"]) < n_exp or D1["dev"] is None or len(D1["dev"]) < n_exp_dev:
            print(bn, rn, "baselines incomplete", None if D1["test"] is None else len(D1["test"]), n_exp); continue
        U1 = json.load(open(f"{O}/user_ontology{sfx1}.json"))
        T0 = {key(q): q for q in D0["test"]}; T1 = {key(q): q for q in D1["test"] if U0[q.get("original_category", q["category"])]["family"] in ("F1", "F2", "F3")}
        keys = sorted(k for k in T1 if k in T0 and k[0] in LF and k[0] in OW)
        gold = [T0[k]["gold"] for k in keys]; assert all(T0[k]["gold"] == T1[k]["gold"] for k in keys)
        tb0 = fit_tau([q["m_B0"] for q in D1["dev"]], [q["gold"] for q in D1["dev"]])
        probe = [T1[k]["m_B0"] > tb0 for k in keys]             # prior probe on the renamed name (renamed benchmark's own DEV threshold; it is a probe)
        meth = {}
        for m, fld in (("B1 (rules in context)", "m_B1_rules"), ("B1-c (member list in context)", "m_B1_compiled")):
            meth[m] = (lambda q, fld=fld: q[fld], lambda q, fld=fld: q[fld], "baseline-file")
        for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
            L0, L1 = f"{O}/llm_compiled{base}{suf}.json", f"{O}/llm_compiled{sfx1}{suf}.json"
            if not (os.path.exists(L0) and os.path.exists(L1)): print(bn, rn, tag, "compile missing"); continue
            C0, C1 = json.load(open(L0)), json.load(open(L1))
            for ev, sc in (("A0", lambda i, c: s_f(i, c)), ("A4", lambda i, c: prob(CAL2, feat2, i, c))):
                meth[f"{tag} + {ev} evidence"] = (lambda q, C0=C0, sc=sc: max((sc(q["image_id"], c) for c in (C0.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0),
                                                   lambda q, C1=C1, sc=sc: max((sc(q["image_id"], c) for c in (C1.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0), "compile")
        for ev, sc in (("A0", lambda i, c: s_f(i, c)), ("A4", lambda i, c: prob(CAL2, feat2, i, c))):
            meth[f"GROUND-ONTO ({ev})"] = (lambda q, sc=sc: max(sc(q["image_id"], c) for c in U0[q["category"]]["members"]),
                                           lambda q, sc=sc: max(sc(q["image_id"], c) for c in U1[q["category"]]["members"]), "onto")
        R = {}
        for m, (f0, f1, kind) in meth.items():
            dev0 = [q for q in D0["dev"] if q["image_id"] in LF and q["image_id"] in OW]; dev1 = [q for q in D1["dev"] if q["image_id"] in LF and q["image_id"] in OW]
            t = fit_tau([f0(q) for q in dev0], [q["gold"] for q in dev0]); t1 = fit_tau([f1(q) for q in dev1], [q["gold"] for q in dev1])
            y0 = [f0(T0[k]) > t for k in keys]; y1 = [f1(T1[k]) > t for k in keys]; y1r = [f1(T1[k]) > t1 for k in keys]
            e0 = [a != g for a, g in zip(y0, gold)]; e1 = [a != g for a, g in zip(y1, gold)]
            fam = collections.defaultdict(lambda: [0, 0, 0, 0])
            for k, a, b, g in zip(keys, y0, y1, gold):
                f = U0[k[1]]["family"]; fam[f][0] += 1; fam[f][1] += (a == b); fam[f][2] += (a == g); fam[f][3] += (b == g)
            R[m] = {"n": len(keys), "acc_orig": 100 * (1 - np.mean(e0)), "acc_ren": 100 * (1 - np.mean(e1)), "acc_ren_own_dev_tau": 100 * np.mean([a == g for a, g in zip(y1r, gold)]),
                    "delta_err": 100 * (np.mean(e1) - np.mean(e0)), "delta_err_ci": boot_delta([k[0] for k in keys], e0, e1),
                    "NI": 100 * np.mean([a == b for a, b in zip(y0, y1)]), "yes_to_no": int(sum(a and not b for a, b in zip(y0, y1))), "no_to_yes": int(sum(b and not a for a, b in zip(y0, y1))),
                    "correct_to_wrong": int(sum((not a) and b for a, b in zip(e0, e1))), "wrong_to_correct": int(sum(a and not b for a, b in zip(e0, e1))),
                    "prior_consistent_errors_ren": int(sum(e and (y == p) for e, y, p in zip(e1, y1, probe))), "errors_ren": int(sum(e1)),
                    "by_family": {f: {"n": v[0], "NI": 100 * v[1] / v[0], "acc_orig": 100 * v[2] / v[0], "acc_ren": 100 * v[3] / v[0]} for f, v in sorted(fam.items())}}
        # generative, threshold-free methods on the pre-registered subset
        for tag, s0, s1 in (("Direct CoT 7B", f"direct_cot{base}.jsonl", f"direct_cot{sfx1}.jsonl"), ("Direct CoT VL-32B", f"direct_cot{base}_vl32b.jsonl", f"direct_cot{sfx1}_vl32b.jsonl"),
                            ("VL-32B B1-c (subset)", f"baselines_test_user{base}_vl32b.jsonl", f"baselines_test_user{sfx1}_vl32b.jsonl")):
            a0, a1 = load(f"{O}/{s0}"), load(f"{O}/{s1}")
            if not a0 or not a1: continue
            if "answer" not in a0[0]: continue          # VL-32B baseline files are margins; handled in the W4 analysis
            rmap = {"_neu": "NEUTRAL", "_lex": "LEXICAL", "_pre": "PRESENT"}[ren]; rp = f"{O}/{rmap}_RENAMES{base}.json"
            inv = {v: k for k, v in json.load(open(rp)).items()} if os.path.exists(rp) else {}
            A0_ = {key(q): q for q in a0}; A1_ = {(q["image_id"], q.get("original_category", inv.get(q["category"], q["category"]))): q for q in a1}
            ks = [k for k in A1_ if k in A0_ and U0[k[1]]["family"] in ("F1", "F2", "F3")]
            if not ks: continue
            g = [A0_[k]["gold"] for k in ks]; p0 = [A0_[k]["answer"] for k in ks]; p1 = [A1_[k]["answer"] for k in ks]
            e0 = [a is None or a != gg for a, gg in zip(p0, g)]; e1 = [a is None or a != gg for a, gg in zip(p1, g)]
            R[tag] = {"n": len(ks), "subset": True, "acc_orig": 100 * (1 - np.mean(e0)), "acc_ren": 100 * (1 - np.mean(e1)), "delta_err": 100 * (np.mean(e1) - np.mean(e0)),
                      "delta_err_ci": boot_delta([k[0] for k in ks], e0, e1), "NI": 100 * np.mean([a == b for a, b in zip(p0, p1)]),
                      "unparsed_orig": sum(a is None for a in p0), "unparsed_ren": sum(a is None for a in p1),
                      "correct_to_wrong": int(sum((not a) and b for a, b in zip(e0, e1))), "wrong_to_correct": int(sum(a and not b for a, b in zip(e0, e1)))}
            # GROUND-ONTO on the same subset for a matched comparison
            for ev, sc, tt in (("A4", lambda i, c: prob(CAL2, feat2, i, c), None),):
                dev0 = [q for q in D0["dev"] if q["image_id"] in LF and q["image_id"] in OW]
                f0 = lambda q: max(sc(q["image_id"], c) for c in U0[q["category"]]["members"]); t = fit_tau([f0(q) for q in dev0], [q["gold"] for q in dev0])
                yy = [f0(T0[k]) > t for k in ks if k in T0]; gg = [T0[k]["gold"] for k in ks if k in T0]
                R[tag][f"GROUND-ONTO ({ev}) on same subset"] = 100 * np.mean([a == b for a, b in zip(yy, gg)])
        OUT[f"{bn}/{rn}"] = R
json.dump(OUT, open(V1 + "/results/TABLE_DATA/name_intervention.json", "w"), indent=1)
for b, R in OUT.items():
    print("==", b)
    for m, r in R.items():
        print(f"  {m:32s} n={r['n']:5d} orig {r['acc_orig']:.1f} ren {r['acc_ren']:.1f} dErr {r['delta_err']:+.2f} {[round(x, 2) for x in r['delta_err_ci']]} NI {r['NI']:.1f} "
              f"c->w {r['correct_to_wrong']} w->c {r['wrong_to_correct']}" + (f" priorcons {r['prior_consistent_errors_ren']}/{r['errors_ren']}" if 'errors_ren' in r else ""))
