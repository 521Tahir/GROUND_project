"""Reviewer-requested analyses (rules = oc_analyse.py: DEV threshold, TEST accuracy, image-clustered paired bootstrap B=10,000 vs the DEV-best baseline).
(1) OntoControl-WordNet (real ontology + user edits, exhaustive gold): Qwen (5 GROUND checkpoints), LLaVA-1.5 and InternVL2.5 (plain weights).
(2) Stronger compiler: B2 with Qwen2.5-32B-Instruct (4-bit) on o1, o2, WordNet and the lexical variants, same leaf evidence as GROUND-ONTO.
(3) Detector evidence (OWLv2): Det-B0 (category name), Det-LLM (7B / 32B compiled members), Det-ONTO (reasoner-compiled members).
Writes ontocontrol/EXTRA_RESULTS.json, paper_tables/ontocontrol_wn.tex, paper_tables/compiler_detector.tex. Missing inputs are skipped and listed."""
import json, os, random, statistics as st, collections
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; A, B, Cc = 0.7005, 0.8221, 1.1399
def E(p): return os.path.exists(f"{O}/{p}")
def jl(p): return [json.loads(l) for l in open(f"{O}/{p}")]
def acc(s, g, t): return 100 * sum((x > t) == y for x, y in zip(s, g)) / max(len(g), 1)
def fit_t(s, g):
    c = sorted(set(round(x, 3) for x in s)); p = sorted(zip(s, g)); n = len(p); npos = sum(g); bt, ba, i, nl, pl = None, -1, 0, 0, 0
    for t in c:
        while i < n and p[i][0] <= t: pl += p[i][1]; nl += (not p[i][1]); i += 1
        if nl + npos - pl > ba: ba, bt = nl + npos - pl, t
    return bt
def boot(ca, cb, img):
    ims = sorted(set(img)); ix = {m: i for i, m in enumerate(ims)}; k = np.array([ix[m] for m in img]); n = np.bincount(k, minlength=len(ims))
    da = np.bincount(k, weights=np.array(ca, float), minlength=len(ims)); db = np.bincount(k, weights=np.array(cb, float), minlength=len(ims))
    d = 100 * (da - db)[np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims)))].sum(1) / n[np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims)))].sum(1)
    rng = np.random.default_rng(0); dr = rng.integers(0, len(ims), size=(10000, len(ims))); d = 100 * (da - db)[dr].sum(1) / n[dr].sum(1)
    return float(100 * (da.sum() - db.sum()) / n.sum()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
def run(dev, te, fn):
    t = fit_t([fn(q) for q in dev], [q["gold"] for q in dev]); s = [fn(q) for q in te]; g = [q["gold"] for q in te]
    out = {"acc": acc(s, g, t), "_c": [(x > t) == y for x, y in zip(s, g)]}
    for nm, cond in (("conflict", lambda q: q["conflict"]), ("std", lambda q: q["family"] in ("WN",)), ("edit", lambda q: q["family"] in ("WNedit", "F4"))):
        idx = [i for i, q in enumerate(te) if cond(q)]
        if idx: out[nm] = acc([s[i] for i in idx], [g[i] for i in idx], t)
    return out
RES, missing = {}, []
owl = {r["image_id"]: r["s"] for r in jl("owl_scores.jsonl")} if E("owl_scores.jsonl") else None
if owl is None: missing.append("owl_scores.jsonl")
def leaves_q(seed): return {r["image_id"]: r for r in jl(f"leafscores_fast_gx23_s{seed}.jsonl")}
def fused(L, iid, c): r = L[iid]; return A * r["m"][c] + B * (r["e_hat"].get(c) or 0.0) + Cc
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet")):
    if not (E(f"baselines_test_user{sfx}.jsonl") and E(f"llm_compiled{sfx}.json")): missing.append(f"baselines/llm{sfx}"); continue
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); LL = json.load(open(f"{O}/llm_compiled{sfx}.json"))
    L32 = json.load(open(f"{O}/llm_compiled{sfx}_32b.json")) if E(f"llm_compiled{sfx}_32b.json") else None
    if L32 is None: missing.append(f"llm_compiled{sfx}_32b.json")
    dev, te = jl(f"baselines_dev_user{sfx}.jsonl"), jl(f"baselines_test_user{sfx}.jsonl")
    L0 = leaves_q(0); dev = [q for q in dev if q["image_id"] in L0]; te = [q for q in te if q["image_id"] in L0]
    R = {"No definitions (B0)": run(dev, te, lambda q: q["m_B0"]), "KG/Ontology-RAG, oracle rules (B1)": run(dev, te, lambda q: q["m_B1_rules"]),
         "Member list in context (B1-c)": run(dev, te, lambda q: q["m_B1_compiled"]),
         "LLM-compiled 7B + leaf evidence (B2)": run(dev, te, lambda q: max((fused(L0, q["image_id"], c) for c in (LL.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))}
    Lcot = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot.json")) if E(f"llm_compiled{sfx}_32b_cot.json") else None
    if Lcot: R["LLM-compiled 32B, chain-of-thought (B2-32B-CoT)"] = run(dev, te, lambda q: max((fused(L0, q["image_id"], c) for c in (Lcot.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))
    else: missing.append(f"llm_compiled{sfx}_32b_cot.json")
    if L32: R["LLM-compiled 32B + leaf evidence (B2-32B)"] = run(dev, te, lambda q: max((fused(L0, q["image_id"], c) for c in (L32.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))
    per = []
    for s in range(5):
        if not E(f"leafscores_fast_gx23_s{s}.jsonl"): continue
        Ls = leaves_q(s); per.append(run(dev, te, lambda q, Ls=Ls: max(fused(Ls, q["image_id"], c) for c in U[q["category"]]["members"])))
    # per-seed values rounded to 0.1 before averaging, as in FIVE_SEED_RESULTS
    g = {k: st.mean(round(p[k], 1) for p in per) for k in per[0] if not k.startswith("_")}; g.update({k + "_sd": st.stdev(p[k] for p in per) for k in ("acc", "conflict") if k in per[0] and len(per) > 1}); g["_c"] = per[0]["_c"]; g["n_seeds"] = len(per)
    R["GROUND-ONTO (fused)"] = g
    if E("gen_qwen2_5_vl_7b_leaves.jsonl"):     # plain Qwen2.5-VL-7B (no GROUND checkpoint, no lens): verify-only GROUND-ONTO
        PQ = {r["image_id"]: r["m"] for r in jl("gen_qwen2_5_vl_7b_leaves.jsonl")}
        if all(q["image_id"] in PQ for q in dev + te): R["GROUND-ONTO, plain Qwen2.5-VL (verify)"] = run(dev, te, lambda q: max(PQ[q["image_id"]][c] for c in U[q["category"]]["members"]))
    else: missing.append("gen_qwen2_5_vl_7b_leaves.jsonl")
    if owl:
        dq, tq = [q for q in dev if q["image_id"] in owl], [q for q in te if q["image_id"] in owl]
        R["Detector: category name (Det-B0)"] = run(dq, tq, lambda q: owl[q["image_id"]].get(q["category"], 0.0))
        R["Detector: LLM-compiled 7B (Det-LLM)"] = run(dq, tq, lambda q: max((owl[q["image_id"]][c] for c in (LL.get(f"user:{q['category']}", {}).get("members") or [])), default=-1.0))
        if L32: R["Detector: LLM-compiled 32B (Det-LLM-32B)"] = run(dq, tq, lambda q: max((owl[q["image_id"]][c] for c in (L32.get(f"user:{q['category']}", {}).get("members") or [])), default=-1.0))
        R["Detector: reasoner-compiled (Det-ONTO)"] = run(dq, tq, lambda q: max(owl[q["image_id"]][c] for c in U[q["category"]]["members"]))
    bl = [k for k in R if not k.startswith("GROUND") and not k.startswith("Detector")]
    best = max(bl, key=lambda k: R[k]["acc"]); d = boot(R["GROUND-ONTO (fused)"]["_c"], R[best]["_c"], [q["image_id"] for q in te])
    ci = [i for i, q in enumerate(te) if q["conflict"]]
    dc = boot([R["GROUND-ONTO (fused)"]["_c"][i] for i in ci], [R[best]["_c"][i] for i in ci], [te[i]["image_id"] for i in ci]) if ci else None
    RES[name] = {"methods": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in R.items()}, "best_baseline": best, "boot": d, "boot_conflict": dc, "n_test": len(te)}
    if sfx == "_wn":
        for X, lab in (("llava_1_5_7b", "LLaVA-1.5-7B"), ("internvl2_5_8b", "InternVL2.5-8B")):
            if not (E(f"gen_{X}_questions_wn.jsonl") and E(f"gen_{X}_leaves.jsonl")): missing.append(f"gen_{X}_wn"); continue
            lv = {r["image_id"]: r["m"] for r in jl(f"gen_{X}_leaves.jsonl")}; qq = [q for q in jl(f"gen_{X}_questions_wn.jsonl") if q["image_id"] in lv]
            dv, tt = [q for q in qq if q["split"] == "dev"], [q for q in qq if q["split"] == "test"]
            RX = {"No definitions (B0)": run(dv, tt, lambda q: q["m_B0"]), "Member list in context (B1-c)": run(dv, tt, lambda q: q["m_B1_compiled"]),
                  "LLM-compiled 7B + leaf evidence (B2)": run(dv, tt, lambda q: max((lv[q["image_id"]][c] for c in (LL.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0)),
                  "GROUND-ONTO (verify)": run(dv, tt, lambda q: max(lv[q["image_id"]][c] for c in U[q["category"]]["members"]))}
            bb = max([k for k in RX if not k.startswith("GROUND")], key=lambda k: RX[k]["acc"])
            RES[f"WordNet|{lab}"] = {"methods": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in RX.items()}, "best_baseline": bb,
                                     "boot": boot(RX["GROUND-ONTO (verify)"]["_c"], RX[bb]["_c"], [q["image_id"] for q in tt])}
# lexical variants with the 32B compiler
for sfx, name in (("_lex", "o1-lexical"), ("_o2_lex", "o2-lexical")):
    if not (E(f"llm_compiled{sfx}_32b.json") and E(f"baselines_test_user{sfx}.jsonl")): missing.append(f"lexical{sfx}_32b"); continue
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); L32 = json.load(open(f"{O}/llm_compiled{sfx}_32b.json")); L0 = leaves_q(0)
    dev, te = [q for q in jl(f"baselines_dev_user{sfx}.jsonl") if q["image_id"] in L0], [q for q in jl(f"baselines_test_user{sfx}.jsonl") if q["image_id"] in L0]
    ren = [i for i, q in enumerate(te) if U[q["category"]]["family"] in ("F1", "F2", "F3")]
    r = run(dev, te, lambda q: max((fused(L0, q["image_id"], c) for c in (L32.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))
    RES[name] = {"B2-32B renamed acc": acc([1.0 if r["_c"][i] else 0.0 for i in ren], [1.0] * len(ren), 0.5)}
    if E(f"llm_compiled{sfx}_32b_cot.json"):
        Lc = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot.json")); rc = run(dev, te, lambda q: max((fused(L0, q["image_id"], c) for c in (Lc.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))
        RES[name]["B2-32B-CoT renamed acc"] = acc([1.0 if rc["_c"][i] else 0.0 for i in ren], [1.0] * len(ren), 0.5)
    if E(f"llm_compiled{sfx}_32b_cot_opaque.json"):
        Lo = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot_opaque.json")); ro = run(dev, te, lambda q: max((fused(L0, q["image_id"], c) for c in (Lo.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))
        RES[name]["B2-32B-CoT opaque-ID renamed acc"] = acc([1.0 if ro["_c"][i] else 0.0 for i in ren], [1.0] * len(ren), 0.5)
        RES[name]["opaque exact"] = sum(v["exact"] for k, v in Lo.items() if k.startswith("user:"))
    else: missing.append(f"llm_compiled{sfx}_32b_cot_opaque.json")
json.dump({"results": RES, "missing": missing}, open(f"{O}/EXTRA_RESULTS.json", "w"), indent=1, default=float)
# tables
if "WordNet" in RES:
    r = RES["WordNet"]["methods"]; order = [k for k in r]; cols = [("acc", "Acc"), ("std", "WordNet categories"), ("edit", "Edited categories"), ("conflict", "Prior conflict")]
    best = {c: max(r[m].get(c, -1) for m in order if not m.startswith("Detector")) for c, _ in cols}
    T = ["% AUTO-GENERATED by scripts/oc_extra_analyse.py: OntoControl-WordNet TEST (real WordNet hierarchy over COCO + user edits; exhaustive COCO gold; DEV thresholds)",
         "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", "Method (Qwen2.5-VL-7B) & " + " & ".join(h for _, h in cols) + " \\\\", "\\midrule"]
    for m in order:
        cells = []
        for c, _ in cols:
            v = r[m].get(c); s = "--" if v is None else (f"\\textbf{{{v:.1f}}}" if round(v, 1) == round(best[c], 1) else f"{v:.1f}")
            if v is not None and c + "_sd" in r[m]: s += f"$\\pm${r[m][c + '_sd']:.1f}"
            cells.append(s)
        T.append(m.replace("&", "\\&") + " & " + " & ".join(cells) + " \\\\")
    for lab in ("LLaVA-1.5-7B", "InternVL2.5-8B"):
        if f"WordNet|{lab}" in RES:
            T.append("\\midrule"); rr = RES[f"WordNet|{lab}"]["methods"]
            for m in rr: T.append(f"{lab}: {m} & " + " & ".join("--" if rr[m].get(c) is None else f"{rr[m][c]:.1f}" for c, _ in cols) + " \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]; open(W + "/paper_tables/ontocontrol_wn.tex", "w").write("\n".join(T) + "\n")
rows = [n for n in ("o1", "o2", "WordNet") if n in RES]
if rows:
    meths = ["GROUND-ONTO, plain Qwen2.5-VL (verify)", "LLM-compiled 7B + leaf evidence (B2)", "LLM-compiled 32B + leaf evidence (B2-32B)", "LLM-compiled 32B, chain-of-thought (B2-32B-CoT)", "Detector: category name (Det-B0)", "Detector: LLM-compiled 7B (Det-LLM)",
             "Detector: LLM-compiled 32B (Det-LLM-32B)", "Detector: reasoner-compiled (Det-ONTO)", "GROUND-ONTO (fused)"]
    T = ["% AUTO-GENERATED by scripts/oc_extra_analyse.py: stronger compiler and detector evidence (TEST accuracy / prior-conflict accuracy)", "\\begin{tabular}{l" + "c" * len(rows) + "}", "\\toprule",
         "Method & " + " & ".join(rows) + " \\\\", "\\midrule"]
    for m in meths:
        cells = []
        for n in rows:
            v = RES[n]["methods"].get(m)
            bm = max(RES[n]["methods"][k]["acc"] for k in meths if k in RES[n]["methods"] and not k.startswith("Detector")); bc = max(RES[n]["methods"][k].get("conflict", -1) for k in meths if k in RES[n]["methods"] and not k.startswith("Detector"))
            fa = (lambda x, b: f"\\textbf{{{x:.1f}}}" if (not m.startswith("Detector") and round(x, 1) == round(b, 1)) else f"{x:.1f}")
            cells.append("--" if v is None else f"{fa(v['acc'], bm)} / {fa(v.get('conflict', float('nan')), bc)}")
        T.append(m + " & " + " & ".join(cells) + " \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]; open(W + "/paper_tables/compiler_detector.tex", "w").write("\n".join(T) + "\n")
print("missing:", missing)
for n, v in RES.items():
    if "methods" in v: print(n, {k: round(m["acc"], 1) for k, m in v["methods"].items()}, "best:", v["best_baseline"], "boot:", [round(x, 2) for x in v["boot"]])
    else: print(n, v)
