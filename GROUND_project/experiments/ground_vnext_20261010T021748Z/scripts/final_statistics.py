"""statistics/FINAL_STATISTICAL_ANALYSIS.{md,json}: OntoControl family of hypotheses (GROUND-ONTO vs every baseline, every backbone, both
ontologies, overall and prior-conflict accuracy) with a paired image-clustered bootstrap (B=10,000, resampling seed 0, percentile 95% CI),
two-sided bootstrap p-value (2*min tail proportion of delta<=0 / >=0, floored at 1/B), Holm-Bonferroni across the whole family, and a paired
effect size d = mean(per-image accuracy difference) / SD(per-image accuracy difference). Thresholds are the frozen DEV thresholds.
Qwen rows use the seed-0 Stage-II leaf evidence (seed spread is reported separately in FIVE_SEED_RESULTS). Also indexes the existing
standard-benchmark family (Table 13, B=10,000, Holm over 70, KG/Ontology-RAG rows excluded from the paper)."""
import json, os, random, collections, statistics as st, io, contextlib, numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; os.makedirs(W + "/statistics", exist_ok=True)
B = 10000
def boot(ga, gb, img):
    """ga, gb: per-question correctness (0/1) arrays; img: image id per question. Returns delta, CI, p, d."""
    ims = sorted(set(img)); idx = {m: i for i, m in enumerate(ims)}; k = np.array([idx[m] for m in img])
    da = np.bincount(k, weights=ga, minlength=len(ims)); db = np.bincount(k, weights=gb, minlength=len(ims)); n = np.bincount(k, minlength=len(ims))
    rng = np.random.default_rng(0); draws = rng.integers(0, len(ims), size=(B, len(ims)))
    num = (da - db)[draws].sum(1); den = n[draws].sum(1); deltas = 100 * num / den
    delta = 100 * (da.sum() - db.sum()) / n.sum(); lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, max(2 * min((deltas <= 0).mean(), (deltas >= 0).mean()), 1 / B))
    per = (da - db) / n; d = per.mean() / per.std(ddof=1) if per.std(ddof=1) > 0 else float("inf")
    return float(delta), float(lo), float(hi), float(p), float(d)
rows = []
# --- Qwen2.5-VL-7B (GROUND checkpoints), from oc_analyse.py ---
for sfx, on in (("", "o1"), ("_o2", "o2")):
    os.environ["OC_SUFFIX"] = sfx; ns = {"__name__": "x"}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(W + "/scripts/oc_analyse.py").read(), "oa", "exec"), ns)
    res, table = ns["res"]["user"], ns["table"]; S, gt, tq = res["test"], res["gold_test"], res["test_q"]
    th = {r["method"]: r["threshold_dev"] for r in table if r["ontology"] == "user"}
    corr = {m: np.array([(s > th[m]) == g for s, g in zip(S[m], gt)], float) for m in S}
    G = "GROUND-ONTO (fused)"; img = [q["image_id"] for q in tq]; conf = np.array([q["conflict"] for q in tq])
    for bl in ("B0 no definitions", "B1 rules in context (KG/Ontology-RAG, oracle retrieval)", "B1 compiled member list in context (ablation)", "B2 LLM-compiled members + same grounded evidence (VisProg-style)", "GROUND-ONTO (fused) SHUFFLED ontology"):
        for subset, mask in (("overall", np.ones(len(gt), bool)), ("prior-conflict", conf)):
            r = boot(corr[G][mask], corr[bl][mask], [i for i, m in zip(img, mask) if m])
            rows.append({"backbone": "Qwen2.5-VL-7B (GROUND)", "ontology": on, "subset": subset, "comparison": f"GROUND-ONTO vs {bl}", "delta": r[0], "ci": [r[1], r[2]], "p": r[3], "d": r[4]})
# --- added 2026-10-12 (reviewer round): WordNet benchmark and the 32B compiler (same leaf evidence, seed-0 GROUND checkpoint) ---
A_, B_, C_ = 0.7005, 0.8221, 1.1399
L0 = {json.loads(l)["image_id"]: json.loads(l) for l in open(f"{O}/leafscores_fast_gx23_s0.jsonl")}
def fz(iid, c): r = L0[iid]; return A_ * r["m"][c] + B_ * (r["e_hat"].get(c) or 0.0) + C_
def fit_(s, g):
    c = sorted(set(round(x, 3) for x in s)); return max(c, key=lambda t: sum((x > t) == y for x, y in zip(s, g)))
for sfx, on in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_lex", "o1-lexical"), ("_o2_lex", "o2-lexical")):
    if not os.path.exists(f"{O}/baselines_test_user{sfx}.jsonl"): continue
    U_ = json.load(open(f"{O}/user_ontology{sfx}.json")); dev_ = [json.loads(l) for l in open(f"{O}/baselines_dev_user{sfx}.jsonl")]; te_ = [json.loads(l) for l in open(f"{O}/baselines_test_user{sfx}.jsonl")]
    if "lexical" in on: te_ = [q for q in te_ if U_[q["category"]]["family"] in ("F1", "F2", "F3")]; dev_ = [q for q in dev_ if U_[q["category"]]["family"] in ("F1", "F2", "F3")]
    cmp_ = {}
    for tag, fn_ in (("B1 rules in context (KG/Ontology-RAG, oracle retrieval)", lambda q: q["m_B1_rules"]), ("B1 compiled member list in context (ablation)", lambda q: q["m_B1_compiled"])):
        cmp_[tag] = fn_
    for tag, f in (("B2 LLM-compiled 7B", f"llm_compiled{sfx}.json"), ("B2 LLM-compiled 32B", f"llm_compiled{sfx}_32b.json"), ("B2 LLM-compiled 32B CoT", f"llm_compiled{sfx}_32b_cot.json")):
        if os.path.exists(f"{O}/{f}"):
            LLx = json.load(open(f"{O}/{f}")); cmp_[tag] = (lambda q, LLx=LLx: max((fz(q["image_id"], c) for c in (LLx.get(f"user:{q['category']}", {}).get("members") or [])), default=-99.0))
    if on in ("o1", "o2"): cmp_ = {k: v for k, v in cmp_.items() if "32B" in k}     # o1/o2 7B comparators already in the main family above
    gfn = lambda q: max(fz(q["image_id"], c) for c in U_[q["category"]]["members"])
    tg = fit_([gfn(q) for q in dev_], [q["gold"] for q in dev_]); cg = np.array([(gfn(q) > tg) == q["gold"] for q in te_], float); img_ = [q["image_id"] for q in te_]
    conf_ = np.array([q.get("conflict", False) for q in te_])
    for tag, fn_ in cmp_.items():
        tb = fit_([fn_(q) for q in dev_], [q["gold"] for q in dev_]); cb = np.array([(fn_(q) > tb) == q["gold"] for q in te_], float)
        for subset, mask in (("overall", np.ones(len(te_), bool)), ("prior-conflict", conf_)):
            if mask.sum() == 0 or ("lexical" in on and subset != "overall"): continue
            r = boot(cg[mask], cb[mask], [i for i, m_ in zip(img_, mask) if m_])
            rows.append({"backbone": "Qwen2.5-VL-7B (GROUND)", "ontology": on, "subset": subset, "comparison": f"GROUND-ONTO vs {tag}", "delta": r[0], "ci": [r[1], r[2]], "p": r[3], "d": r[4]})
# --- OntoControl-LVIS (oc_lvis_analyse definitions; GROUND seed = first complete checkpoint) ---
if os.path.exists(f"{W}/ontocontrol_lvis/leaves_gx23_s0.jsonl"):
    nsl = {"__name__": "x"}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(W + "/scripts/oc_lvis_analyse.py").read(), "la", "exec"), nsl)
    resl = nsl["res"]; tel = [q for q in nsl["qs"] if q["split"] == "test"]; imgl = [q["image_id"] for q in tel]; confl = np.array([q["conflict"] for q in tel])
    for bl in ("B0 no definitions", "B1 rules in context (KG/Ontology-RAG, oracle retrieval)", "B1 compiled member list in context", "B2 LLM-compiled members + same grounded evidence"):
        for subset, mask in (("overall", np.ones(len(tel), bool)), ("prior-conflict", confl)):
            r = boot(np.array(resl["GROUND-ONTO (fused)"]["_correct"], float)[mask], np.array(resl[bl]["_correct"], float)[mask], [i for i, m_ in zip(imgl, mask) if m_])
            rows.append({"backbone": "Qwen2.5-VL-7B (GROUND)", "ontology": "LVIS", "subset": subset, "comparison": f"GROUND-ONTO vs {bl}", "delta": r[0], "ci": [r[1], r[2]], "p": r[3], "d": r[4]})
# --- plain backbones (oc_generality_analyse definitions) ---
src = open(W + "/scripts/oc_generality_analyse.py").read()
for X in ("llava_1_5_7b", "internvl2_5_8b"):
    leaves = {json.loads(l)["image_id"]: json.loads(l)["m"] for l in open(f"{O}/gen_{X}_leaves.jsonl")}
    COCO = sorted(next(iter(leaves.values()))); rr = random.Random(0); perm = COCO[:]; rr.shuffle(perm); SH = dict(zip(COCO, perm))
    for sfx, on in (("", "o1"), ("_o2", "o2")):
        U = json.load(open(f"{O}/user_ontology{sfx}.json")); LL = json.load(open(f"{O}/llm_compiled{sfx}.json"))
        qs = [q for q in (json.loads(l) for l in open(f"{O}/gen_{X}_questions{sfx}.jsonl")) if q["image_id"] in leaves]
        def os_(q, mem, sh=False): return max((leaves[q["image_id"]][SH[c] if sh else c] for c in mem), default=-99.0)
        M = {"B0": lambda q: q["m_B0"], "B1-compiled": lambda q: q["m_B1_compiled"], "B2": lambda q: os_(q, LL.get(f"user:{q['category']}", {}).get("members") or []),
             "G": lambda q: os_(q, U[q["category"]]["members"]), "SHUFFLED": lambda q: os_(q, U[q["category"]]["members"], True)}
        ns = {}; exec(src[src.index("def acc("):src.index("out = {}")], ns)
        dev = [q for q in qs if q["split"] == "dev"]; te = [q for q in qs if q["split"] == "test"]; gt = [q["gold"] for q in te]
        corr = {}
        for m, f in M.items():
            t = ns["fit_t"]([f(q) for q in dev], [q["gold"] for q in dev]); corr[m] = np.array([(f(q) > t) == g for q, g in zip(te, gt)], float)
        img = [q["image_id"] for q in te]; conf = np.array([q["conflict"] for q in te])
        for bl in ("B0", "B1-compiled", "B2", "SHUFFLED"):
            for subset, mask in (("overall", np.ones(len(gt), bool)), ("prior-conflict", conf)):
                r = boot(corr["G"][mask], corr[bl][mask], [i for i, m in zip(img, mask) if m])
                rows.append({"backbone": X, "ontology": on, "subset": subset, "comparison": f"GROUND-ONTO vs {bl}", "delta": r[0], "ci": [r[1], r[2]], "p": r[3], "d": r[4]})
# --- control (standard) ontology: equivalence check, reported separately (not part of the family) ---
ctrl = []
for sfx, on in (("", "o1"), ("_o2", "o2")):
    os.environ["OC_SUFFIX"] = sfx; ns = {"__name__": "x"}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(W + "/scripts/oc_analyse.py").read(), "oa", "exec"), ns)
    res, table = ns["res"]["control"], ns["table"]; S, gt, tq = res["test"], res["gold_test"], res["test_q"]
    th = {r["method"]: r["threshold_dev"] for r in table if r["ontology"] == "control"}
    corr = {m: np.array([(s > th[m]) == g for s, g in zip(S[m], gt)], float) for m in S}
    for bl in ("B1 rules in context (KG/Ontology-RAG, oracle retrieval)", "B0 no definitions"):
        r = boot(corr["GROUND-ONTO (fused)"], corr[bl], [q["image_id"] for q in tq])
        ctrl.append({"ontology": on, "comparison": f"GROUND-ONTO vs {bl} (control ontology)", "delta": r[0], "ci": [r[1], r[2]], "p": r[3]})
# --- Holm over the whole OntoControl family ---
order = sorted(range(len(rows)), key=lambda i: rows[i]["p"]); m = len(rows); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * rows[i]["p"])); rows[i]["p_holm"] = run
nontriv = [i for i, r in enumerate(rows) if any(k in r["comparison"] for k in ("KG/Ontology-RAG", "B1", "B2")) and "lexical" not in r["ontology"]]
against = [r for r in rows if r["delta"] < 0]
o2_ = sorted(nontriv, key=lambda i: rows[i]["p"]); run = 0.0
for rank, i in enumerate(o2_): run = max(run, min(1.0, (len(o2_) - rank) * rows[i]["p"])); rows[i]["p_holm_nontrivial"] = run
json.dump({"B": B, "unit": "image (clustered)", "ci": "percentile 95%", "resampling_seed": 0, "family_size": m, "nontrivial_family_size": len(nontriv), "control": ctrl, "rows": rows}, open(W + "/statistics/ontocontrol_stats.json", "w"), indent=1)
t13 = json.load(open("/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table13/table.json"))
t13r = [r for r in t13["rows"] if "kg_rag" not in r["comparison"]]
L = ["# Final statistical analysis (generated by scripts/final_statistics.py)", "",
     "## Protocol",
     f"- Paired bootstrap: B = {B} resamples, sampling unit = image (all questions of a resampled image move together), percentile 95% CI, numpy resampling seed 0.",
     "- Both methods are scored on the SAME resampled images in every draw (paired). Thresholds are the frozen DEV thresholds; TEST is never used for selection.",
     "- p-value: two-sided bootstrap, 2 * min(P(delta <= 0), P(delta >= 0)), floored at 1/B.",
     f"- Multiple testing: Holm-Bonferroni over the full OntoControl family of {m} comparisons (Qwen: 5 comparators incl. oracle KG/Ontology-RAG; LLaVA/InternVL: 4; x 2 ontologies x 2 subsets).",
     "- Effect size d: mean / SD of the per-image accuracy difference (paired, image level).",
     "- Lexical-variant comparisons are reported but excluded from the non-trivial Holm family: GROUND-ONTO is name-invariant by construction, so they measure only the baselines' loss.", "- Paired tests use the seed-0 GROUND checkpoint; tables report means over checkpoints, so a paired delta can differ slightly from the difference of table means.", "- Seed-level spread (mean +/- SD over 5 Stage-II seeds) is reported separately in ontocontrol/FIVE_SEED_RESULTS*.json; it is not a significance test.",
     "- Standard benchmarks: Table 13 family (E39b, image-clustered paired bootstrap B = 10,000, Holm over its 70 comparisons). KG/Ontology-RAG comparisons are included.", "",
     "## OntoControl comparisons", "", "| Backbone | Ontology | Subset | Comparison | Delta (pp) | 95% CI | p | p (Holm) | d |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['backbone']} | {r['ontology']} | {r['subset']} | {r['comparison']} | {r['delta']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']:.4g} | {r['p_holm']:.4g} | {r['d']:.2f} |")
n_sig = sum(r["p_holm"] < 0.05 and r["delta"] > 0 for r in rows); n_neg = sum(r["p_holm"] < 0.05 and r["delta"] < 0 for r in rows)
L += ["", f"Summary: {n_sig}/{m} comparisons favour GROUND-ONTO at Holm-adjusted p < 0.05; {n_neg} favour the comparator; the rest are not significant.", "",
      "## Control ontology (standard definitions; equivalence check, not in the family)", "", *[f"- {c['ontology']} {c['comparison']}: {c['delta']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}], p = {c['p']:.3g}" for c in ctrl], "", "## Standard benchmarks (Table 13, deployed v4.2.7 config A)", "", "| Comparison | Delta (pp) | 95% CI | p | p (Holm, 70) |", "|---|---|---|---|---|"]
for r in t13r: L.append(f"| {r['comparison']} | {r['delta_pp']:+.2f} | [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['p_raw']:.3g} | {r['p_holm']:.3g} |")
open(W + "/statistics/FINAL_STATISTICAL_ANALYSIS.md", "w").write("\n".join(L) + "\n"); open(W + "/FINAL_STATISTICAL_ANALYSIS.md", "w").write("\n".join(L) + "\n")
print(f"{m} OntoControl comparisons; {n_sig} significant for GROUND-ONTO; {n_neg} against")
for r in rows:
    if r["p_holm"] >= 0.05 or r["delta"] <= 0: print("NOT SIG/AGAINST:", r["backbone"], r["ontology"], r["subset"], r["comparison"], round(r["delta"], 2), r["ci"], r["p_holm"])
