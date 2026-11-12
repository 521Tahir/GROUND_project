"""OntoControl-LVIS analysis (rules identical to oc_analyse.py: DEV-fitted threshold, TEST accuracy; image-clustered paired bootstrap B=10,000).
Methods: B0, B1-rules (KG/Ontology-RAG protocol, oracle-retrieved rules), B1-compiled, B2 (LLM-compiled lists + the same GROUND leaf evidence),
GROUND-ONTO (fused / verify), shuffled-ontology control. GROUND rows: mean +/- SD over the Stage-II seeds whose leaf files are complete.
B2 lists are re-parsed from the stored raw text with a lenient parser (whole items; exact leaf, leaf without its parenthetical, or plural; ambiguous
base names map to every matching leaf), which can only help B2. Writes ontocontrol_lvis/LVIS_RESULTS.json, paper_tables/ontocontrol_lvis.tex."""
import json, os, random, re, statistics as st, collections, glob
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol_lvis"; A, B, Cc = 0.7005, 0.8221, 1.1399
LEAVES = json.load(open(f"{O}/leaves.json")); QS = [dict(json.loads(l), split=s) for s in ("dev", "test") for l in open(f"{O}/{s}_user.jsonl")]
def key(q): return f"{q['split']}|{q['image_id']}|{q['category']}|{','.join(q['members'])}"
base = collections.defaultdict(set)
for l in LEAVES:
    for v in {l.lower(), re.sub(r"\s*\(.*?\)", "", l).lower().strip()}:
        base[v].add(l); base[v + "s"].add(l); base[v + "es"].add(l)
def parse(raw):
    out = set()
    for it in re.split(r",|;|\n|\band\b", raw.lower()):
        it = re.sub(r"^(a|an|the)\s+", "", it.strip(" .*-\t")).strip()
        if it in base: out |= base[it]
    return sorted(out)
llm = {}
for l in open(f"{O}/llm_compiled.jsonl"):
    r = json.loads(l); llm[r["key"]] = parse(r["raw"])
bl = {json.loads(l)["key"]: json.loads(l) for l in open(f"{O}/baselines.jsonl")}
perm = LEAVES[:]; random.Random(0).shuffle(perm); SH = dict(zip(LEAVES, perm))
def leaves_file(ck):
    d = {}
    for l in open(f"{O}/leaves_{ck}.jsonl"):
        r = json.loads(l); e = d.setdefault(r["image_id"], {"m": {}, "e_hat": {}}); e["m"].update(r["m"]); e["e_hat"].update(r["e_hat"])
    return d
def acc(s, g, t): return 100 * sum((x > t) == y for x, y in zip(s, g)) / max(len(g), 1)
def fit_t(s, g):
    c = sorted(set(round(x, 3) for x in s)); p = sorted(zip(s, g)); n = len(p); npos = sum(g); bt, ba, i, nl, pl = None, -1, 0, 0, 0
    for t in c:
        while i < n and p[i][0] <= t: pl += p[i][1]; nl += (not p[i][1]); i += 1
        if nl + npos - pl > ba: ba, bt = nl + npos - pl, t
    return bt
qs = [q for q in QS if key(q) in bl and key(q) in llm]
seeds = []
for s in range(5):
    p = f"{O}/leaves_gx23_s{s}.jsonl"
    if not os.path.exists(p): continue
    L = leaves_file(f"gx23_s{s}")
    need_ok = all(q["image_id"] in L and all(m in L[q["image_id"]]["m"] for m in set(q["members"]) | {SH[m] for m in q["members"]} | set(llm[key(q)])) for q in qs)
    if need_ok: seeds.append((s, L))
print("complete seeds:", [s for s, _ in seeds], "questions:", len(qs), "/", len(QS))
def leaf(L, iid, c, how): r = L[iid]; m = r["m"][c]; e = r["e_hat"].get(c); return m if how == "verify" else A * m + B * (e or 0.0) + Cc
def gscore(L, q, how, mem): return max((leaf(L, q["image_id"], c, how) for c in mem), default=-99.0)
FAM = ("L1", "L2", "LC", "W")
def evaluate(scorefn):
    dev = [q for q in qs if q["split"] == "dev"]; te = [q for q in qs if q["split"] == "test"]
    t = fit_t([scorefn(q) for q in dev], [q["gold"] for q in dev]); s = [scorefn(q) for q in te]; g = [q["gold"] for q in te]
    r = {"acc": acc(s, g, t), "t": t, "_correct": [(x > t) == y for x, y in zip(s, g)]}
    for f in FAM:
        idx = [i for i, q in enumerate(te) if q["family"] == f]; r[f] = acc([s[i] for i in idx], [g[i] for i in idx], t)
    for nm, cond in (("conflict_no", lambda q: q["conflict"] and not q["gold"]), ("conflict_yes", lambda q: q["conflict"] and q["gold"]), ("conflict", lambda q: q["conflict"])):
        idx = [i for i, q in enumerate(te) if cond(q)]; r[nm] = acc([s[i] for i in idx], [g[i] for i in idx], t)
    nc = [i for i, q in enumerate(te) if q["family"] in ("L1", "L2") and any(m not in json.load(open(f"{O}/coco2lvis.json")).values() for m in q["members_present"] if True)] if False else None
    return r
res = {}
res["B0 no definitions"] = evaluate(lambda q: bl[key(q)]["m_B0"])
res["B1 rules in context (KG/Ontology-RAG, oracle retrieval)"] = evaluate(lambda q: bl[key(q)]["m_B1_rules"])
res["B1 compiled member list in context"] = evaluate(lambda q: bl[key(q)]["m_B1_compiled"])
S0 = seeds[0][1] if seeds else None
if S0 is not None:
    res["B2 LLM-compiled members + same grounded evidence"] = evaluate(lambda q: gscore(S0, q, "fused", llm[key(q)]))
    for how, nm in (("fused", "GROUND-ONTO (fused)"), ("verify", "GROUND-ONTO (verify)")):
        per = [evaluate(lambda q, L=L: gscore(L, q, how, q["members"])) for _, L in seeds]
        res[nm] = {k: st.mean(p[k] for p in per) for k in per[0] if not k.startswith("_") and k != "t"}; res[nm].update({k + "_sd": (st.stdev(p[k] for p in per) if len(per) > 1 else 0.0) for k in ("acc", "conflict")})
        res[nm]["_correct"] = per[0]["_correct"]; res[nm]["n_seeds"] = len(per)
    per = [evaluate(lambda q, L=L: gscore(L, q, "fused", [SH[m] for m in q["members"]])) for _, L in seeds]
    res["GROUND-ONTO SHUFFLED ontology"] = {k: st.mean(p[k] for p in per) for k in per[0] if not k.startswith("_") and k != "t"}
# paired bootstrap GROUND-ONTO (fused, seed 0) vs DEV-best baseline
te = [q for q in qs if q["split"] == "test"]; img = [q["image_id"] for q in te]
def devacc(nm):
    if nm.startswith("B2"): f = lambda q: gscore(S0, q, "fused", llm[key(q)])
    else: kk = {"B0 no definitions": "m_B0", "B1 rules in context (KG/Ontology-RAG, oracle retrieval)": "m_B1_rules", "B1 compiled member list in context": "m_B1_compiled"}[nm]; f = lambda q: bl[key(q)][kk]
    dev = [q for q in qs if q["split"] == "dev"]; s = [f(q) for q in dev]; g = [q["gold"] for q in dev]; return acc(s, g, fit_t(s, g))
boot = {}
if S0 is not None:
    bnames = [n for n in res if n.startswith("B")]; best = max(bnames, key=devacc)
    ims = sorted(set(img)); ix = {m: i for i, m in enumerate(ims)}; k = np.array([ix[m] for m in img]); n = np.bincount(k, minlength=len(ims))
    rng = np.random.default_rng(0); draws = rng.integers(0, len(ims), size=(10000, len(ims)))
    for subset, mask in (("overall", np.ones(len(te), bool)), ("conflict", np.array([q["conflict"] for q in te]))):
        ga = np.array(res["GROUND-ONTO (fused)"]["_correct"], float) * mask; gb = np.array(res[best]["_correct"], float) * mask; nm = np.bincount(k, weights=mask.astype(float), minlength=len(ims))
        da = np.bincount(k, weights=ga, minlength=len(ims)); db = np.bincount(k, weights=gb, minlength=len(ims))
        d = 100 * (da - db)[draws].sum(1) / nm[draws].sum(1); delta = 100 * (da.sum() - db.sum()) / nm.sum()
        boot[subset] = {"vs": best, "delta": float(delta), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1e-4))}
order = ["B0 no definitions", "B1 rules in context (KG/Ontology-RAG, oracle retrieval)", "B1 compiled member list in context", "B2 LLM-compiled members + same grounded evidence",
         "GROUND-ONTO (verify)", "GROUND-ONTO (fused)", "GROUND-ONTO SHUFFLED ontology"]
cols = [("acc", "Acc"), ("L1", "Custom"), ("L2", "Depth 2"), ("LC", "Name conflict"), ("conflict_no", "Conflict-no"), ("W", "WordNet (recall)")]
best = {c: max(res[m][c] for m in order if m in res and "SHUFFLED" not in m) for c, _ in cols}
T = ["% AUTO-GENERATED by scripts/oc_lvis_analyse.py (OntoControl-LVIS TEST, 300 COCO-val2017 images, 866 LVIS leaves; DEV thresholds)", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
     "Method & " + " & ".join(h for _, h in cols) + " \\\\", "\\midrule"]
for m in order:
    if m not in res: continue
    r = res[m]
    cell = lambda c: (f"\\textbf{{{r[c]:.1f}}}" if abs(r[c] - best[c]) < 1e-9 and "SHUFFLED" not in m else f"{r[c]:.1f}") + (f"$\\pm${r[c + '_sd']:.1f}" if c + "_sd" in r and r.get("n_seeds", 1) > 1 else "")
    T.append(m.replace("&", "\\&") + " & " + " & ".join(cell(c) for c, _ in cols) + " \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
open(W + "/paper_tables/ontocontrol_lvis.tex", "w").write("\n".join(T) + "\n")
mac = {}
if S0 is not None:
    g = res["GROUND-ONTO (fused)"]; mac.update({"LvisG": g["acc"], "LvisGConf": g["conflict"], "LvisGW": g["W"], "LvisGCustom": g["L1"], "LvisSeeds": g["n_seeds"],
                                                 "LvisShuf": res["GROUND-ONTO SHUFFLED ontology"]["acc"], "LvisDelta": boot["overall"]["delta"], "LvisLo": boot["overall"]["ci"][0], "LvisHi": boot["overall"]["ci"][1],
                                                 "LvisConfDelta": boot["conflict"]["delta"], "LvisConfLo": boot["conflict"]["ci"][0], "LvisConfHi": boot["conflict"]["ci"][1]})
    bb = max((m for m in order if m.startswith("B")), key=lambda m: res[m]["acc"]); mac.update({"LvisBest": res[bb]["acc"], "LvisBestConf": max(res[m]["conflict"] for m in order if m.startswith("B"))})
    mac.update({"LvisRules": res["B1 rules in context (KG/Ontology-RAG, oracle retrieval)"]["acc"], "LvisRulesConf": res["B1 rules in context (KG/Ontology-RAG, oracle retrieval)"]["conflict"],
                "LvisLlm": res["B2 LLM-compiled members + same grounded evidence"]["acc"], "LvisLlmConf": res["B2 LLM-compiled members + same grounded evidence"]["conflict"],
                "LvisBzero": res["B0 no definitions"]["acc"], "LvisBzeroConf": res["B0 no definitions"]["conflict"], "LvisComp": res["B1 compiled member list in context"]["acc"],
                "LvisRulesConfNo": res["B1 rules in context (KG/Ontology-RAG, oracle retrieval)"]["conflict_no"], "LvisCompConfNo": res["B1 compiled member list in context"]["conflict_no"],
                "LvisGConfNo": g["conflict_no"], "LvisLlmConfNo": res["B2 LLM-compiled members + same grounded evidence"]["conflict_no"]})
rep = json.load(open(f"{O}/BUILD_REPORT.json")); mac.update({"LvisNq": rep["test"]["n_q"], "LvisNconf": rep["test"]["conflict"], "LvisLeaves": rep["n_leaves"], "LvisNonCoco": 100 * rep["test"]["frac_members_non_coco"]})
json.dump({"results": {m: {k: v for k, v in r.items() if not k.startswith("_")} for m, r in res.items()}, "bootstrap": boot, "seeds": [s for s, _ in seeds], "macros": mac},
          open(f"{O}/LVIS_RESULTS.json", "w"), indent=1)
for m in order:
    if m in res: print(f"{m[:52]:52s} " + " ".join(f"{c}={res[m][c]:.1f}" for c, _ in cols) + f" conflict={res[m]['conflict']:.1f}")
print("bootstrap", boot)
