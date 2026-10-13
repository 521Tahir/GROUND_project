"""M4: completion audit of direct multimodal CoT (Qwen2.5-VL-7B and -32B) on the pre-registered 800-question TEST subsets.
For every file: original token cap, outputs at the cap (truncated), outputs re-generated with 1,024 tokens (greedy; identical to a full re-run),
outputs still at 1,024 tokens after the retry and their cause (a repetition loop = non-terminating generation vs a long but progressing
answer), unparseable outputs (scored wrong, reported separately), accuracy, mean generated tokens and seconds per question, and paired outcomes
against GROUND-ONTO V1 (A4 max / fuzzy min-max) and GROUND-ONTO V2 (banded leaf decisions + exact value; band and U-policy on DEV) on the
SAME questions (image-clustered bootstrap, McNemar). HISTORICAL benchmarks. Writes GROUND_V2/results/TABLE_DATA/m4_directcot.json."""
import json, os, sys, collections
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula
from ground_onto.semantics import T, F, U
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
src = open(V1 + "/code/v1_paired_vs_compiler.py").read(); exec(src[src.index("def mcnemar"):src.index("OUT = {}")])
P4 = lambda i, c: prob(CAL2, feat2, i, c)
def fz(f, p):
    k = next(iter(f))
    if k == "leaf": return p(f["leaf"])
    if k == "missing": return 0.0
    if k == "not": return 1 - fz(f["not"], p)
    if k == "and": return min(fz(x, p) for x in f["and"])
    return max(fz(x, p) for x in f["or"])
def loop_cause(text):
    ls = [l.strip() for l in text.strip().splitlines() if l.strip()][-30:]
    return "repetition loop" if len(ls) >= 10 and len(set(ls)) <= len(ls) // 2 else "long, progressing"
OUT = {}
FILES = [("o1", "", "direct_cot.jsonl", 320, "7B"), ("o1-misleading", "_lex", "direct_cot_lex.jsonl", 320, "7B"), ("OpenImages", "_oi", "direct_cot_oi.jsonl", 320, "7B"),
         ("o1-Bool", "_bool", "direct_cot_bool.jsonl", 384, "7B"), ("o1", "", "direct_cot_vl32b.jsonl", 320, "VL-32B"),
         ("o1-misleading", "_lex", "direct_cot_lex_vl32b.jsonl", 320, "VL-32B"), ("OpenImages", "_oi", "direct_cot_oi_vl32b.jsonl", 1024, "VL-32B")]
CACHE = {}
def ground_preds(sfx):
    if sfx in CACHE: return CACHE[sfx]
    U_ = json.load(open(f"{O}/user_ontology{sfx}.json")); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U_.items()}, LEAVES)
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    Fm = {q: concept_formula(C, q) for q in {x["category"] for x in qd + qt}}
    sv1 = lambda q: fz(Fm[q["category"]], lambda c: P4(q["image_id"], c)); t1 = fit_tau([sv1(q) for q in qd], [q["gold"] for q in qd])
    v1 = {(q["image_id"], q["category"]): sv1(q) > t1 for q in qt}
    allp = np.array([P4(i, c) for i in dev_imgs for c in LEAVES]); lows = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
    def ans(qs, lo, hi):
        return [decide(C, q["category"], {c: (T if P4(q["image_id"], c) > hi else F if P4(q["image_id"], c) <= lo else U) for c in LEAVES})[0] for q in qs]
    best = None
    for lo in lows:
        for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}):
            if hi <= lo: continue
            a_ = ans(qd, lo, hi)
            for pol in ("YES", "NO"):
                acc_ = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, qd)])
                if best is None or acc_ > best[0] + 1e-12: best = (acc_, lo, hi, pol)
    _, lo, hi, pol = best; at = ans(qt, lo, hi)
    v2 = {(q["image_id"], q["category"]): (a == "YES") or (a == "UNKNOWN" and pol == "YES") for q, a in zip(qt, at)}
    CACHE[sfx] = (v1, v2, {"lo": lo, "hi": hi, "u_policy": pol}); return CACHE[sfx]
for bench, sfx, fn, cap, model in FILES:
    p = f"{O}/{fn}"
    if not os.path.exists(p): OUT[f"{bench} / {model}"] = {"status": "not run yet", "file": fn}; continue
    orig = [json.loads(l) for l in open(p)]; rp = p.replace(".jsonl", "_retry.jsonl")
    retry = {(r["image_id"], r["category"]): r for r in map(json.loads, open(rp))} if os.path.exists(rp) else {}
    at_cap = [r for r in orig if r["gen_tokens"] >= cap]; R = load(p)
    missing_retry = [r for r in at_cap if (r["image_id"], r["category"]) not in retry]
    still = [r for r in R if r["gen_tokens"] >= 1024]
    v1, v2, rule = ground_preds(sfx)
    keys = [(r["image_id"], r["category"]) for r in R]; g = np.array([r["gold"] for r in R]); imgs = [k[0] for k in keys]
    c_dc = np.array([r["answer"] is not None and r["answer"] == r["gold"] for r in R], float)
    res = {"model": model, "n": len(R), "orig_cap": cap, "at_orig_cap": len(at_cap), "retried_1024": len(at_cap) - len(missing_retry),
           "retry_complete": not missing_retry, "still_at_1024": len(still), "still_at_1024_causes": dict(collections.Counter(loop_cause(r["text"]) for r in still)),
           "unparsed": sum(r["answer"] is None for r in R), "acc": 100 * c_dc.mean(), "acc_original_capped_files": 100 * np.mean([r["answer"] is not None and r["answer"] == r["gold"] for r in orig]),
           "gen_tokens_mean": float(np.mean([r["gen_tokens"] for r in R])), "gen_tokens_p95": float(np.percentile([r["gen_tokens"] for r in R], 95)),
           "sec_per_q_mean": float(np.mean([r["seconds"] for r in R])), "v2_rule": rule, "paired": {}}
    if missing_retry: res["status"] = f"INCOMPLETE: {len(missing_retry)} truncated outputs not yet re-generated"
    for nm, P in (("GROUND-ONTO V1", v1), ("GROUND-ONTO V2", v2)):
        if not all(k in P for k in keys): res["paired"][nm] = "subset not covered"; continue
        c_g = np.array([P[k] == y for k, y in zip(keys, g)], float); ci = boot_delta(imgs, c_dc, c_g)
        res["paired"][nm] = {"acc_ground": 100 * c_g.mean(), "delta_ground_minus_cot": 100 * (c_g - c_dc).mean(), "ci": ci,
                             "discordant": [int(((c_g == 1) & (c_dc == 0)).sum()), int(((c_g == 0) & (c_dc == 1)).sum())],
                             "mcnemar": mcnemar(int(((c_g == 1) & (c_dc == 0)).sum()), int(((c_g == 0) & (c_dc == 1)).sum()))}
    OUT[f"{bench} / {model}"] = res
    print(bench, model, {k: v for k, v in res.items() if k not in ("paired", "v2_rule")}, {k: (round(v["delta_ground_minus_cot"], 2) if isinstance(v, dict) else v) for k, v in res["paired"].items()})
json.dump(OUT, open(V2 + "/results/TABLE_DATA/m4_directcot.json", "w"), indent=1, default=float)
