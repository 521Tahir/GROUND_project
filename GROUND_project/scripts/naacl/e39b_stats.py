"""E39 — statistics v2 (reviewer §9).

For POPE (several questions per image): IMAGE-CLUSTERED paired bootstrap (resample images with
replacement, recompute accuracy and per-partition F1 on the resampled question set), GROUND-X vs
the backbone AND vs every block-A baseline, matched seeds; 10,000 resamples; Holm across the
whole family of comparisons reported here. For the reasoning benchmarks (one question per image
in our subsets): example-level paired bootstrap plus a TOST-style non-inferiority check with margin
δ = 1.0 pp (non-inferior iff the lower 95% CI bound of Δ = GROUND − backbone exceeds −δ).
Seed semantics (from the code): GROUND seeds change Stage-2 initialisation/data order AND the
evaluation subset (n per seed, seeded draw); frozen baselines under greedy decoding vary only
through the seeded evaluation subset — that is the source of their seed variance.
"""
import glob, hashlib, json, math, os, random, statistics, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval import answers as A
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); t0 = time.time(); B = 10000; rng = np.random.default_rng(0)
GROUND = os.environ.get("E39_GROUND", "ground_gx23s"); BACKBONE = "qwen2_5_vl_7b"
BASELINES = os.environ.get("E39_BASELINES", "vcd,opera,spin,mrmkg,kg_rag,posthoc_verifier,aod,vti,ground_gx23,ground_gx23s_nofusion,ground_gx23s_notbox,ground_e35_writeback_v427,ground_gx23_notbox,ground_e35_lora_only,ground_e35_writeback").split(",")

def preds(exp_glob, method, bench):
    out = {}
    for p in glob.glob(str(R / exp_glob / f"*_{method}_{bench}_*" / "predictions.jsonl")):
        if any(t in p for t in ("_superseded", "SMOKE", "DIAG", "_dev")): continue
        mp = Path(p).parent / "metrics.json"
        if not mp.exists(): continue
        man = json.load(open(mp))["manifest"]
        if man["model"] != method or man["seed"] in out: continue
        out[man["seed"]] = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    return out

# POPE: id -> image cluster + category
import datasets as hf
ds = hf.load_dataset("lmms-lab/POPE", split="test")
img_of = {f"pope/{i}": s for i, s in enumerate(ds["image_source"])}; cat_of = {f"pope/{i}": c for i, c in enumerate(ds["category"])}
gold_of = {f"pope/{i}": (a.strip().lower() == "yes") for i, a in enumerate(ds["answer"])}

def pope_vectors(rows):
    ids = sorted(rows); y = np.array([gold_of[i] for i in ids]); yes = np.array([A.parse_yes_no(rows[i]["prediction"]) is True for i in ids])
    corr = np.array([A.parse_yes_no(rows[i]["prediction"]) == gold_of[i] for i in ids], dtype=float)
    return ids, y, yes, corr
def f1(y, yes, mask):
    tp = float((yes & y & mask).sum()); fp = float((yes & ~y & mask).sum()); fn = float((~yes & y & mask).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)
def cluster_boot(ids, stats_a, stats_b, metric):
    """metric(idx) -> value on index subset; clusters = images."""
    clusters = defaultdict(list)
    for k, i in enumerate(ids): clusters[img_of[i]].append(k)
    keys = list(clusters); obs = metric(np.arange(len(ids)))
    deltas = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(keys), len(keys)); idx = np.concatenate([clusters[keys[j]] for j in pick])
        deltas[b] = metric(idx)
    p = float(np.mean(deltas <= 0)) if obs > 0 else float(np.mean(deltas >= 0))
    return obs, float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)), min(1.0, 2 * p), len(keys)

report = {"B": B, "pope": {}, "reasoning": {}}
gp = preds("E*", GROUND, "pope_n1000")
for other in [BACKBONE] + BASELINES:
    op = preds("E*", other, "pope_n1000"); seeds = sorted(set(gp) & set(op))
    if not seeds: continue
    # pool matched seeds (each seed is a different 1000-question subset)
    ids_all, y_all, gy_all, gc_all, oy_all, oc_all = [], [], [], [], [], []
    for s in seeds:
        common = sorted(set(gp[s]) & set(op[s])); ids, y, gy, gc = pope_vectors({i: gp[s][i] for i in common}); _, _, oy, oc = pope_vectors({i: op[s][i] for i in common})
        ids_all += ids; y_all.append(y); gy_all.append(gy); gc_all.append(gc); oy_all.append(oy); oc_all.append(oc)
    y = np.concatenate(y_all); gy = np.concatenate(gy_all); gc = np.concatenate(gc_all); oy = np.concatenate(oy_all); oc = np.concatenate(oc_all)
    cats = np.array([cat_of[i] for i in ids_all]); res = {"seeds": seeds, "n_questions": len(ids_all)}
    res["accuracy"] = dict(zip(("delta", "ci_lo", "ci_hi", "p", "n_images"), cluster_boot(ids_all, None, None, lambda idx: float(gc[idx].mean() - oc[idx].mean()))))
    for c in ("random", "popular", "adversarial"):
        m = cats == c
        res[f"f1_{c}"] = dict(zip(("delta", "ci_lo", "ci_hi", "p", "n_images"), cluster_boot(ids_all, None, None, lambda idx, m=m: f1(y[idx], gy[idx], m[idx]) - f1(y[idx], oy[idx], m[idx]))))
    report["pope"][other] = res; print(other, json.dumps({k: (round(v["delta"] * 100, 2), round(v["ci_lo"] * 100, 2), round(v["ci_hi"] * 100, 2), v["p"]) for k, v in res.items() if isinstance(v, dict)}), flush=True)

# reasoning: example-level paired bootstrap + non-inferiority (vs backbone)
from ground.eval.datasets import load_benchmark
from ground.eval.harness import score_records
DELTA_NI = 0.01
for bench, n in (("gqa", 1000), ("scienceqa", 1000), ("mmmu", 1000), ("aokvqa", 1000), ("okvqa", 1000), ("muslr", 1000)):
    gp = preds("E*", GROUND, f"{bench}_n*"); op = preds("E*", BACKBONE, f"{bench}_n*"); seeds = sorted(set(gp) & set(op))
    if not seeds: continue
    g_all, o_all = [], []
    for s in seeds:
        recs = {r["id"]: r for r in load_benchmark(bench, n, s)}; common = [i for i in sorted(set(gp[s]) & set(op[s])) if i in recs]
        _, pg = score_records([recs[i] for i in common], [gp[s][i]["prediction"] for i in common]); _, po = score_records([recs[i] for i in common], [op[s][i]["prediction"] for i in common])
        g_all += pg; o_all += po
    g = np.array(g_all); o = np.array(o_all); d = g - o; obs = float(d.mean())
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p = min(1.0, 2 * float(np.mean(boots <= 0) if obs > 0 else np.mean(boots >= 0)))
    report["reasoning"][bench] = {"seeds": seeds, "n": int(len(d)), "delta": obs, "ci_lo": lo, "ci_hi": hi, "p": p,
                                  "non_inferior_at_1pp": bool(lo > -DELTA_NI), "ni_margin": DELTA_NI}
    print(bench, round(obs * 100, 2), round(lo * 100, 2), round(hi * 100, 2), p, "NI:", lo > -DELTA_NI, flush=True)
# Holm over the whole family reported here
fam = {f"pope:{o}:{k}": v["p"] for o, r in report["pope"].items() for k, v in r.items() if isinstance(v, dict)}
fam.update({f"reasoning:{b}": v["p"] for b, v in report["reasoning"].items()})
items = sorted(fam.items(), key=lambda kv: kv[1]); m = len(items); adj = {}; running = 0
for i, (k, p) in enumerate(items):
    running = max(running, (m - i) * p); adj[k] = min(1.0, running)
report["holm_family_size"] = m; report["p_holm"] = adj
out = R / "E39b" / f"E39b_stats_{GROUND}_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E39b", "model": f"analysis_stats_{GROUND}", "benchmark": "stats", "seed": 0, "n": B,
       "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
blob = json.dumps({"manifest": man, "metrics": report}, indent=1)
(out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
print("→", out, f"{time.time()-t0:.0f}s")
