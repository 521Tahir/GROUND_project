"""CHAIR audit (G09): recompute CHAIR_s / CHAIR_i for every matched backbone/GROUND caption run from the SAVED captions
with the frozen scorer (ground/eval/chair.py: extract_coco_objects + chair_scores, COCO val2014 synonym table), verify
IDs/pairing, means ± sample SD (ddof=1), reconstruct the 500-image transition counts per seed and check their
marginals against that seed's CHAIR_s. Writes chair_audit/chair_audit.json and chair_audit/chair_audit.md.
Nothing is regenerated; no evaluator setting is changed.
  python chair_audit/chair_audit.py
"""
import glob, hashlib, json, os, statistics as st, sys
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.chair import chair_scores, extract_coco_objects
R = Path(os.environ["GROUND_RESULTS"]); OUT = Path(os.environ["GROUND_ROOT"]) / "chair_audit"
PAIRS = {"backbone": ("E03", "qwen2_5_vl_7b"),
         "ground_gx23 (legacy summed conflict, v4.2.5; the runs the V-N1 diagnostic used)": ("E19", "ground_gx23"),
         "ground_gx23c (Eq. 7 conflict, gamma_O=1, v4.2.6)": ("E54", "ground_gx23c"),
         "ground_gx23c8 (Eq. 7 conflict, gamma_O=8 DEV-selected; deployed v4.2.6/4.2.7)": ("E54", "ground_gx23c8")}
SEEDS = [0, 1, 2, 3, 4]

def load_run(exp, method, seed):
    d = R / exp / f"{exp}_{method}_captions_n500_s{seed}"
    if not (d / "predictions.jsonl").exists(): return None
    rows = [json.loads(l) for l in open(d / "predictions.jsonl")]
    m = json.load(open(d / "metrics.json")); man = m["manifest"]
    return {"dir": str(d), "rows": rows, "stored": m["metrics"], "manifest": {k: man.get(k) for k in ("run_id", "model", "model_source", "seed", "n", "max_new_tokens", "prompt", "started", "git", "split")},
            "sha_predictions": hashlib.sha256((d / "predictions.jsonl").read_bytes()).hexdigest()[:16]}

def score(rows):
    caps = [r["caption"] for r in rows]; golds = [set(r["gold_objects"]) for r in rows]
    return chair_scores(caps, golds)

audit = {"scorer": "ground/eval/chair.py::chair_scores (frozen; extract_coco_objects COCO synonym table; gold = instances_val2014 objects saved with each prediction)", "runs": {}, "per_seed": {}, "summary": {}, "transitions": {}, "provenance_search_24_4": {}}
runs = {name: {s: load_run(e, m, s) for s in SEEDS} for name, (e, m) in PAIRS.items()}
for name, by in runs.items():
    audit["runs"][name] = {}
    for s, r in by.items():
        if r is None: audit["runs"][name][s] = None; continue
        ids = [x["image_id"] for x in r["rows"]]
        sc = score(r["rows"])
        audit["runs"][name][s] = {"dir": r["dir"], "n": len(ids), "unique_ids": len(set(ids)), "duplicate_ids": len(ids) - len(set(ids)),
                                  "recomputed": sc, "stored": {k: r["stored"].get(k) for k in ("chair_s", "chair_i", "objects_per_caption", "n")},
                                  "stored_matches_recomputed": abs(sc["chair_s"] - r["stored"]["chair_s"]) < 1e-9 and abs(sc["chair_i"] - r["stored"]["chair_i"]) < 1e-9,
                                  "manifest": r["manifest"], "sha_predictions": r["sha_predictions"]}
# pairing: identical image ids across the backbone and each GROUND run per seed
bb = runs["backbone"]
for name, by in runs.items():
    if name == "backbone": continue
    audit["per_seed"][name] = {}
    for s in SEEDS:
        a, b = bb[s], by[s]
        if a is None or b is None: audit["per_seed"][name][s] = None; continue
        ia = [x["image_id"] for x in a["rows"]]; ib = [x["image_id"] for x in b["rows"]]
        same_ids = ia == ib; same_gold = all(set(x["gold_objects"]) == set(y["gold_objects"]) for x, y in zip(a["rows"], b["rows"]))
        A = {x["image_id"]: x for x in a["rows"]}; B = {x["image_id"]: x for x in b["rows"]}
        cnt = {"corrected": 0, "introduced": 0, "both": 0, "neither": 0}
        for i in ia:
            g = set(A[i]["gold_objects"]); hb = bool(extract_coco_objects(A[i]["caption"]) - g); hg = bool(extract_coco_objects(B[i]["caption"]) - g)
            cnt["corrected" if (hb and not hg) else "introduced" if (hg and not hb) else "both" if (hb and hg) else "neither"] += 1
        n = len(ia); bb_s = (cnt["corrected"] + cnt["both"]) / n; gr_s = (cnt["introduced"] + cnt["both"]) / n
        audit["per_seed"][name][s] = {"ids_identical_and_same_order": same_ids, "same_ids_as_set": set(ia) == set(ib), "gold_identical": same_gold, "transitions": cnt, "sum": sum(cnt.values()),
                                      "backbone_chair_s_from_marginal": bb_s, "ground_chair_s_from_marginal": gr_s,
                                      "marginals_match_recomputed": abs(bb_s - score(a["rows"])["chair_s"]) < 1e-9 and abs(gr_s - score(b["rows"])["chair_s"]) < 1e-9}
def msd(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v))
for name, by in runs.items():
    vals_s = [score(r["rows"])["chair_s"] * 100 for r in by.values() if r]; vals_i = [score(r["rows"])["chair_i"] * 100 for r in by.values() if r]
    if vals_s: audit["summary"][name] = {"chair_s_mean": msd(vals_s)[0], "chair_s_sd_ddof1": msd(vals_s)[1], "chair_i_mean": msd(vals_i)[0], "chair_i_sd_ddof1": msd(vals_i)[1], "n_seeds": len(vals_s), "per_seed_chair_s": vals_s, "per_seed_chair_i": vals_i}
# provenance of 24.4: any saved caption run (any method, incl. superseded) with CHAIR_s in [23.5, 25.5]?
hits = []
for p in glob.glob(str(R / "*" / "*captions*" / "metrics.json")) + glob.glob(str(R / "*" / "_superseded*" / "*captions*" / "metrics.json")):
    try: m = json.load(open(p))
    except Exception: continue
    cs = m["metrics"].get("chair_s")
    if cs is not None and 0.235 <= cs <= 0.255: hits.append({"run": os.path.relpath(p, R), "model": m["manifest"].get("model"), "seed": m["manifest"].get("seed"), "chair_s": round(100 * cs, 1)})
audit["provenance_search_24_4"] = {"window": "[23.5, 25.5]", "ground_runs_found": [h for h in hits if "ground" in str(h["model"])], "other_runs_found": hits}
json.dump(audit, open(OUT / "chair_audit.json", "w"), indent=1, default=str)
# markdown
L = ["# CHAIR audit — evidence", "", f"Scorer: {audit['scorer']}", ""]
for name in runs:
    L.append(f"## {name}"); L.append("| seed | n | dup ids | CHAIR_s (recomputed) | CHAIR_i | stored == recomputed | ckpt | max_new_tokens | git |"); L.append("|---|---:|---:|---:|---:|:--:|---|---:|---|")
    for s in SEEDS:
        a = audit["runs"][name][s]
        if a is None: L.append(f"| {s} | — | — | — | — | — | — | — | — |"); continue
        L.append(f"| {s} | {a['n']} | {a['duplicate_ids']} | {100*a['recomputed']['chair_s']:.1f} | {100*a['recomputed']['chair_i']:.1f} | {a['stored_matches_recomputed']} | {a['manifest'].get('model_source')} | {a['manifest'].get('max_new_tokens')} | {(a['manifest'].get('git') or {}).get('sha','')[:7]} |")
    sm = audit["summary"].get(name)
    if sm: L.append(f"\n**mean ± SD (ddof=1), n={sm['n_seeds']}: CHAIR_s {sm['chair_s_mean']:.1f} ± {sm['chair_s_sd_ddof1']:.1f}, CHAIR_i {sm['chair_i_mean']:.1f} ± {sm['chair_i_sd_ddof1']:.1f}**\n")
L.append("## Transitions (backbone → GROUND, per seed; marginals checked against the recomputed CHAIR_s)")
for name, by in audit["per_seed"].items():
    L.append(f"### vs {name}"); L.append("| seed | corrected | introduced | both | neither | sum | ids identical | gold identical | backbone CHAIR_s from marginal | GROUND CHAIR_s from marginal | marginals match |"); L.append("|---|---:|---:|---:|---:|---:|:--:|:--:|---:|---:|:--:|")
    for s in SEEDS:
        t = by[s]
        if t is None: continue
        c = t["transitions"]; L.append(f"| {s} | {c['corrected']} | {c['introduced']} | {c['both']} | {c['neither']} | {t['sum']} | {t['ids_identical_and_same_order']} | {t['gold_identical']} | {100*t['backbone_chair_s_from_marginal']:.1f} | {100*t['ground_chair_s_from_marginal']:.1f} | {t['marginals_match_recomputed']} |")
L.append(f"\n## Provenance search for 24.4\n\nGROUND caption runs with CHAIR_s in {audit['provenance_search_24_4']['window']}: {audit['provenance_search_24_4']['ground_runs_found'] or 'NONE'}\n\nOther methods in that window: {[(h['model'], h['seed'], h['chair_s']) for h in audit['provenance_search_24_4']['other_runs_found']]}")
(OUT / "chair_audit.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
