"""Paired image-level bootstrap (B=2000, seed 0) for VNB1 arms; checks the registered C2 criteria."""
import json, random, sys
sys.path.insert(0, "/home/tahirahmad/GROUND_project")
from ground.eval.chair import extract_coco_objects
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/runs/B1_verify_repair"
recs = json.load(open(O + "/records.json")); golds = [set(r["gold"]) for r in recs]
def per_img(caps):
    out = []
    for c, g in zip(caps, golds):
        o = extract_coco_objects(c); out.append((len(o & g), len(o - g), len(g - o), int(bool(o - g)), len(o)))
    return out
def agg(rows):
    tp = sum(r[0] for r in rows); fp = sum(r[1] for r in rows); fn = sum(r[2] for r in rows); no = sum(r[4] for r in rows)
    return {"chair_s": 100 * sum(r[3] for r in rows) / len(rows), "chair_i": 100 * fp / max(no, 1), "recall": 100 * tp / max(tp + fn, 1)}
verdict = {}
for cut in json.load(open(O + "/metrics.json")):
    if cut in ("n", "wall_s", "DEV_ONLY"): continue
    arms = json.load(open(f"{O}/captions_cut{cut}.json")); P = {a: per_img(c) for a, c in arms.items()}; rng = random.Random(0); n = len(recs)
    comps = {"repair_real - delete": ("repair_real", "delete"), "repair_real - repair_shuffled": ("repair_real", "repair_shuffled"), "delete - base": ("delete", "base")}
    res = {}
    for name, (a, b) in comps.items():
        d = {k: [] for k in ("chair_s", "chair_i", "recall")}
        for _ in range(2000):
            s = [rng.randrange(n) for _ in range(n)]; A = agg([P[a][i] for i in s]); B = agg([P[b][i] for i in s])
            for k in d: d[k].append(A[k] - B[k])
        pa, pb = agg(P[a]), agg(P[b])
        res[name] = {k: {"delta": round(pa[k] - pb[k], 2), "ci95": [round(sorted(d[k])[50], 2), round(sorted(d[k])[1949], 2)]} for k in d}
    c1 = res["repair_real - delete"]["chair_i"]["delta"] <= 0.5; c2 = res["repair_real - delete"]["recall"]["delta"] >= 0.5 and res["repair_real - delete"]["recall"]["ci95"][0] > 0
    c3 = res["repair_real - repair_shuffled"]["recall"]["delta"] > 0
    res["criteria"] = {"chair_i_not_worse_by_0.5": c1, "recall_gain_0.5_ci_excl_0": c2, "real_beats_shuffled_recall": c3, "ACCEPT": c1 and c2 and c3}
    verdict[cut] = res
    print(f"cutoff {cut}:"); [print(f"  {k}: {v}") for k, v in res.items()]
json.dump(verdict, open(O + "/stats.json", "w"), indent=1)
