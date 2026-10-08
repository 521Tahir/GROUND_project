"""ALL_BASELINE_DELTAS.csv / FINAL_COMPARISON.csv builder. Input spec JSON:
{"metric_family":"captions"|"binary", "target":{"label":..,"runs":[pred.jsonl,...]}, "baselines":[{"label":..,"runs":[...],"matching":"same images/harness/seeds"|"approximate port"...}]}
Paired, image-clustered bootstrap per (target seed, baseline seed) pair with matching seed index; reports mean delta over seed pairs,
pooled CI (all pairs' resamples), win/tie/loss by CI (tie = CI contains 0). F1 recomputed within resamples. Never mixes identities."""
import argparse, csv, json, os, sys, random, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
from scripts.recovery.r_stats import caption_metrics, binary_metrics
_pm = OUT / "splits" / "pope_index_map.json"; POPE_MAP = json.load(open(_pm)) if _pm.exists() else {}
def load_rows(path, fam):
    by = {}
    for l in open(path):
        r = json.loads(l)
        if fam == "captions": iid = r.get("image_id"); row = {"caption": r.get("caption", ""), "gold_objects": r.get("gold_objects", [])}
        else:
            rid = str(r.get("id", "")); iid = r.get("image_id") or (r.get("meta") or {}).get("image_id") or r.get("image_source")
            sub = r.get("split_tag") or r.get("subset")
            if iid is None and rid.startswith("pope/"):
                mp = POPE_MAP.get(rid.split("/")[1]); iid = mp["image_source"] if mp else rid; sub = sub or (mp["category"] if mp else None)
            if iid is None: iid = rid
            g = r.get("gold"); y = r.get("yes", r.get("pred_yes"))
            if isinstance(g, str): g = g.strip().lower() == "yes"
            if y is None and (r.get("prediction") is not None or r.get("pred") is not None):
                from ground.eval.answers import parse_yes_no
                y = parse_yes_no(str(r.get("prediction", r.get("pred"))))
            row = {"gold": bool(g), "yes": y, "subset": sub}
        by.setdefault(iid, []).append(row)
    return by
def boot(a, b, fn, B=1000, seed=0):
    imgs = sorted(set(a) & set(b)); rng = random.Random(seed); A = fn([r for i in imgs for r in a[i]]); Bm = fn([r for i in imgs for r in b[i]]); d = {k: [] for k in A}
    for _ in range(B):
        s = [imgs[rng.randrange(len(imgs))] for _ in imgs]; ma = fn([r for i in s for r in a[i]]); mb = fn([r for i in s for r in b[i]])
        for k in A: d[k].append(mb[k] - ma[k])
    return {k: {"delta": Bm[k] - A[k], "res": d[k], "a": A[k], "b": Bm[k], "n_images": len(imgs)} for k in A}
ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--out", default=str(OUT / "ALL_BASELINE_DELTAS.csv")); ap.add_argument("--B", type=int, default=1000); a = ap.parse_args()
spec = json.load(open(a.spec)); fam = spec["metric_family"]; fn = caption_metrics if fam == "captions" else binary_metrics
lower_better = {"chair_s", "chair_i"}
T = [load_rows(p, fam) for p in spec["target"]["runs"]]; out = []
for bl in spec["baselines"]:
    Bs = [load_rows(p, fam) for p in bl["runs"]]; pairs = list(zip(T, Bs)) if len(T) == len(Bs) else [(t, Bs[0]) for t in T]
    acc = {}
    for i, (t, b) in enumerate(pairs):
        r = boot(b, t, fn, B=a.B, seed=i)      # delta = target - baseline
        for k, v in r.items(): acc.setdefault(k, {"deltas": [], "res": [], "n": v["n_images"], "a": [], "b": []}); acc[k]["deltas"].append(v["delta"]); acc[k]["res"] += v["res"]; acc[k]["a"].append(v["a"]); acc[k]["b"].append(v["b"])
    for k, v in acc.items():
        res = sorted(v["res"]); lo, hi = res[int(0.025 * len(res))], res[int(0.975 * len(res)) - 1]; md = st.mean(v["deltas"])
        better = (md < 0) if k in lower_better else (md > 0); sig = not (lo <= 0 <= hi)
        out.append({"family": fam, "metric": k, "target": spec["target"]["label"], "baseline": bl["label"], "matching": bl.get("matching", ""), "baseline_mean": round(st.mean(v["a"]) * 100, 2), "target_mean": round(st.mean(v["b"]) * 100, 2), "delta_pp": round(md * 100, 2),
                    "ci95_pp": f"[{lo*100:+.2f},{hi*100:+.2f}]", "n_seed_pairs": len(pairs), "n_images": v["n"], "outcome": ("WIN" if (better and sig) else "LOSS" if ((not better) and sig) else "TIE"), "effect_size_d": round(md / (st.pstdev(res) + 1e-12), 3)})
with open(a.out, "a" if os.path.exists(a.out) and spec.get("append") else "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); 
    if f.tell() == 0: w.writeheader()
    w.writerows(out)
for r in out: print(r["metric"], r["baseline"], r["delta_pp"], r["ci95_pp"], r["outcome"])
