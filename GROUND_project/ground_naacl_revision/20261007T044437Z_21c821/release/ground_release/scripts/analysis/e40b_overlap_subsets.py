"""E40b — does the image overlap found by E40 drive any result? For every benchmark with overlap,
GROUND-X v2.3 and the backbone are rescored (frozen scorer) on the OVERLAPPING images (image also
in the Stage-2 mixture of some seed) and on the CLEAN images, matched seeds; Δ on each subset with
an example-level paired bootstrap (B=10,000). Captions: CHAIR-style object precision per image."""
import glob, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval import answers as A
from ground.eval.harness import score_records, git_state
from ground.eval.datasets import load_benchmark
from ground.eval.chair import extract_coco_objects
R = Path(os.environ["GROUND_RESULTS"]); t0 = time.time(); rng = np.random.default_rng(0); B = 10000
ov = json.load(open(R / "E40" / "E40_image_overlap_s0" / "metrics.json"))["metrics"]["overlap"]
G, BB = "ground_gx23", "qwen2_5_vl_7b"
def preds(method, bench_glob):
    out = {}
    for p in glob.glob(str(R / "E*" / f"*_{method}_{bench_glob}_*" / "predictions.jsonl")):
        if any(t in p for t in ("_superseded", "SMOKE", "DIAG", "_dev")) or not (Path(p).parent / "metrics.json").exists(): continue
        man = json.load(open(Path(p).parent / "metrics.json"))["manifest"]
        if man["model"] != method or man["seed"] in out: continue
        out[man["seed"]] = [json.loads(l) for l in open(p)]
    return out
def boot(d):
    d = np.asarray(d, dtype=float)
    if len(d) == 0: return {"n": 0}
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return {"n": int(len(d)), "delta": float(d.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))}
report = {}
for bench, n in (("pope", 1000), ("okvqa", 1000), ("scienceqa", 1000), ("muslr", 1000), ("aokvqa", 1000), ("gqa", 1000)):
    ex = set(ov[bench]["exact_ids"]); gp, bp = preds(G, f"{bench}_n*"), preds(BB, f"{bench}_n*")
    dov, dcl, gov, gcl, bov, bcl = [], [], [], [], [], []
    for s in sorted(set(gp) & set(bp)):
        recs = {r["id"]: r for r in load_benchmark(bench, n, s)}; g = {r["id"]: r["prediction"] for r in gp[s]}; b = {r["id"]: r["prediction"] for r in bp[s]}
        ids = [i for i in g if i in b and i in recs]
        _, pg = score_records([recs[i] for i in ids], [g[i] for i in ids]); _, pb = score_records([recs[i] for i in ids], [b[i] for i in ids])
        for i, a, c in zip(ids, pg, pb):
            (dov if i in ex else dcl).append(a - c); (gov if i in ex else gcl).append(a); (bov if i in ex else bcl).append(c)
    report[bench] = {"overlap": {**boot(dov), "ground_acc": float(np.mean(gov)) if gov else None, "backbone_acc": float(np.mean(bov)) if bov else None},
                     "clean": {**boot(dcl), "ground_acc": float(np.mean(gcl)) if gcl else None, "backbone_acc": float(np.mean(bcl)) if bcl else None}}
    print(bench, json.dumps(report[bench]), flush=True)
# captions: per-image object precision (1 − CHAIR_i per image) and hallucinated-sentence indicator
ex = set(ov["captions_coco_val2014"]["exact_ids"]); gp, bp = preds(G, "captions_n500"), preds(BB, "captions_n500")
dov, dcl = [], []
for s in sorted(set(gp) & set(bp)):
    g = {str(r["image_id"]): r for r in gp[s]}; b = {str(r["image_id"]): r for r in bp[s]}
    for i in g:
        if i not in b: continue
        gold = set(g[i]["gold_objects"]); og, ob = extract_coco_objects(g[i]["caption"]), extract_coco_objects(b[i]["caption"])
        hg, hb = float(bool(og - gold)), float(bool(ob - gold))          # CHAIR_s per image
        (dov if i in ex else dcl).append(hb - hg)                          # positive = GROUND hallucinates less
report["captions_chair_s"] = {"overlap": boot(dov), "clean": boot(dcl), "note": "Δ = backbone CHAIR_s − GROUND CHAIR_s per image (positive favours GROUND)"}
print("captions", json.dumps(report["captions_chair_s"]))
out = R / "E40" / "E40b_overlap_subsets_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E40", "model": "analysis_overlap_subsets", "benchmark": "overlap", "seed": 0, "n": B, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": report}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print("→", out)
