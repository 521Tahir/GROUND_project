"""E40 — image-level overlap audit (reviewer §9): the Stage-2 instruction mixture (5 deployed seeds)
vs every evaluation benchmark image set, by perceptual hash (dHash 64-bit on the decoded image;
exact match and Hamming distance ≤ 4). Source images are compared by CONTENT, not by id, because
COCO-2017 (A-OKVQA train) re-splits COCO-2014 (POPE / CHAIR / OK-VQA) and GQA/VG images recur
across datasets. Output: per (train source × eval benchmark) overlap counts and the list of
overlapping eval image ids, so affected evaluation examples can be reported / excluded.
"""
import hashlib, io, json, os, sys, time, zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"]); t0 = time.time()

def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR); a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten(); return int("".join("1" if b else "0" for b in bits), 2)
def ham(a, b): return bin(a ^ b).count("1")

train = defaultdict(dict)                       # source -> {hash: count}
from ground.data.train_mix import load_train_mixture
for seed in range(5):
    for s in load_train_mixture(3000, seed=seed):
        try: h = dhash(s["image"])
        except Exception: continue
        train[s["dataset"]][h] = train[s["dataset"]].get(h, 0) + 1
    print(f"seed {seed} hashed ({time.time()-t0:.0f}s)", flush=True)
train_all = {}
for src, hs in train.items():
    for h in hs: train_all.setdefault(h, set()).add(src)

from ground.eval.datasets import load_benchmark
from ground.eval.chair import load_chair_annotations
evals = {}
zf = zipfile.ZipFile(D / "coco" / "val2014.zip")
for bench, n in (("pope", 1000), ("gqa", 1000), ("scienceqa", 1000), ("mmmu", 1000), ("aokvqa", 1000), ("okvqa", 1000), ("muslr", 1000)):
    hs = {}
    for seed in range(5):
        for r in load_benchmark(bench, n, seed):
            try: hs[r["id"]] = dhash(r["image"])
            except Exception: pass
    evals[bench] = hs; print(f"{bench}: {len(hs)} images ({time.time()-t0:.0f}s)", flush=True)
hs = {}
for seed in range(5):
    for a in load_chair_annotations(D / "coco", n=500, seed=seed):
        hs[str(a["image_id"])] = dhash(Image.open(io.BytesIO(zf.read(f"val2014/{a['file_name']}"))))
evals["captions_coco_val2014"] = hs
amb = json.load(open(D / "amber" / "repo" / "data" / "query" / "query_discriminative.json"))
hs = {}
for q in {q["image"]: q for q in amb}.values():
    p = D / "amber" / "images" / q["image"]
    if p.exists(): hs[q["image"]] = dhash(Image.open(p))
evals["amber"] = hs
train_list = sorted(train_all); train_hashes = np.array(train_list, dtype=np.uint64)
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def popcount(x): return POP[x.view(np.uint8).reshape(-1, 8)].sum(1)
report = {"train_sources": {k: len(v) for k, v in train.items()}, "overlap": {}}
for bench, hs in evals.items():
    exact = {i: sorted(train_all[h]) for i, h in hs.items() if h in train_all}
    near = {}
    for i, h in hs.items():
        if i in exact or not len(train_hashes): continue
        d = popcount(train_hashes ^ np.uint64(h)); j = int(d.argmin())
        if d[j] <= 4: near[i] = sorted(train_all[train_list[j]])
    report["overlap"][bench] = {"n_eval_images": len(hs), "exact": len(exact), "near_le4": len(near),
                                "exact_by_source": dict(sorted(((s, sum(1 for v in exact.values() if s in v)) for s in train), key=lambda x: -x[1])),
                                "exact_ids": sorted(exact)[:2000], "near_ids": sorted(near)[:2000]}
    print(bench, len(hs), "exact", len(exact), "near", len(near), flush=True)
out = R / "E40" / "E40_image_overlap_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E40", "model": "analysis_image_overlap", "benchmark": "overlap", "seed": 0, "n": int(sum(len(h) for h in evals.values())),
       "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": report}, indent=1)
(out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print("→", out, f"{time.time()-t0:.0f}s")
