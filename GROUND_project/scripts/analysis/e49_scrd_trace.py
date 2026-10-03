"""E49 — decoder probability shift under S-CRD (advisor §6). Generates captions for DEV COCO-train
images under config B with GROUND_SCRD_TRACE=1, so every span penalty records the candidate token,
its concept, p_before / p_after, the penalty and the evidence / conflict that produced it. Also keeps
the final caption, the image id and the gold objects (so each example can be checked against the
annotation). Output: trace.jsonl + metrics (penalised events per caption, mean Δp, share of
penalised concepts absent from the gold objects)."""
import argparse, hashlib, io, json, os, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.eval.chair import load_chair_annotations, COCO_SYNONYMS
from ground.eval.harness import git_state
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="ground_gx23"); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args(); t0 = time.time()
assert os.environ.get("GROUND_SCRD_TRACE") == "1"
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"])
model = GroundEval(a.ckpt, device=a.device); gm = model.gm; names = gm.tbox.concepts
ann = load_chair_annotations(D / "coco", n=a.n, seed=a.seed, split="dev"); zimg = zipfile.ZipFile(D / "coco" / "train2014.zip")
name2coco = {}
for obj, syns in COCO_SYNONYMS.items():
    for w in [obj] + list(syns): name2coco.setdefault(w, obj)
from PIL import Image
out = R / "E49" / f"E49_{a.name}_scrd_trace_n{len(ann)}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
n_ev = 0; dps = []; absent = 0; checkable = 0
n_raw = bad_raw = 0
with open(out / "trace.jsonl", "w") as f:
    for i, r in enumerate(ann):
        img = Image.open(io.BytesIO(zimg.read(f"train2014/{r['file_name']}"))).convert("RGB")
        gm._ctx.pop("scrd_trace", None)
        cap = model.generate(img, "Describe this image in detail.", max_new_tokens=160)
        tr = gm._ctx.get("scrd_trace", [])
        for e in tr:
            e["token_str"] = model.tok.decode([e["tok"]]); e["concept_name"] = names[e["concept"]]
            if e.get("conflicting_concept") is not None: e["conflicting_concept_name"] = names[e["conflicting_concept"]]
            rc = e.get("raw_conflict"); n_raw += rc is not None; bad_raw += (rc is not None) and not (0.0 <= rc <= 1.0)
            coco = name2coco.get(names[e["concept"]])
            if coco is not None: checkable += 1; absent += coco not in set(r["gold_objects"]); e["coco_object"] = coco; e["in_gold"] = coco in set(r["gold_objects"])
            dps.append(e["p_before"] - e["p_after"])
        n_ev += len(tr)
        f.write(json.dumps({"image_id": r["image_id"], "file_name": r["file_name"], "gold_objects": sorted(r["gold_objects"]), "caption": cap, "events": tr}) + "\n")
        if (i + 1) % 10 == 0: print(f"  {i+1}/{len(ann)} events={n_ev} ({time.time()-t0:.0f}s)", flush=True)
m = {"n_images": len(ann), "n_penalty_events": n_ev, "events_per_caption": n_ev / max(len(ann), 1), "mean_prob_drop": float(np.mean(dps)) if dps else 0.0,
     "median_prob_drop": float(np.median(dps)) if dps else 0.0, "coco_checkable_events": checkable, "frac_penalised_concept_absent_from_gold": absent / max(checkable, 1),
     "raw_conflict_records": n_raw, "raw_conflict_out_of_range": bad_raw, "conflict_reduce": os.environ.get("GROUND_CONFLICT_REDUCE", "max"), "methodology": "v4.2.6"}
man = {"run_id": out.name, "exp": "E49", "model": a.name, "model_source": a.ckpt, "benchmark": "scrd_trace", "n": len(ann), "seed": a.seed, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0, "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}
js = json.dumps({"manifest": man, "metrics": m}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(m, indent=1)); print("→", out)
