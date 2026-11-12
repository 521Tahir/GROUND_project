"""G08 — does the existence-claim branch activate on caption prompts? Runs the caption prompt of ground.eval.captions on
N COCO images and N presence-dev yes/no questions through the deployed model and reports the claim-branch counters
(generations, yes/no prompts, parsed existence claims, fusion processor attached, fusion fired) for each prompt family.
  python scripts/diag/claim_branch_activation.py --ckpt gx23_s0 --n 50 --out $GROUND_RESULTS/G08/claim_branch_activation_gx23s
"""
import argparse, hashlib, io, json, os, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.eval.datasets import load_benchmark
from ground.eval.chair import load_chair_annotations
from ground.eval.harness import git_state
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=50); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0")
args = ap.parse_args(); t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + args.ckpt, device=args.device); gm = model.gm
DATA = Path(os.environ["GROUND_DATA"]); from ground.eval.captions import PROMPT as CAP_PROMPT
ann = load_chair_annotations(DATA / "coco", n=args.n, seed=0); zf = zipfile.ZipFile(DATA / "coco" / "val2014.zip")
res = {}
gm.reset_claim_stats()
for a in ann:
    img = Image.open(io.BytesIO(zf.read(f"val2014/{a['file_name']}"))).convert("RGB"); model.generate(img, CAP_PROMPT, max_new_tokens=16)
res["captions"] = dict(gm.claim_stats, prompt=CAP_PROMPT)
gm.reset_claim_stats()
for r in load_benchmark("presence_dev", n=args.n, seed=0):
    model.generate(r["image"], r["prompt"], max_new_tokens=4)
res["presence_dev_yesno"] = dict(gm.claim_stats)
gm.reset_claim_stats()
for r in load_benchmark("gqa_dev", n=args.n, seed=0):
    model.generate(r["image"], r["prompt"], max_new_tokens=8)
res["gqa_dev"] = dict(gm.claim_stats)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "G08", "model": args.ckpt, "benchmark": "claim_branch_activation", "n": args.n, "seed": 0, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0, "env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}
js = json.dumps({"manifest": man, "metrics": res}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(res, indent=1))
