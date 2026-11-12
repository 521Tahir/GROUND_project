"""E43b — FLOPs per generated token and per prefill, backbone vs GROUND-X (deployed config A), counted with
torch.utils.flop_counter.FlopCounterMode on the same 20-image COCO probe as E11 (batch 1). Run with GROUND_ATTN_IMPL=eager: the sdpa counter asserts on grouped-query shapes. FLOPs are analytic
(matmul/attention operator counts), so one pass is exact; no repeats needed.
  python scripts/analysis/e43_flops.py --ckpt $GROUND_CKPT/gx23_s0 --n 10
"""
import argparse, hashlib, io, json, os, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.chair import load_chair_annotations
from ground.eval.harness import git_state
from torch.utils.flop_counter import FlopCounterMode
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=10); ap.add_argument("--new", type=int, default=64); ap.add_argument("--tag", default=""); ap.add_argument("--skip-backbone", action="store_true"); args = ap.parse_args()
DATA = Path(os.environ["GROUND_DATA"]); R = Path(os.environ["GROUND_RESULTS"]); PROMPT = "Please describe this image in detail."; t0 = time.time()
ann = load_chair_annotations(DATA / "coco", n=args.n, seed=0); zf = zipfile.ZipFile(DATA / "coco" / "val2014.zip")
imgs = [Image.open(io.BytesIO(zf.read(f"val2014/{a['file_name']}"))).convert("RGB") for a in ann]

def measure(model, tag):
    tok = model.tok if hasattr(model, "tok") else model.processor.tokenizer
    pre, dec, ntok = [], [], []
    model.generate(imgs[0], PROMPT, max_new_tokens=2)   # warm-up
    for img in imgs:
        fc = FlopCounterMode(display=False)
        with fc: model.generate(img, PROMPT, max_new_tokens=1)
        f1 = fc.get_total_flops()
        fc = FlopCounterMode(display=False)
        with fc: out = model.generate(img, PROMPT, max_new_tokens=args.new)
        fN = fc.get_total_flops(); n = len(tok.encode(out)) if isinstance(out, str) else args.new
        n = max(n, 1); pre.append(f1); dec.append((fN - f1) / max(n - 1, 1) if n > 1 else 0.0); ntok.append(n)
    m = {"prefill_gflops_mean": sum(pre) / len(pre) / 1e9, "decode_gflops_per_token_mean": sum(dec) / len(dec) / 1e9, "tokens_mean": sum(ntok) / len(ntok), "n_images": len(imgs), "max_new_tokens": args.new}
    print(tag, json.dumps(m)); return m

from ground.models.wrapper import VLM
if args.skip_backbone:   # attribution runs reuse the backbone numbers of the main run
    m_bb = json.load(open(R / "E43" / f"E43_flops_n{args.n}_s0" / "metrics.json"))["metrics"]["backbone"]
else:
    bb = VLM("qwen2_5_vl_7b", device="cuda:0"); m_bb = measure(bb, "backbone"); del bb; torch.cuda.empty_cache()
from ground.models.ground_vlm import GroundEval
g = GroundEval(args.ckpt, device="cuda:0"); m_g = measure(g, "ground")
metrics = {"backbone": m_bb, "ground_gx23": m_g, "tag": args.tag, "eval_disable": os.environ.get("GROUND_EVAL_DISABLE", ""),
           "overhead_prefill_pct": 100 * (m_g["prefill_gflops_mean"] / m_bb["prefill_gflops_mean"] - 1),
           "overhead_decode_pct": 100 * (m_g["decode_gflops_per_token_mean"] / m_bb["decode_gflops_per_token_mean"] - 1),
           "env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}, "note": "FlopCounterMode operator counts (matmul + sdpa), batch 1, same COCO probe as E11; prefill = 1-token generation; decode = (N-token − 1-token) / (N−1)"}
out = R / "E43" / (f"E43_flops_{args.tag}_n{args.n}_s0" if args.tag else f"E43_flops_n{args.n}_s0"); out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E43", "model": "analysis_flops", "benchmark": "cost", "seed": 0, "n": args.n, "ckpt": args.ckpt, "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": metrics}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps({k: v for k, v in metrics.items() if k != "env"}, indent=1))
