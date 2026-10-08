"""P4 — does any deployed output depend on the hyperbolic factor? Fixed weights; GROUND_GEOM_ABLATE applied at load.
Runs presence_dev (dev-pool rows, n=300, seed 0; config A fusion) and 60 DEV captions (config B) and records answers,
fused P(yes), captions and the AGCA bias statistics (raw and standardised) per layer. One ablation per process;
compare against the 'none' run of the same script (identity rates vs the P1 nondeterminism floor)."""
import argparse, json, os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import *
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="gx23_s0"); ap.add_argument("--ablate", default="none"); ap.add_argument("--n-presence", type=int, default=300); ap.add_argument("--n-caps", type=int, default=60); ap.add_argument("--part", default="presence", choices=["presence", "captions"])
a = ap.parse_args(); t0 = time.time()   # one model per process: a second load on a shared 48 GB card OOMs
if a.ablate != "none": os.environ["GROUND_GEOM_ABLATE"] = a.ablate
os.environ["GROUND_GROUNDING_DIR"] = str(OUT / "splits" / "grounding_dev")          # dev-pool presence rows only
os.environ["GROUND_AGCA_CAPTURE"] = "1"
from ground.eval.datasets import load_benchmark
from ground.eval.answers import parse_yes_no
from ground.eval.captions import PROMPT
rows = []; bias_stats = []; acc = None; caps = []
if a.part == "presence":
  # ---- config A claims
  os.environ.pop("GROUND_SCRD", None)  ; os.environ["GROUND_FUSION"] = "0.7005,0.8221,1.1399"; os.environ["GROUND_CLAIM_MODE"] = "entity_strict"
  model = load_ground(a.ckpt); gm = model.gm
  recs = load_benchmark("presence_dev", n=a.n_presence, seed=0)
  rows = []; bias_stats = []
  for r in recs:
      for k in ("claim_p", "claim_m", "claim_evidence", "agca_bias"): gm._ctx.pop(k, None)
      torch.manual_seed(0); ans = model.generate(r["image"], r["prompt"], max_new_tokens=4)
      bl = gm._ctx.get("agca_bias", [])
      if bl: 
          b = bl[0]; nz = b[b != 0]; bias_stats.append({"n_nonzero": int(nz.numel()), "abs_mean": float(nz.abs().mean()) if nz.numel() else 0.0, "abs_max": float(nz.abs().max()) if nz.numel() else 0.0})
      rows.append({"id": r["id"], "gold": r["gold"], "answer": ans, "yes": parse_yes_no(ans), "p_yes_fused": gm._ctx.get("claim_p"), "m_prefusion": gm._ctx.get("claim_m"), "evidence": gm._ctx.get("claim_evidence")})
  acc = sum(1 for x in rows if x["yes"] is not None and x["yes"] == x["gold"]) / len(rows)
  print(f"presence done acc={acc:.4f} {time.time()-t0:.0f}s", flush=True)
# ---- config B captions (separate process)
if a.part == "captions":
  os.environ["GROUND_SCRD"] = "0.3,2,8"; os.environ["GROUND_FUSION"] = "0.535,0.875,0.077"; os.environ.pop("GROUND_CLAIM_MODE", None)
  model = load_ground(a.ckpt); gm = model.gm; imgs = DevImages(); ids = splits()["pilot_captions_120"][:a.n_caps]
  for i in ids:
    gm._ctx.pop("agca_bias", None); torch.manual_seed(0)
    cap = model.generate(imgs(i), PROMPT, max_new_tokens=160); bl = gm._ctx.get("agca_bias", [])
    caps.append({"image_id": i, "caption": cap, "agca_nonzero_first_pass": int((bl[0] != 0).sum()) if bl else 0})
m = {"ablate": a.ablate, "part": a.part, "presence_n": len(rows), "presence_acc_DEV": acc, "agca_bias_first_pass": {"mean_abs": float(np.mean([s["abs_mean"] for s in bias_stats])) if bias_stats else None, "max_abs": float(np.max([s["abs_max"] for s in bias_stats])) if bias_stats else None, "n_with_bias": len(bias_stats)},
     "caption_n": len(caps), "wall_s": time.time() - t0, "DEV_ONLY": True}
print(json.dumps(m, indent=1))
write_result("P4_geometry_dependency", f"{a.ckpt}_{a.ablate}_{a.part}", m, extra={"ckpt": a.ckpt}, rows=rows + [{"caption_row": True, **c} for c in caps])
