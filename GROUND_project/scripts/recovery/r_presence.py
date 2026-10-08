"""Binary-claim evaluation on split-restricted presence rows (dev or conf pool): accuracy/precision/recall/F1/yes-rate overall
and for adversarial rows when the adv file is used; records fused P(yes), LM margin and the conflict activation per question."""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import *
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="gx23_s0"); ap.add_argument("--pool", default="dev", choices=["dev", "conf"]); ap.add_argument("--bench", default="presence_dev", choices=["presence_dev", "presence_dev_adv"])
ap.add_argument("--n", type=int, default=600); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--variant", required=True); ap.add_argument("--exp", default="R1_presence"); ap.add_argument("--backbone", action="store_true"); a = ap.parse_args(); t0 = time.time()
os.environ["GROUND_GROUNDING_DIR"] = str(OUT / "splits" / f"grounding_{a.pool}")
from ground.eval.datasets import load_benchmark
from ground.eval.answers import parse_yes_no
from scripts.recovery.r_stats import binary_metrics
model = load_backbone() if a.backbone else load_ground(a.ckpt); gm = None if a.backbone else model.gm
recs = load_benchmark(a.bench, n=a.n, seed=a.seed); rows = []
for r in recs:
    if gm is not None:
        for k in ("claim_p", "claim_m", "claim_evidence", "claim_detail"): gm._ctx.pop(k, None)
    torch.manual_seed(0); ans = model.generate(r["image"], r["prompt"], max_new_tokens=4); cd = (gm._ctx.get("claim_detail") or {}) if gm is not None else {}
    rows.append({"id": r["id"], "image_id": int(r["id"].split("/")[1]), "gold": bool(r["gold"]), "answer": ans, "yes": parse_yes_no(ans), "p_yes_fused": gm._ctx.get("claim_p") if gm else None, "m_prefusion": gm._ctx.get("claim_m") if gm else None,
                 "raw_conflict": cd.get("raw_conflict"), "e_hat": cd.get("e_hat"), "entity_id": cd.get("entity_id")})
m = {**binary_metrics(rows), "n": len(rows), "n_images": len({r["image_id"] for r in rows}), "bench": a.bench, "pool": a.pool, "conflict_active_frac": sum(1 for r in rows if (r["raw_conflict"] or 0) > 0) / len(rows), "wall_s": time.time() - t0, "DEV_ONLY": a.pool == "dev", "CONF_POOL": a.pool == "conf"}
print(json.dumps(m, indent=1)); write_result(a.exp, a.variant, m, extra={"ckpt": "qwen2_5_vl_7b" if a.backbone else a.ckpt, "seed": a.seed}, rows=rows)
