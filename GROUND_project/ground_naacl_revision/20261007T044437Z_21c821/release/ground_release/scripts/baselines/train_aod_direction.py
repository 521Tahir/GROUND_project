"""E38 — train the ASD/AOD hallucination direction on DEV (never test), with the official
AODDisentangler code (third_party/AOD) and its defaults: layer 24, epochs 5, batch 256, lr 1e-3,
grl_lambda 1.0, probe hidden 512, 80/20 split for the reported probe accuracy.

Features: hidden_states[L] at the last prompt position of every DEV yes/no question
(presence_dev + presence_dev_adv, the GROUND harness prompt); label = the base model's greedy
yes/no answer at that position is correct (their "consistency" label).
usage: python scripts/baselines/train_aod_direction.py [--layer 24] [--out $GROUND_CKPT/aod_direction_L24]
"""
import argparse, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
sys.path.insert(0, str(Path(os.environ["GROUND_CEPH"]) / "third_party" / "AOD" / "src"))
from ground.models.wrapper import VLM
from ground.eval.datasets import load_benchmark
from ground.eval.harness import git_state
from aod.core.aod import AODDisentangler, AODCheckpoint, save_checkpoint   # official code

ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=24); ap.add_argument("--n", type=int, default=600)
ap.add_argument("--out", default=str(Path(os.environ["GROUND_CKPT"]) / "aod_direction_L24")); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--grl-lambda", type=float, default=1.0); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); t0 = time.time(); torch.manual_seed(a.seed)
vlm = VLM("qwen2_5_vl_7b", device=a.device); model, tok, proc = vlm.model, vlm.tok, vlm.processor
yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes") if len(tok.encode(w, add_special_tokens=False)) == 1]
no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no") if len(tok.encode(w, add_special_tokens=False)) == 1]
from qwen_vl_utils import process_vision_info
X, Y, rows = [], [], []
for bench in ("presence_dev", "presence_dev_adv"):
    for r in load_benchmark(bench, a.n, 0):
        msgs = [{"role": "user", "content": [{"type": "image", "image": r["image"]}, {"type": "text", "text": r["prompt"]}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); imgs, _ = process_vision_info(msgs)
        inputs = proc(text=[text], images=imgs, return_tensors="pt").to(a.device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True, return_dict=True)
        h = out.hidden_states[a.layer][0, -1, :].float().cpu(); lg = out.logits[0, -1].float()
        pred_yes = lg[yes].logsumexp(0) > lg[no].logsumexp(0)
        X.append(h); Y.append(float(bool(pred_yes) == bool(r["gold"]))); rows.append({"id": r["id"], "gold": bool(r["gold"]), "pred_yes": bool(pred_yes)})
        if len(X) % 200 == 0: print(f"  {len(X)} features ({time.time()-t0:.0f}s)", flush=True)
X = torch.stack(X); Y = torch.tensor(Y)
print(f"features {tuple(X.shape)}; base correct {Y.mean():.3f}", flush=True)
g = torch.Generator().manual_seed(a.seed); perm = torch.randperm(len(X), generator=g); n_te = int(0.2 * len(X)); te, tr = perm[:n_te], perm[n_te:]
dis = AODDisentangler(input_dim=X.shape[1], probe_hidden_dim=512, grl_lambda=a.grl_lambda)
opt = torch.optim.AdamW(dis.parameters(), lr=a.lr, weight_decay=0.0); bce = torch.nn.BCEWithLogitsLoss()
for ep in range(a.epochs):
    p = tr[torch.randperm(len(tr), generator=g)]
    for s in range(0, len(p), a.batch):
        idx = p[s:s + a.batch]; o = dis(X[idx]); y = Y[idx].unsqueeze(1)
        loss = bce(o["pred_consistency"], y) + a.grl_lambda * bce(o["pred_residual_adv"], y)
        opt.zero_grad(); loss.backward(); opt.step(); dis.renormalize_direction_()
with torch.no_grad():
    o = dis(X[te]); acc_probe = float(((o["pred_consistency"] > 0).float().squeeze(1) == Y[te]).float().mean())
    acc_res = float(((o["pred_residual_adv"] > 0).float().squeeze(1) == Y[te]).float().mean())
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
save_checkpoint(str(out / "aod_disentangler.pt"), AODCheckpoint(layer=a.layer, input_dim=X.shape[1], probe_hidden_dim=512, grl_lambda=a.grl_lambda, seed=a.seed), dis)
torch.save({"layer": a.layer, "direction": dis.v_unit().detach().squeeze(0).cpu(), "backbone": "qwen2_5_vl_7b"}, out / "direction.pt")
meta = {"n_dev": len(X), "base_correct_rate": float(Y.mean()), "probe_acc_heldout20": acc_probe, "residual_adversary_acc_heldout20": acc_res,
        "layer": a.layer, "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "grl_lambda": a.grl_lambda, "train_data": "presence_dev+presence_dev_adv (DEV, COCO-train)",
        "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
(out / "train_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))
