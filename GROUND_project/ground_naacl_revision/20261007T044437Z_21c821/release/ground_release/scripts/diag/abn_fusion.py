"""METHODOLOGY 4.2.4 — fit the abnormality-claim fusion P(yes) = σ(a·m + b·e + c) on DEV.

DEV = SLAKE VALIDATION questions (English) that parse as abnormality claims, restricted to the
validation images listed in <split> (half B — the half NOT used to early-stop the region head).
m = LM yes/no margin at the first answer token (unshifted); e = evidence for "yes" from
abn_score (polarity-adjusted). Also reports LM-only / fused / evidence-only DEV accuracy with
leave-one-out predictions so the gain is not measured on the rows that fitted it.

usage: GROUND_ABOX=... python scripts/diag/abn_fusion.py gxmed_s0 --split <dev_split.json> --out <dir>
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.eval.datasets import load_benchmark
from ground.modules.scrd import abn_score
from transformers import LogitsProcessor

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--bench", default="slake_dev"); ap.add_argument("--split-key", default="fusion_half_B_slake_val_images")
args = ap.parse_args(); t0 = time.time()
keep = set(json.load(open(args.split))[args.split_key])
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + args.ckpt, device=args.device); gm = model.gm
recs = [r for r in load_benchmark(args.bench) if r["kind"] == "yesno"
        and r["image_name"].split("/")[0] in keep and gm._claims.abn_claim(r["question"])]
print(f"[dev] abnormality-claim questions on half-B images: {len(recs)}", flush=True)
yes_ids, no_ids = gm._yes_ids, gm._no_ids


class Grab(LogitsProcessor):
    def __init__(s_): s_.m = None
    def __call__(s_, ids, scores):
        if s_.m is None:
            sc = scores[0].float()
            s_.m = float(torch.logsumexp(sc[yes_ids], 0) - torch.logsumexp(sc[no_ids], 0))
        return scores


rows = []
for k, r in enumerate(recs):
    g = Grab(); orig = gm.generate
    def gen(max_new_tokens=4, **inputs):
        gm._ctx["prompt"] = r["prompt"]; gm.set_batch_context(inputs["input_ids"])
        thw = inputs.get("image_grid_thw"); gm._ctx["grid_thw"] = thw[0].tolist() if thw is not None else None
        return gm.backbone.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    use_cache=True, logits_processor=[g])
    gm.generate = gen
    try:
        model.generate(r["image"], r["prompt"], max_new_tokens=4)
    finally:
        gm.generate = orig
    pol, regs = gm._claims.abn_claim(r["question"])
    sc = abn_score(gm._ctx.get("abox"), gm._abn, regs)
    if sc is None:
        continue
    rows.append({"m": g.m, "e": sc if pol > 0 else 1.0 - sc, "gold": int(bool(r["gold"])), "pol": pol})
    if k % 25 == 0:
        print(f"  {k}/{len(recs)} {time.time()-t0:.0f}s", flush=True)

X = torch.tensor([[r["m"], r["e"]] for r in rows]); y = torch.tensor([float(r["gold"]) for r in rows])


def fit(Xtr, ytr, iters=3000):
    w = torch.zeros(2, requires_grad=True); c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, c], max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + c, ytr) + 1e-3 * (w ** 2).sum()
        l.backward(); return l
    opt.step(closure); return w.detach(), c.detach()


n = len(rows); loo = []
for i in range(n):                                   # leave-one-out: no row scores itself
    idx = [j for j in range(n) if j != i]
    w, c = fit(X[idx], y[idx], 500)
    loo.append(float(X[i] @ w + c) > 0)
w, c = fit(X, y)
acc = lambda pred: sum(int(p == bool(t)) for p, t in zip(pred, y.tolist())) / max(n, 1)
res = {"n": n, "n_pos": int(y.sum()), "lm_only_acc": acc([r["m"] > 0 for r in rows]),
       "evidence_only_acc_at_0.5": acc([r["e"] > 0.5 for r in rows]), "fused_loo_acc": acc(loo),
       "full_fit": [float(w[0]), float(w[1]), float(c[0])]}
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
json.dump({"summary": res, "rows": rows}, open(out / "abn_fusion.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print(f"[done] {time.time()-t0:.0f}s", flush=True)
