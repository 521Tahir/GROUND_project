"""DEV claim fusion (v4.1.7 candidate): P(yes | m, ê) = σ(a·m + b·ê + c) where
m = LM first-token margin (logit_yes − logit_no, no shift) and ê = ABox
evidence for the queried concept (Eq. 20′/22, λ-free). Fitted on the grounding
DEV presence queries with 2-fold cross-fitting; reports DEV accuracy/F1 of
LM-only, evidence-only and fused rules. If fusion does not beat LM-only on the
held folds, the claim path is disabled (α = 0).

usage: GROUND_ABOX=... python scripts/diag/claim_fusion.py <ckpt> [--n 600] [--out dir]
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.eval.datasets import load_benchmark
from ground.modules.scrd import claim_score
from ground.modules.abox import entity_conflicts

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--n", type=int, default=600)
ap.add_argument("--out", default=None); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--benchmarks", default="presence_dev", help="comma-separated DEV sets; the fit uses their union")
args = ap.parse_args()
t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + args.ckpt, device=args.device); gm = model.gm
assert gm._region_head is not None and gm._claims is not None
gm.cfg.claim_alpha = 0.0          # collect UNshifted margins
recs = [r for b in args.benchmarks.split(",") for r in load_benchmark(b, n=args.n, seed=0)]
yes_ids, no_ids = gm._yes_ids, gm._no_ids
rows = []
from transformers import LogitsProcessor
class Grab(LogitsProcessor):
    def __init__(s_): s_.m = None
    def __call__(s_, ids, scores):
        if s_.m is None:
            sc = scores[0].float()
            s_.m = float(torch.logsumexp(sc[yes_ids], 0) - torch.logsumexp(sc[no_ids], 0))
        return scores
for k, r in enumerate(recs):
    cids = gm._claims.concepts(r["question"])
    if not cids:
        continue
    g = Grab()
    # route the grabber through gm.generate's logits-processor list
    orig = gm.generate
    def gen(max_new_tokens=4, **inputs):
        gm._ctx["prompt"] = r["prompt"]
        gm.set_batch_context(inputs["input_ids"])
        thw = inputs.get("image_grid_thw"); gm._ctx["grid_thw"] = thw[0].tolist() if thw is not None else None
        return gm.backbone.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, logits_processor=[g])
    gm.generate = gen
    try:
        ans = model.generate(r["image"], r["prompt"], max_new_tokens=4)
    finally:
        gm.generate = orig
    ab = gm._ctx.get("abox")
    _mode = os.environ.get("GROUND_CLAIM_MODE", "image")            # image (deployed) | entity (E33) | entity_strict (paper Eq. 14)
    from ground.modules.scrd import claim_score_detail
    cd = claim_score_detail(ab, cids[-1], gm._disj_d, 0.0, mode=_mode) if ab is not None else None
    # evidence and the conflict that the mode would combine with it (λ enters below in the λ grid)
    e = cd["e_hat"] if cd else None; conf = cd["raw_conflict"] if cd else 0.0
    if _mode == "image" and cd and cd["witness_entity"] is not None:
        conf = min(entity_conflicts(ab, cids[-1], x.id, gm._disj_d) for x in ab.entities)
    if _mode == "entity_strict" and cd:
        e = cd["e_hat"]; conf = cd["witness_conflict"]           # same entity by construction
    rows.append({"m": g.m, "e": e if e is not None else 0.0, "conflict": conf, "gold": int(bool(r["gold"])), "ans": ans, "witness": (cd or {}).get("witness_entity"), "evidence_source": (cd or {}).get("evidence_source"), "same_entity": (cd or {}).get("same_entity")})
    if k % 100 == 0: print(f"  {k}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
y = torch.tensor([r["gold"] for r in rows], dtype=torch.float)
LAMBDAS = (0.0, 0.5, 1.0)
X_by_lam = {l: torch.tensor([[r["m"], r["e"] - l * r["conflict"]] for r in rows]) for l in LAMBDAS}
X = X_by_lam[0.0]
def fit(Xtr, ytr):
    w = torch.zeros(2, requires_grad=True); b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(2000):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), b.detach()
def f1(pred, g):
    tp = float((pred & (g == 1)).sum()); fp = float((pred & (g == 0)).sum()); fn = float((~pred & (g == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)
n = len(rows); idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)); folds = [idx[: n // 2], idx[n // 2:]]
res = {"n": n, "lm_only": {}, "fused": {}, "evidence_only": {}, "fused_by_lambda": {},
       "n_with_conflict": int(sum(1 for r in rows if r["conflict"] > 0)), "mode": os.environ.get("GROUND_CLAIM_MODE", "image"),
       "n_evidence_from_entity": int(sum(1 for r in rows if r.get("evidence_source") == "entity")), "n_cross_entity_conflict_used": int(sum(1 for r in rows if r["conflict"] > 0 and r.get("same_entity") is False))}
for l in LAMBDAS:
    Xl = X_by_lam[l]; af = 0.0; ff = 0.0
    for tr, te in ((folds[0], folds[1]), (folds[1], folds[0])):
        w, b = fit(Xl[tr], y[tr]); pf = (Xl[te] @ w + b) > 0; g = y[te] == 1
        af += float((pf == g).float().mean()) / 2; ff += f1(pf, y[te]) / 2
    w, b = fit(Xl, y)
    res["fused_by_lambda"][str(l)] = {"acc": af, "f1": ff, "full_fit": [float(w[0]), float(w[1]), float(b)]}
acc_lm = acc_f = acc_e = 0.0; f1_lm = f1_f = f1_e = 0.0; params = []
for tr, te in ((folds[0], folds[1]), (folds[1], folds[0])):
    w, b = fit(X[tr], y[tr]); params.append((w.tolist(), float(b)))
    pf = (X[te] @ w + b) > 0; pl = X[te, 0] > 0
    # evidence-only threshold chosen on the training fold
    best = max(((float(((X[tr, 1] > t) == (y[tr] == 1)).float().mean()), t) for t in torch.linspace(0.05, 0.95, 91)))[1]
    pe = X[te, 1] > best
    g = y[te] == 1
    acc_lm += float((pl == g).float().mean()) / 2; acc_f += float((pf == g).float().mean()) / 2; acc_e += float((pe == g).float().mean()) / 2
    f1_lm += f1(pl, y[te]) / 2; f1_f += f1(pf, y[te]) / 2; f1_e += f1(pe, y[te]) / 2
res["lm_only"] = {"acc": acc_lm, "f1": f1_lm}; res["fused"] = {"acc": acc_f, "f1": f1_f, "params_per_fold": params}
res["evidence_only"] = {"acc": acc_e, "f1": f1_e}
w, b = fit(X, y); res["fused_full_fit"] = {"w_margin": float(w[0]), "w_evidence": float(w[1]), "b": float(b)}
res["wall_s"] = time.time() - t0
print(json.dumps(res, indent=1), flush=True)
if args.out:
    Path(args.out).mkdir(parents=True, exist_ok=True); json.dump({"summary": res, "rows": rows}, open(Path(args.out) / "claim_fusion.json", "w"), indent=1)

# provenance (R1): a manifest next to the fit so verify_results.py can trace the numbers
try:
    from ground.eval.harness import git_state
    import datetime as _dt
    _out = Path(args.out) if args.out else None
    if _out is not None:
        _out.mkdir(parents=True, exist_ok=True)
        (_out / "run_manifest.json").write_text(json.dumps({"run_id": os.environ.get("GROUND_RUN_ID", _out.name), "exp": "claim_fusion_dev", "model": args.ckpt,
            "benchmark": args.benchmarks, "n": args.n, "seed": 0, "claim_mode": os.environ.get("GROUND_CLAIM_MODE", "image"), "git": git_state(Path(os.environ["GROUND_ROOT"])),
            "started": _dt.datetime.fromtimestamp(t0, _dt.timezone.utc).isoformat(), "env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}, indent=1))
except Exception as _e:
    print("manifest not written:", repr(_e))
