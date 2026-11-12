"""Pool the cross-fitted out-of-fold DEV rows (scripts/xfit_chain.sh) and fit both fusion rules.

Reports, per claim type, 10-fold cross-validated accuracy of LM-only vs fused (never scoring a
row with weights fitted on it) and the full-data fit to deploy. Writes reports/stats/e23/oof_fusion.json.
"""
import json, os, sys
from pathlib import Path
import torch

R = Path(os.environ["GROUND_RESULTS"]) / "GXDEV"
out = {}
for kind, fname, cols in (("existence", "claim_fusion.json", ("m", "e")), ("abnormality", "abn_fusion.json", ("m", "e"))):
    rows = []
    for k in range(5):
        p = R / f"GXDEV_gxmed_xf{k}_{'claim' if kind == 'existence' else 'abn'}_fusion_s0" / fname
        if p.exists():
            rows += json.load(open(p))["rows"]
    if not rows:
        out[kind] = {"n": 0}; continue
    y = torch.tensor([float(r["gold"]) for r in rows])
    # 2026-09-26 fix: at inference the existence evidence is ê − λ·E_O (GROUND_CLAIM λ); the fit
    # must use the SAME feature. λ is chosen by CV accuracy on the out-of-fold rows (DEV).
    lams = (0.0, 0.5, 1.0) if kind == "existence" else (0.0,)

    def fit(Xtr, ytr):
        w = torch.zeros(X.shape[1], requires_grad=True); c = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, c], max_iter=500, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + c, ytr) + 1e-3 * (w ** 2).sum()
            l.backward(); return l
        opt.step(closure); return w.detach(), c.detach()

    n = len(rows); g = torch.Generator().manual_seed(0); perm = torch.randperm(n, generator=g)
    acc = lambda p: float((p == y.bool()).float().mean())
    res = {}
    for lam in lams:
        X = torch.tensor([[r["m"], r["e"] - lam * r.get("conflict", 0.0)] for r in rows], dtype=torch.float32)
        pred = torch.zeros(n, dtype=torch.bool)
        for f in range(10):
            te = perm[f::10]; tr = torch.tensor([i for i in perm.tolist() if i not in set(te.tolist())])
            w, c = fit(X[tr], y[tr]); pred[te] = (X[te] @ w + c) > 0
        w, c = fit(X, y)
        res[lam] = {"fused_cv10_acc": acc(pred), "full_fit": [float(w[0]), float(w[1]), float(c[0])],
                    "evidence_only_acc": acc(X[:, 1] > 0.5)}
    best = max(res, key=lambda l: res[l]["fused_cv10_acc"])
    out[kind] = {"n": n, "n_pos": int(y.sum()), "lm_only_acc": acc(torch.tensor([r["m"] > 0 for r in rows])),
                 "by_lambda": {str(l): v for l, v in res.items()}, "chosen_lambda": best,
                 "fused_cv10_acc": res[best]["fused_cv10_acc"], "full_fit": res[best]["full_fit"]}
Path("reports/stats/e23").mkdir(parents=True, exist_ok=True)
json.dump(out, open("reports/stats/e23/oof_fusion.json", "w"), indent=1)
print(json.dumps(out, indent=1))
