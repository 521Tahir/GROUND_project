"""E30 — how many labelled DEV questions does the claim-fusion rule need? (Fig. 11)

The deployed rule P(yes) = σ(a·m + b·s + c) is fitted on 1,200 DEV presence questions
(GXDEV_gx23_claim_fusion_adv_s0, λ=1 feature s = ê − conflict). Here the rule is refitted on random
DEV subsets of size n ∈ {10, 25, 50, 100, 200, 400, 800, 1200} (30 draws each, same optimiser as
scripts/diag/claim_fusion.py) and applied to the recorded test decisions of the deployed model on
POPE (E24_gx23_pope_analysis_s0: LM margin m and claim evidence s for every claim-path question).
Because the answer is yes iff a·m + b·s + c > 0, re-applying new weights to the recorded (m, s) is
exact. Nothing is selected on test: the curve only describes sensitivity to DEV size.
Also reported: LM-only (answer = sign m) and evidence-only (s > 0.5) on the same questions, and a
check that the deployed weights reproduce the stored answers.
"""
import hashlib, json, os, random, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.harness import git_state
from ground.eval import answers as A

R = Path(os.environ["GROUND_RESULTS"]); t0 = time.time()
DEV = R / "GXDEV/GXDEV_gx23_claim_fusion_adv_s0/claim_fusion.json"
TEST = R / "E24/E24_gx23_pope_analysis_s0/rows.jsonl"
LAM = 1.0; DEPLOYED = (0.535, 0.875, 0.077)
dev = json.load(open(DEV))["rows"]
Xd = torch.tensor([[r["m"], r["e"] - LAM * r["conflict"]] for r in dev]); Yd = torch.tensor([float(r["gold"]) for r in dev])
test = [json.loads(l) for l in open(TEST)]
test = [r for r in test if r["kind"] == "existence" and r["m"] is not None and r["evidence"] is not None]
Xt = torch.tensor([[r["m"], r["evidence"]] for r in test]); Yt = torch.tensor([bool(r["gold"]) for r in test])


def fit(X, y):   # identical to scripts/diag/claim_fusion.py
    w = torch.zeros(2, requires_grad=True); b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(2000):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), b.detach()


def acc(pred):
    return float((pred == Yt).float().mean())


def f1(pred):
    tp = float((pred & Yt).sum()); fp = float((pred & ~Yt).sum()); fn = float((~pred & Yt).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


dep = (Xt @ torch.tensor(DEPLOYED[:2]) + DEPLOYED[2]) > 0
stored = torch.tensor([A.parse_yes_no(r["ground_stored"]) is True for r in test])
curve = {}
for n in (10, 25, 50, 100, 200, 400, 800, len(dev)):
    draws = 1 if n == len(dev) else 30
    accs, f1s, ws = [], [], []
    for d in range(draws):
        idx = list(range(len(dev))) if n == len(dev) else random.Random(1000 * n + d).sample(range(len(dev)), n)
        if len({float(Yd[i]) for i in idx}) < 2:
            continue
        w, b = fit(Xd[idx], Yd[idx]); p = (Xt @ w + b) > 0
        accs.append(acc(p)); f1s.append(f1(p)); ws.append([float(w[0]), float(w[1]), float(b)])
    curve[str(n)] = {"draws": len(accs), "acc_mean": statistics.mean(accs), "acc_std": statistics.pstdev(accs),
                     "acc_min": min(accs), "f1_mean": statistics.mean(f1s), "f1_std": statistics.pstdev(f1s),
                     "w_evidence_mean": statistics.mean(x[1] for x in ws)}
metrics = {"n_test_claims": len(test), "n_dev": len(dev), "curve": curve,
           "lm_only_acc": acc(Xt[:, 0] > 0), "lm_only_f1": f1(Xt[:, 0] > 0),
           "evidence_only_acc": acc(Xt[:, 1] > 0.5), "deployed_acc": acc(dep), "deployed_f1": f1(dep),
           "deployed_reproduces_stored": float((dep == stored).float().mean())}
out = R / "E30" / "E30_fusion_label_efficiency_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": "E30_fusion_label_efficiency_s0", "exp": "E30", "model": "analysis_fusion_label_efficiency",
       "benchmark": "pope", "seed": 0, "dev_source": str(DEV), "test_source": str(TEST),
       "git": git_state(Path(__file__).resolve().parents[2]),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
blob = json.dumps({"manifest": man, "metrics": metrics}, indent=1)
(out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(man, indent=1))
(out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
print(json.dumps(metrics, indent=1)); print("→", out)
