"""Stage-1 geometry fitting — METHODOLOGY v2.0.2 §8 (E01b).

L_geo = α1 L⊑ + α2 L⊥ + α3 Lrole + δ Lcone + ν Lneg, two-phase schedule:
  phase A (60%): boxes only (sub + disj + neg) at high LR — establishes the
      containment/separation structure before the noisier constraints join;
  phase B (40%): + cone + role, cosine-decayed LR.

Init is depth-aware: offsets scale with (max_depth − depth) so parents start
larger than children; joint containment is then feasible from step 0.

After convergence, axioms still violated beyond a tolerance are treated as
source noise (ConceptNet edges dominate this set), PRUNED (cap 5% per
family), reported in stage1_metrics.json for Table I, and the T-Box is
re-saved as tbox_train_pruned.json. Hard gate: fidelity ≥ 0.95 on the final
(pruned) T-Box; the run exits nonzero otherwise.

Usage:
  python -m ground.train.stage1_geometry --tbox .../tbox_train.json \
      --out $GROUND_CKPT/geometry_s0 --seed 0 --steps 4000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ..geometry import boxes
from ..geometry.fidelity import geometric_fidelity
from ..geometry.manifold import ProductManifoldOntology
from ..ontology.store import TBox

W = dict(sub=1.0, disj=1.0, role=0.5, cone=0.5, neg=0.2)   # α1 α2 α3 δ ν


def depth_map(tb: TBox) -> torch.Tensor:
    clo = tb.sub_closure()
    return torch.tensor([len(clo.get(c, ())) for c in range(len(tb.concepts))],
                        dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tbox", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--lr-e", type=float, default=1e-2)
    ap.add_argument("--lr-h", type=float, default=5e-3)
    ap.add_argument("--prune-cap", type=float, default=0.05)
    ap.add_argument("--variant", default="full",
                    choices=["full", "box_only", "cone_only", "single_space",
                             "fixed_curvature", "v1_product_disj"],
                    help="E08 geometry ablations (Table VIII)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device if torch.cuda.is_available() else "cpu"
    tb = TBox.load(args.tbox)
    ax = {k: v.to(dev) for k, v in tb.tensors().items()}
    n = len(tb.concepts)
    m = ProductManifoldOntology(
        n, len(tb.roles), d_e=args.d, d_h=args.d, n_subtrees=32,
        subtree_of=torch.tensor(tb.subtree_of, dtype=torch.long)).to(dev)

    # depth-aware init: parents (shallow) get larger offsets
    with torch.no_grad():
        depth = depth_map(tb).to(dev)
        rel = 1.0 - depth / (depth.max() + 1)              # 1 root .. ~0 leaf
        target_off = 0.2 + 1.3 * rel                        # 0.2 .. 1.5
        m.off_raw.copy_(torch.log(torch.expm1(target_off)).unsqueeze(-1)
                        .expand(-1, args.d).contiguous())
        m.cen.mul_(0.5)

    try:
        import geoopt
        opt_h = geoopt.optim.RiemannianAdam([m.u], lr=args.lr_h)
        riemannian = True
    except ImportError:
        opt_h = torch.optim.Adam([m.u], lr=args.lr_h)
        riemannian = False
    euc = [p for nm, p in m.named_parameters() if nm != "u"]
    opt_e = torch.optim.AdamW(euc, lr=args.lr_e)
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, args.steps)
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, args.steps)

    if args.variant == "fixed_curvature":
        m.gamma.requires_grad_(False)          # c_s frozen at init 1.0
    if args.variant == "v1_product_disj":
        from ..geometry import boxes as _B
        m.disjointness = lambda h, t: _B.disjointness_loss_v1_product(
            m.cen[h], m.off[h], m.cen[t], m.off[t], tau=m.tau_box)
    phase_a = int(args.steps * 0.6)
    if args.variant == "box_only":
        phase_a = args.steps                    # never enable cone/role
    if args.variant == "cone_only":
        phase_a = 0                             # cones from step 0; boxes off
    t0 = time.time()
    hist = []

    def sample(t, k):
        if len(t) == 0:
            return None
        j = torch.randint(0, len(t), (min(k, len(t)),), device=dev)
        return t[j]

    for step in range(args.steps):
        loss = torch.zeros((), device=dev)
        s = sample(ax["sub"], args.batch)
        if s is not None and args.variant != "cone_only":
            loss = loss + W["sub"] * m.subsumption(s[:, 0], s[:, 1]).mean()
        d = sample(ax["disj"], args.batch)
        if d is not None:
            loss = loss + W["disj"] * m.disjointness(d[:, 0], d[:, 1]).mean()
        na = torch.randint(0, n, (args.batch // 2,), device=dev)
        nb = torch.randint(0, n, (args.batch // 2,), device=dev)
        loss = loss + W["neg"] * m.negative(na, nb).mean()
        if step >= phase_a:
            if s is not None and args.variant not in ("single_space",
                                                       "box_only"):
                loss = loss + W["cone"] * m.cone(s[:, 0], s[:, 1]).mean()
            r = sample(ax["role"], args.batch)
            if r is not None:
                loss = loss + W["role"] * m.role(r[:, 0], r[:, 1], r[:, 2]).mean()
        opt_e.zero_grad(); opt_h.zero_grad()
        loss.backward()
        opt_e.step(); opt_h.step()
        sched_e.step(); sched_h.step()
        if not riemannian:
            with torch.no_grad():
                from ..geometry import hyperbolic as hyp
                c_all = m.curvature(torch.arange(n, device=dev))
                m.u.copy_(hyp.project_ball(m.u, c_all))
        if step % 400 == 0 or step == args.steps - 1:
            fid = geometric_fidelity(m, ax)
            hist.append({"step": step, "loss": float(loss.detach()),
                         "fidelity": fid["overall"], "detail": fid})
            print(f"step {step:05d} loss={float(loss.detach()):.4f} "
                  f"fid={fid['overall']:.4f} "
                  f"(sub={fid.get('sub', 0):.3f} disj={fid.get('disj', 0):.3f} "
                  f"role={fid.get('role', 0):.3f}) {time.time()-t0:.0f}s",
                  flush=True)

    # ---- noise pruning (cap per family), then final fidelity -------------
    tb_pruned, pruned = prune_tbox(m, tb, ax, args.prune_cap, str(args.tbox))

    ax_p = {k: v.to(dev) for k, v in tb_pruned.tensors().items()}
    fid_final = geometric_fidelity(m, ax_p)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "d": args.d, "n_concepts": n,
                "n_roles": len(tb.roles), "subtree_of": tb.subtree_of,
                "seed": args.seed, "riemannian": riemannian}, out / "geometry.pt")
    tb_pruned.save(out / "tbox_train_pruned.json")
    final = {"fidelity_final": fid_final["overall"], "fid_detail": fid_final,
             "pruned": pruned, "steps": args.steps, "riemannian": riemannian,
             "gate_passed": fid_final["overall"] >= 0.95, "history": hist}
    (out / "stage1_metrics.json").write_text(json.dumps(final, indent=1))
    print(json.dumps({k: final[k] for k in
                      ("fidelity_final", "pruned", "gate_passed")}, indent=1))
    if not final["gate_passed"]:
        raise SystemExit("HARD GATE FAILED: fidelity < 0.95 — stage 2 blocked")


def prune_tbox(m, tb, ax, cap: float, src: str = ""):
    """Drop up to `cap` of the worst-realised axioms per family, never a child's
    last parent (v2.1) and never (v2.3) a subsumption edge whose child lies on
    the ancestor chain of a protected name (benchmark vocabulary + category
    anchors, `tb.meta["protect_names"]`): those chains ARE the hierarchy the
    ABox lift acts on, and an unrealised edge there is a geometry deficit to
    report, not an axiom to discard."""
    pruned = {}
    with torch.no_grad():
        keep = {}
        if len(ax["sub"]):
            v = boxes.subsumption_loss(m.cen[ax["sub"][:, 0]], m.off[ax["sub"][:, 0]],
                                       m.cen[ax["sub"][:, 1]], m.off[ax["sub"][:, 1]])
            keep["sub"] = _prune_mask(v, cap)
        if len(ax["disj"]):
            sepa = boxes.boxes_strictly_disjoint(
                m.cen[ax["disj"][:, 0]], m.off[ax["disj"][:, 0]],
                m.cen[ax["disj"][:, 1]], m.off[ax["disj"][:, 1]])
            v = torch.where(sepa, torch.zeros_like(sepa, dtype=torch.float),
                            torch.ones_like(sepa, dtype=torch.float))
            keep["disj"] = _prune_mask(v, cap)
        if len(ax["role"]):
            v = boxes.subsumption_loss(
                m.cen[ax["role"][:, 0]] + m.role_bump[ax["role"][:, 1]],
                m.off[ax["role"][:, 0]],
                m.cen[ax["role"][:, 2]], m.off[ax["role"][:, 2]])
            keep["role"] = _prune_mask(v, cap)
    if "sub" in keep:
        kept = set(int(i) for i in keep["sub"])
        n_par = {}
        for i in kept:
            h = tb.sub[i][0]; n_par[h] = n_par.get(h, 0) + 1
        # v2.3: protected chains
        anc = tb.sub_closure(); c2i = tb.c2i; chain = set()
        for nm in tb.meta.get("protect_names", []):
            if nm in c2i:
                chain.add(c2i[nm]); chain |= anc.get(c2i[nm], set())
        n_protected = 0
        for i in range(len(tb.sub)):
            if i in kept:
                continue
            h = tb.sub[i][0]
            if n_par.get(h, 0) == 0 or h in chain:
                kept.add(i); n_par[h] = n_par.get(h, 0) + 1
                n_protected += int(h in chain)
        keep["sub"] = sorted(kept)
        pruned["sub_kept_protected"] = n_protected
    tb_pruned = TBox(tb.concepts, tb.roles,
                     [tb.sub[i] for i in keep.get("sub", range(len(tb.sub)))],
                     [tb.disj[i] for i in keep.get("disj", range(len(tb.disj)))],
                     [tb.role_ax[i] for i in keep.get("role", range(len(tb.role_ax)))],
                     tb.subtree_of, {**tb.meta, "pruned_from": src})
    for fam, orig in (("sub", tb.sub), ("disj", tb.disj), ("role", tb.role_ax)):
        pruned[fam] = len(orig) - len(getattr(tb_pruned, fam if fam != "role" else "role_ax"))
    return tb_pruned, pruned


def _prune_mask(violation: torch.Tensor, cap: float):
    """Indices to KEEP: drop the worst offenders up to `cap` fraction, but
    only those with a genuinely non-zero violation."""
    n = len(violation)
    n_drop = min(int(n * cap), int((violation > 1e-4).sum()))
    if n_drop == 0:
        return list(range(n))
    drop = set(torch.topk(violation, n_drop).indices.tolist())
    return [i for i in range(n) if i not in drop]


if __name__ == "__main__":
    main()
