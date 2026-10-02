"""E46 — geometry visualisations from the trained Stage-1 geometry (geometry_v23_s0/geometry.pt), CPU only.
  fig_boxes     Euclidean boxes of a small family (animal ⊒ dog, cat, horse; vehicle ⊒ car, bus; car ⊕ b_hasPart → wheel)
                in the two coordinates where the family's centres spread most (exact axis-aligned slice, so
                containment and separation seen in the plot are true in those coordinates).
  fig_poincare  hyperbolic points of the animal subtree in the Poincaré disc (PCA of log-maps to 2-D, re-mapped
                into the disc) at initialisation (same seed) vs after training, with entailment cones of the parents
                and the measured cone-violation rate of the drawn edges in the full 128-d space.
"""
import json, os, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge
sys.path.insert(0, os.path.dirname(__file__)); import style as S
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.geometry.manifold import ProductManifoldOntology
from ground.geometry import hyperbolic as hyp
S.use()
CK = Path(os.environ["GROUND_CKPT"]); G = CK / "geometry_v23_s0"
tb = TBox.load(G / "tbox_train_pruned.json"); c2i = tb.c2i; names = tb.concepts; up = tb.sub_closure()
geo = torch.load(G / "geometry.pt", map_location="cpu", weights_only=False)
def manifold(init=False):
    torch.manual_seed(int(geo.get("seed", 0)))
    m = ProductManifoldOntology(geo["n_concepts"], geo["n_roles"], d_e=geo["d"], d_h=geo["d"], n_subtrees=32, subtree_of=torch.tensor(geo["subtree_of"], dtype=torch.long))
    if not init: m.load_state_dict(geo["state_dict"])
    return m.eval()
M, M0 = manifold(False), manifold(True)
fid_sub = json.load(open(G / 'stage1_metrics.json'))['fid_detail']['sub']

def _holds(a, b):
    from ground.geometry import boxes as BX
    return bool(BX.box_contains(M.cen[a:a+1], M.off[a:a+1], M.cen[b:b+1], M.off[b:b+1], atol=1e-4)[0])

def _chain(c):
    """direct ⊑ chain upward from concept c; at each step prefer a parent whose direct axiom is exactly satisfied
    (the figure illustrates satisfied nesting; the global satisfaction rate is reported in the caption), then the finest step."""
    desc = tb.descendants(); out = [c]
    while True:
        ps = [t for h, t in tb.sub if h == out[-1] and t not in out]
        if not ps: return out
        out.append(min(ps, key=lambda t: (not _holds(out[-1], t), len(desc.get(t, ())))))

def fig_boxes():
    from ground.geometry import boxes as BX
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    def draw(ax, items, d1, d2):
        for c, col, alpha, lw, ls, bold in items:
            cc, oo = M.cen[c].detach(), M.off[c].detach()
            x0, y0, w, h = (cc[d1] - oo[d1]).item(), (cc[d2] - oo[d2]).item(), 2 * oo[d1].item(), 2 * oo[d2].item()
            ax.add_patch(Rectangle((x0, y0), w, h, facecolor=col, alpha=alpha, edgecolor=col, lw=lw, ls=ls))
            k = items.index((c, col, alpha, lw, ls, bold)); corner = k % 4
            px, py = (x0 + w, y0 + h) if corner == 0 else (x0, y0 + h) if corner == 1 else (x0 + w, y0) if corner == 2 else (x0, y0)
            ax.annotate(names[c], (px, py), xytext=(-2 if corner in (0, 2) else 2, -2 if corner in (0, 1) else 2), textcoords="offset points", ha="right" if corner in (0, 2) else "left", va="top" if corner in (0, 1) else "bottom", fontsize=7.3, color=S.INK, fontweight="bold" if bold else "normal")
        ax.autoscale_view(); ax.margins(0.06); ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel(f"box coordinate {d1}"); ax.set_ylabel(f"box coordinate {d2}")
    # (a) nested chain dog → … → animal (direct axioms only)
    chain = _chain(c2i["dog"]); chain = chain[:chain.index(c2i["animal"]) + 1] if c2i["animal"] in chain else chain[:8]
    ids = torch.tensor(chain); d1, d2 = torch.topk(-M.off[ids].detach().mean(0), 2).indices.tolist()   # the two coordinates the boxes actually use (smallest offsets)
    items = [(c, S.SEQ[min(1 + k, len(S.SEQ) - 1)], 0.16, 0.9, "-", k in (0, len(chain) - 1)) for k, c in enumerate(chain)]
    draw(axs[0], items[::-1], d1, d2); axs[0].set_title("(a) subsumption chain: nested boxes")
    rows = [(f"{names[a]} ⊑ {names[b]}", bool(BX.box_contains(M.cen[a:a+1], M.off[a:a+1], M.cen[b:b+1], M.off[b:b+1], atol=1e-4)[0])) for a, b in zip(chain[:-1], chain[1:])]
    # (b) siblings + disjointness + role translation
    subset = set(tb.sub); mv = c2i["motor vehicle"]; sib = [c2i[x] for x in ("car", "motorcycle", "truck", "bus", "van", "taxi", "minivan", "jeep") if x in c2i and (c2i[x], mv) in subset][:4]; dog, cat = c2i["dog"], c2i["cat"]
    ids = torch.tensor([mv] + sib + [dog, cat]); e1, e2 = torch.topk(-M.off[ids].detach().mean(0), 2).indices.tolist()
    items = [(mv, S.SERIES[1], 0.10, 1.4, "-", True)] + [(c, S.SERIES[1], 0.28, 0.9, "-", False) for c in sib] + [(dog, S.SERIES[0], 0.28, 0.9, "-", False), (cat, S.SERIES[3], 0.28, 0.9, "-", False)]
    draw(axs[1], items, e1, e2)
    r = tb.roles.index("hasPart"); roof = c2i["roof"]; car = c2i["car"]
    if (car, r, roof) in {(h, rr, t) for h, rr, t in tb.role_ax}:
        b = M.role_bump[r].detach(); cc, oo = M.cen[car].detach() + b, M.off[car].detach(); cd, od = M.cen[roof].detach(), M.off[roof].detach()
        axs[1].add_patch(Rectangle(((cd[e1] - od[e1]).item(), (cd[e2] - od[e2]).item()), 2 * od[e1].item(), 2 * od[e2].item(), fill=False, edgecolor=S.SERIES[2], lw=1.2, ls="--"))
        axs[1].add_patch(Rectangle(((cc[e1] - oo[e1]).item(), (cc[e2] - oo[e2]).item()), 2 * oo[e1].item(), 2 * oo[e2].item(), facecolor=S.SERIES[2], alpha=0.25, edgecolor=S.SERIES[2], lw=0.9))
        axs[1].annotate("car ⊕ b(hasPart)", (cc[e1].item(), (cc[e2] + oo[e2]).item()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=S.SERIES[2])
        axs[1].annotate("roof", ((cd[e1] + od[e1]).item(), (cd[e2] - od[e2]).item()), xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7, color=S.SERIES[2])
        rows.append(("car ⊕ b(hasPart) ⊑ roof", bool(BX.box_contains(cc[None], oo[None], cd[None], od[None], atol=1e-4)[0])))
        axs[1].autoscale_view()
    axs[1].set_title("(b) siblings, disjointness, role translation")
    for a, b_ in [(x, mv) for x in sib]: rows.append((f"{names[a]} ⊑ {names[b_]}", bool(BX.box_contains(M.cen[a:a+1], M.off[a:a+1], M.cen[b_:b_+1], M.off[b_:b_+1], atol=1e-4)[0])))
    for a, b_ in ((dog, cat), (car, sib[1])):
        inax = (a, b_) in {(x, y) for x, y in tb.disj} or (b_, a) in {(x, y) for x, y in tb.disj}
        rows.append((f"{names[a]} ⊓ {names[b_]} ⊑ ⊥" + ("" if inax else " (not an axiom)"), bool(BX.boxes_strictly_disjoint(M.cen[a:a+1], M.off[a:a+1], M.cen[b_:b_+1], M.off[b_:b_+1])[0])))
    ax2 = axs[2]; ax2.axis("off"); ax2.set_title("(c) exact check, all 128 coordinates", loc="left")
    for k, (lab, ok) in enumerate(rows):
        y = 0.95 - 0.075 * k; ax2.text(0.0, y, lab, fontsize=7.6, transform=ax2.transAxes, va="center")
        ax2.text(1.0, y, "✓ holds" if ok else "✗ violated", fontsize=7.6, transform=ax2.transAxes, va="center", ha="right", color=S.SERIES[5] if ok else S.DIV_NEG, fontweight="bold")
    med_active = float((M.off.detach() < 0.4).sum(1).float().median())
    fig.suptitle(f"Trained Euclidean boxes (Stage 1, seed 0) in the two coordinates the family actually uses (each box is narrow in {med_active:.0f} of 128 coordinates at the median and spans the full range elsewhere). Checks are exact in all coordinates on direct axioms; {100*fid_sub:.1f}% of all ⊑ axioms are exactly satisfied.", x=0.01, ha="left", fontsize=7.6, color=S.INK2, fontweight="normal")
    return S.save(fig, "fig_boxes")

def fig_poincare():
    root = c2i["animal"]; desc = tb.descendants()
    kids = sorted([h for h, t in tb.sub if t == root], key=lambda c: -len(desc.get(c, ())))[:6]
    grand = {k: sorted([h for h, t in tb.sub if t == k], key=lambda c: -len(desc.get(c, ())))[:3] for k in kids}
    nodes = [root] + kids + [g for k in kids for g in grand[k]]; edges = [(k, root) for k in kids] + [(g, k) for k in kids for g in grand[k]]
    lvl = {root: 0, **{k: 1 for k in kids}, **{g: 2 for k in kids for g in grand[k]}}
    from math import atan2, degrees
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 8.6), gridspec_kw={"height_ratios": [1.15, 1]})
    all_sub = torch.tensor(tb.sub)
    for col_i, (m, title) in enumerate(zip((M0, M), ("initialisation (seed 0)", "after Stage 1 (100k steps)"))):
        ax = axs[0, col_i]; ids = torch.tensor(nodes); c0 = m.curvature(ids[:1]).detach().float(); cN = c0.expand(len(nodes), 1)
        u = hyp.project_ball(m.u[ids].detach().float(), cN); v = hyp.logmap0(u, cN)
        top = v[: 1 + len(kids)]; vc = top - top.mean(0); _, _, Vt = torch.linalg.svd(vc, full_matrices=False); v2 = (v - top.mean(0)) @ Vt[:2].T
        z = hyp.project_ball(hyp.expmap0(v2, cN), cN).numpy(); rad = 1 / float(c0.reshape(-1)[0].sqrt())
        ext = float(np.abs(z[: 1 + len(kids)]).max()) * 1.9 + 1e-3; outside = int((np.abs(z) > ext).any(1).sum())
        ax.add_patch(Circle((0, 0), rad, fill=False, color=S.INK2, lw=0.8, ls="--"))
        for pid in [root] + kids:
            i = nodes.index(pid); psi = float(hyp.half_aperture(u[i:i+1], c0, K=m.cone_k).reshape(-1)[0]) if u[i].norm() > 1e-6 else np.pi / 2
            ang = degrees(atan2(z[i, 1], z[i, 0])); colr = S.SERIES[0] if pid == root else S.SERIES[1]
            ax.add_patch(Wedge((z[i, 0], z[i, 1]), ext * 3, ang - degrees(psi), ang + degrees(psi), facecolor=colr, alpha=0.12 if pid == root else 0.035, edgecolor=colr, lw=0.8 if pid == root else 0.4, ls="-" if pid == root else ":", zorder=0))
        for a_, b_ in edges:
            i, j = nodes.index(a_), nodes.index(b_); ax.plot([z[i, 0], z[j, 0]], [z[i, 1], z[j, 1]], color=S.GRID, lw=0.8, zorder=1)
        for i, n in enumerate(nodes):
            colr = [S.SERIES[0], S.SERIES[1], S.SERIES[2]][lvl[n]]; ax.plot(z[i, 0], z[i, 1], "o", color=colr, ms=6.5 if lvl[n] < 2 else 4.5, zorder=3)
            if lvl[n] < 2:
                a = np.arctan2(z[i, 1] - z[: 1 + len(kids), 1].mean(), z[i, 0] - z[: 1 + len(kids), 0].mean()); dx, dy = 16 * np.cos(a), 16 * np.sin(a)
                ax.annotate(names[n], (z[i, 0], z[i, 1]), xytext=(dx, dy), textcoords="offset points", ha="left" if dx >= 0 else "right", va="center", fontsize=7.5 if lvl[n] else 8.5, color=S.INK, fontweight="bold" if lvl[n] == 0 else "normal", arrowprops=dict(arrowstyle="-", color=S.GRID, lw=0.6, shrinkB=3))
        ch = torch.tensor([a_ for a_, _ in edges]); pa = torch.tensor([b_ for _, b_ in edges]); viol = float((m.cone(ch, pa) > 0).float().mean())
        ax.set_title(f"{title}\n{100*(1-viol):.0f}% of the {len(edges)} drawn ⊑ edges inside their parent's cone (128-d)", fontsize=8.5)
        ax.set_aspect("equal"); ax.set_xlim(-ext, ext); ax.set_ylim(-ext, ext); ax.axis("off")
        ax.annotate(f"‖u‖ mean {u.norm(dim=1).mean():.2f}; ball radius 1/√c = {rad:.2f}" + (f"; {outside} grandchildren outside the view" if outside else ""), (0.02, 0.02), xycoords="axes fraction", fontsize=7.3, color=S.INK2)
        # bottom row: cone angle Ξ(u_parent, u_child) vs parent half-aperture ψ over ALL training ⊑ axioms
        ax2 = axs[1, col_i]; h, t = all_sub[:, 0], all_sub[:, 1]
        with torch.no_grad():
            c_t = m.curvature(t).float(); u_t = hyp.project_ball(m.u[t].float(), c_t); u_h = hyp.project_ball(m.u[h].float(), m.curvature(h).float())
            same = (m.subtree_of[h] == m.subtree_of[t]).unsqueeze(-1); u_h = torch.where(same, u_h, hyp.transfer_curvature(u_h, m.curvature(h).float(), c_t))
            psi = hyp.half_aperture(u_t, c_t, K=m.cone_k).reshape(-1); xi = hyp.cone_angle(u_t, u_h, c_t).reshape(-1)
        inside = float((xi <= psi).float().mean()); psi_d, xi_d = np.degrees(psi.numpy()), np.degrees(xi.numpy())
        hb = ax2.hexbin(psi_d, xi_d, gridsize=45, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff"] + list(S.SEQ)), mincnt=1, linewidths=0.1, extent=(0, 90, 0, 180))
        ax2.plot([0, 90], [0, 90], color=S.DIV_NEG, lw=1, ls="--"); ax2.annotate("Ξ = ψ (cone boundary)", (62, 66), fontsize=7.5, color=S.DIV_NEG, rotation=27)
        ax2.annotate("inside cone", (70, 20), fontsize=8, color=S.INK2); ax2.annotate("violated", (12, 140), fontsize=8, color=S.INK2)
        ax2.set_xlabel("parent half-aperture ψ(u_D) (degrees)"); ax2.set_ylabel("cone angle Ξ(u_D, u_C) (degrees)"); ax2.set_xlim(0, 90); ax2.set_ylim(0, 180)
        ax2.set_title(f"all {len(all_sub):,} training ⊑ axioms: {100*inside:.1f}% inside the parent cone", fontsize=8.5)
        cb = fig.colorbar(hb, ax=ax2, shrink=0.8, pad=0.02); cb.set_label("axioms per cell", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    fig.suptitle("Poincaré factor. Top: animal subtree (root ●, children ●, grandchildren ●), PCA of origin log-maps re-mapped into the learned-curvature disc; wedges = entailment cones.\nBottom: cone test for every ⊑ axiom. After training the learned curvatures are small and ‖u‖ ≈ 0.3, so ψ saturates at 90° for most parents and the cone test reduces to a half-space test.", x=0.01, ha="left", fontsize=7.6, color=S.INK2, fontweight="normal")
    return S.save(fig, "fig_poincare")

if __name__ == "__main__":
    for fn in (fig_boxes, fig_poincare):
        try: print(fn())
        except Exception as e:
            import traceback; traceback.print_exc(); print(fn.__name__, "FAILED:", repr(e))


def write_metrics():
    """E46 quantitative diagnostics → $GROUND_RESULTS/E46/E46_geometry_diagnostics_s0/metrics.json (R1)."""
    import hashlib, time, math
    from datetime import datetime, timezone
    from ground.eval.harness import git_state
    t0 = time.time(); R = Path(os.environ["GROUND_RESULTS"]); out = R / "E46" / "E46_geometry_diagnostics_s0"; out.mkdir(parents=True, exist_ok=True)
    off = M.off.detach(); act = (off < 0.4).sum(1).float(); colfrac = (off < 0.4).float().mean(0)
    all_sub = torch.tensor(tb.sub); res = {}
    for tag, m in (("init", M0), ("trained", M)):
        h, t = all_sub[:, 0], all_sub[:, 1]
        with torch.no_grad():
            c_t = m.curvature(t).float(); u_t = hyp.project_ball(m.u[t].float(), c_t); u_h = hyp.project_ball(m.u[h].float(), m.curvature(h).float())
            same = (m.subtree_of[h] == m.subtree_of[t]).unsqueeze(-1); u_h = torch.where(same, u_h, hyp.transfer_curvature(u_h, m.curvature(h).float(), c_t))
            psi = hyp.half_aperture(u_t, c_t, K=m.cone_k).reshape(-1); xi = hyp.cone_angle(u_t, u_h, c_t).reshape(-1)
        res[tag] = {"cone_inside_frac": float((xi <= psi).float().mean()), "psi_ge_89deg_frac": float((psi >= math.radians(89)).float().mean()), "psi_median_deg": math.degrees(float(psi.median())),
                    "u_norm_mean": float(m.u.detach().norm(dim=1).mean()), "curvature_min": float(torch.nn.functional.softplus(m.gamma).min()), "curvature_median": float(torch.nn.functional.softplus(m.gamma).median()), "curvature_max": float(torch.nn.functional.softplus(m.gamma).max())}
    metrics = {"n_sub_axioms": int(len(all_sub)), "fidelity_sub_exact": fid_sub, "box_offset_max": float(off.max()),
               "active_coords_per_concept": {"threshold_offset_lt": 0.4, "mean": float(act.mean()), "median": float(act.median()), "p90": float(act.quantile(0.9)), "max": float(act.max())},
               "coords_used_by_gt50pct_concepts": int((colfrac > 0.5).sum()), "coords_used_by_gt5pct_concepts": int((colfrac > 0.05).sum()), "cones": res, "d": int(geo["d"]), "cone_k": float(M.cone_k)}
    man = {"run_id": out.name, "exp": "E46", "model": "analysis_geometry_diagnostics", "benchmark": "geometry", "seed": int(geo.get("seed", 0)), "n": int(len(all_sub)), "geometry": str(G / "geometry.pt"), "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
    js = json.dumps({"manifest": man, "metrics": metrics}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))

if __name__ == "__main__":
    write_metrics()
