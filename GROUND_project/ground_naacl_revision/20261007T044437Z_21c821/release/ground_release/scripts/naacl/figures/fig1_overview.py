"""Figure 1 — deployed GROUND path (as implemented, METHODOLOGY 4.2.7): offline Stage-I geometry (frozen), trained modules
(router correction + abstention, projection, AGCA signatures/vis-router), cached visual evidence (image ABox from prefill),
binary-only claim fusion (yes/no existence prompts only), S-CRD on open generation, post-hoc local+symbolic audit, and the
POES status (inference step eta = 0: identity). Vector figure drawn with matplotlib patches; no numbers typed."""
import os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(__file__)); import style as S; S.use()
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 110); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, text, fc="#f4f4f1", ec=S.INK2, lw=0.9, fs=7.6, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=S.INK, wrap=True)
def arrow(x0, y0, x1, y1, text=None, col=S.INK2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=col, ls=ls))
    if text: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.1, text, ha="center", va="bottom", fontsize=6.6, color=col)
# offline
box(2, 33, 24, 10, "OFFLINE (Stage I, frozen at inference)\nT-Box T_train (EL⊥) → Euclidean boxes + role bumps;\nhyperbolic cones (inert for box fidelity);\nrank-64 compatibility signatures κ̂", fc="#eef2f7")
box(2, 20, 24, 9, "Symbolic authority (never geometric):\n⊑* closure, closed disjointness oracle,\nreasoner check (HermiT ≡ closure on T_train)", fc="#eef2f7")
# inputs
box(30, 36, 14, 7, "Image I\n+ prompt X", fc="#ffffff", bold=True)
box(30, 24, 16, 9, "Visual prefill (frozen MLLM)\nlexical lens on visual cells →\nimage ABox A_I (entities, q(C|e),\nlifted through ⊑*) — CACHED", fc="#f7f1e6")
box(30, 11, 16, 9, "Frozen Qwen2.5-VL-7B decoder\n(no LoRA in the deployed config)", fc="#ffffff")
# trained modules
box(50, 30, 22, 13, "TRAINED (Stage II, 20.7 M params)\n• lexically anchored router + abstention p_t\n• projection P(h) (box/ball coords)\n• AGCA signatures + vis-router\nPOES step: trained THROUGH, deployed η = 0\n→ h′ = h (identity; no gradient at inference)", fc="#eaf5ea")
box(50, 17, 22, 10, "Decoder-side interventions (open generation)\n• AGCA: standardised κ̂ bias on visual keys\n  (gated routing weights p_t·r_t before Std)\n• S-CRD: span-level logit penalty U_t(w) with\n  entity-scoped Eq. 7 conflict (γ_O = 8)", fc="#eaf5ea")
box(50, 5, 22, 9, "BINARY-ONLY claim fusion (yes/no existence\nprompts, answer position only; captions\nbypass it): P(yes) = σ(a·m_t + b·s∃ + c),\ns∃ = max_e [q(C|e) − λ_c conflict(C,e)]", fc="#fbeeea")
# outputs / audit
box(78, 30, 28, 13, "OUTPUT y\nopen captions / answers", fc="#ffffff", bold=True)
box(78, 12, 28, 14, "POST-HOC AUDIT (no token changed)\ncompleted entity-linked assertions S_Y →\nlocal box check (margin m) + joint symbolic\nsatisfiability of T_train ∪ S_Y;\nlinker never abstains (C_link = 100% by construction)", fc="#f1f1f1", ls="--")
arrow(26, 38, 50, 38, "frozen geometry / κ̂"); arrow(26, 24.5, 50, 22, "closures, oracle", ls="--"); arrow(26, 22, 78, 16, "", ls="--")
arrow(44, 39.5, 50, 39.5); arrow(38, 36, 38, 33); arrow(46, 28.5, 50, 24, "cached A_I"); arrow(46, 26, 50, 9, "evidence s∃"); arrow(38, 24, 38, 20)
arrow(46, 15.5, 50, 20, "h_t, logits"); arrow(72, 36.5, 78, 36.5); arrow(72, 22, 78, 34); arrow(72, 9.5, 78, 33); arrow(92, 30, 92, 26, "assertions S_Y")
ax.text(1, 2, "Deployed configuration: config A (yes/no, no S-CRD) and config B (open generation, S-CRD γ_O = 8); POES inference scale η = 0 (ADR-007); all thresholds fixed on DEV.", fontsize=7, color=S.INK2)
S.save(fig, "fig1_overview")
print("fig1 done")
