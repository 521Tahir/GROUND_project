"""V2 figures from result files only: (1) coverage trade-off on DEV (object recall vs CHAIR_s and CHAIR_i, pilot 120 + full-dev 200 seeds),
(2) selective intervention: fused log-odds shift by condition x claim kind (E3 rerun seeds 0,1), (3) suppression accounting per caption."""
import json, glob, os, sys, math, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
def M(exp, var): p = OUT / "results" / exp / var / "metrics.json"; return json.load(open(p))["metrics"] if p.exists() else None
# (1) trade-off
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
pts = []
for exp, label_prefix, marker in (("R1_pilot", "", "o"), ("P3_scrd_trace", "P3:", "s"), ("R1_fulldev", "FD:", "^"), ("R2_pilot", "R2:", "D")):
    for d in sorted(glob.glob(str(OUT / "results" / exp / "*" / "metrics.json"))):
        m = json.load(open(d))["metrics"]; v = d.split("/")[-2]
        if "object_recall" not in m: continue
        pts.append((label_prefix + v.replace("_s0", "").replace("R1_", ""), m["object_recall"] * 100, m["chair_s"] * 100, m["chair_i"] * 100, marker, m.get("n")))
for ax, idx, yl in ((axes[0], 2, "CHAIR_s (%) ↓"), (axes[1], 3, "CHAIR_i (%) ↓")):
    for lab, r, cs, ci, mk, n in pts:
        y = cs if idx == 2 else ci; c = "tab:red" if "deployed" in lab or "orig" in lab else ("tab:green" if "conf" in lab else ("k" if "backbone" in lab else "tab:blue"))
        ax.scatter(r, y, marker=mk, c=c, s=28 if n == 120 else 40, alpha=0.8); ax.annotate(lab, (r, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("object recall (%) ↑"); ax.set_ylabel(yl); ax.grid(alpha=0.3)
fig.suptitle("DEV coverage trade-off (o = 120-image pilot, s = P3, ^ = 200-image full-dev per seed, D = round 2); red = deployed penalties, green = conflict-only variants, black = backbone", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig_dev_tradeoff.pdf"); fig.savefig(FIG / "fig_dev_tradeoff.png", dpi=150); plt.close(fig)
# (2) selective intervention (E3 rerun)
fig, ax = plt.subplots(figsize=(7, 3.6)); x = 0; ticks = []; lo = lambda p: math.log(max(p, 1e-12) / max(1 - p, 1e-12))
for s_ in (0, 1):
    runs = glob.glob(f"{os.environ['GROUND_RESULTS']}/R2E3/R2E3_ground_gx23s_v2fix_axiom_intervention_claims_n31*_s{s_}/predictions.jsonl")
    if not runs: continue
    rows = [json.loads(l) for l in open(runs[0])]; by = {}
    for r in rows:
        if "kind" in r: by.setdefault((r["image_id"], r["kind"], r["cid"]), {})[r["cond"]] = r
    for cond, col in (("T_rel", "tab:red"), ("T_irr", "tab:gray"), ("T_rest", "tab:blue")):
        for kind in ("dep", "self", "coexist", "unrel"):
            d = [lo(v[cond]["p_yes_fused"]) - lo(v["T0"]["p_yes_fused"]) for v in by.values() if cond in v and v["T0"]["kind"] == kind]
            if not d: continue
            ax.boxplot([d], positions=[x], widths=0.6, showfliers=True, flierprops=dict(markersize=2), medianprops=dict(color=col), boxprops=dict(color=col)); ticks.append((x, f"s{s_} {cond}\n{kind}")); x += 1
        x += 0.5
ax.axhline(0, color="k", lw=0.5); ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks], fontsize=5, rotation=90); ax.set_ylabel("Δ fused log-odds vs T0")
ax.set_title("E3 (corrected): fused log-odds shift per claim under relevant (red) / matched irrelevant (gray) removal and restoration (blue)", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig_e3_selective.pdf"); fig.savefig(FIG / "fig_e3_selective.png", dpi=150); plt.close(fig)
# (3) suppression accounting
s = json.load(open(OUT / "diagnosis" / "suppression_summary.json")) if (OUT / "diagnosis" / "suppression_summary.json").exists() else None
if s:
    c = s["counts"]; fig, ax = plt.subplots(figsize=(5.5, 3.2))
    keys = ["supported_suppressed(vs_noscrd)", "unsupported_removed(vs_noscrd)", "supported_added(vs_noscrd)", "unsupported_added(vs_noscrd)", "retained_correct"]
    ax.bar(range(len(keys)), [c[k] / s["n_images"] for k in keys], color=["tab:red", "tab:green", "tab:green", "tab:red", "tab:gray"]); ax.set_xticks(range(len(keys))); ax.set_xticklabels([k.replace("(vs_noscrd)", "").replace("_", "\n") for k in keys], fontsize=6)
    ax.set_ylabel("objects per caption"); ax.set_title(f"Deployed S-CRD vs same checkpoint without S-CRD ({s['n_images']} DEV images)", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_suppression_accounting.pdf"); fig.savefig(FIG / "fig_suppression_accounting.png", dpi=150); plt.close(fig)
print("figures:", sorted(os.listdir(FIG)))
