"""Figures from result JSON only: fig_onto_robustness.pdf (corruption/coverage dose-response) and fig_onto_scaling.pdf."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"
agg = json.load(open(O + "/ROBUSTNESS.json")); fs = {s: json.load(open(O + f"/FIVE_SEED_RESULTS{s}.json")) for s in ("", "_o2")}
def base(sfx, m): return next(r["acc"] for r in fs[sfx] if r["ontology"] == "user" and r["method"].startswith(m))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for k, (kind, xl) in enumerate((("corruption", r"member corruption $\rho$"), ("coverage", r"member coverage $\kappa$"))):
    for o, sfx, col, mk in (("o1", "", "#2a6fdb", "o"), ("o2", "_o2", "#d9822b", "s")):
        r = sorted([a for a in agg if a["ontology"] == o and a["kind"] == kind], key=lambda a: a["level"])
        x = [a["level"] for a in r]; y = [a["acc"] for a in r]; e = [a["acc_sd"] for a in r]
        ax[k].errorbar(x, y, yerr=e, color=col, marker=mk, ms=5, lw=2, capsize=2, label=f"GROUND-ONTO ({o})")
        ax[k].axhline(base(sfx, "B1 compiled"), color=col, ls="--", lw=1, label=f"best baseline, B1-compiled ({o})")
    ax[k].set_xlabel(xl); ax[k].grid(alpha=.3)
ax[0].set_ylabel("TEST accuracy (%)"); ax[0].legend(fontsize=7, loc="lower left"); fig.tight_layout(); fig.savefig(W + "/figures/fig_onto_robustness.pdf"); fig.savefig(W + "/figures/fig_onto_robustness.png", dpi=200)
sc = json.load(open(O + "/SCALING.json"))["scaling"]
fig, ax = plt.subplots(figsize=(4, 3)); n = [r["n_categories"] for r in sc]
ax.loglog(n, [r["compile_s"] for r in sc], marker="o", lw=2, color="#2a6fdb", label="compile all categories (s)")
ax.loglog(n, [r["decision_us_per_question"] * 1e-6 for r in sc], marker="s", lw=2, color="#d9822b", label="decision per question (s)")
ax.set_xlabel("ontology size (categories)"); ax.set_ylabel("CPU time (s)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7); fig.tight_layout()
fig.savefig(W + "/figures/fig_onto_scaling.pdf"); fig.savefig(W + "/figures/fig_onto_scaling.png", dpi=200); print("ok")
