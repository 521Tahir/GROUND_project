"""E49 — decoder probability shift under S-CRD (config B) on 60 DEV captions. Each penalty event records the token, its
concept, p_before / p_after and whether the concept's COCO object is in the gold annotation of the image."""
import glob, json, os, sys, textwrap
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use(); R = Path(os.environ["GROUND_RESULTS"])
d = Path(sorted(glob.glob(str(R / "E49" / "E49_*_s0")))[-1]); m = json.load(open(d / "metrics.json"))["metrics"]
ev_all = [dict(e, image_id=r["image_id"]) for r in map(json.loads, open(d / "trace.jsonl")) for e in r["events"]]
TH = 0.05   # the span penalty is applied to every braked vocabulary token at every step; the figure keeps the tokens that were actually in contention
ev = [e for e in ev_all if e["p_before"] >= TH]
pb = np.array([e["p_before"] for e in ev]); pa = np.array([e["p_after"] for e in ev]); ing = np.array([e.get("in_gold") for e in ev], dtype=object)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1, 1, 1.3]})
ax = axs[0]; ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls="--")
for flag, lab, colr in ((False, "COCO object absent from gold (hallucination)", S.DIV_NEG), (True, "COCO object present in gold", S.SEQ[4]), (None, "not a COCO object (uncheckable)", S.MUTED)):
    mk = np.array([x is flag for x in ing]); ax.scatter(pb[mk], pa[mk], s=12, color=colr, alpha=0.7, linewidths=0, label=f"{lab} (n={mk.sum()})")
ax.set_xlabel("P(token) before S-CRD"); ax.set_ylabel("P(token) after S-CRD"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.legend(fontsize=6.3, loc="upper left"); ax.set_title("Penalised tokens: probability before vs after", fontsize=8.5)
ax = axs[1]; dp = pb - pa
for flag, colr in ((False, S.DIV_NEG), (True, S.SEQ[4])):
    mk = np.array([x is flag for x in ing])
    if mk.sum(): ax.hist(dp[mk], bins=30, range=(dp.min(), dp.max()), color=colr, alpha=0.65, label="absent" if flag is False else "present")
ax.set_xlabel("Δp = p_before − p_after"); ax.set_ylabel("events"); ax.legend(fontsize=7); ax.set_title(f"Drop on contested tokens: mean {dp.mean():.3f}, median {np.median(dp):.3f}", fontsize=8.5)
ax = axs[2]; ax.axis("off"); ax.set_title("Examples (largest drops; absent from gold)", fontsize=8.5, loc="left")
ex = sorted([e for e in ev if e.get("in_gold") is False], key=lambda e: -(e["p_before"] - e["p_after"]))[:7]
for k, e in enumerate(ex):
    fact = f"ê={e.get('e_hat', float('nan')):.2f}" + (f", conflict {e['conflict']:.2f}" if e.get("conflict") is not None else "")
    ax.text(0, 0.95 - 0.135 * k, f"“{e['token_str'].strip()}” → {e['concept_name']}  (COCO {e['image_id']})", fontsize=7.2, va="top", transform=ax.transAxes, color=S.INK)
    ax.text(0, 0.95 - 0.135 * k - 0.055, f"p {e['p_before']:.2f} → {e['p_after']:.2f}; penalty {e['pen']:.2f}; {fact}", fontsize=6.6, va="top", transform=ax.transAxes, color=S.INK2)
abs_c = sum(1 for e in ev if e.get("in_gold") is False); chk = sum(1 for e in ev if e.get("in_gold") is not None)
fig.suptitle(f"S-CRD probability shift (E49; {m['n_images']} DEV captions, {m['n_penalty_events']:,} penalty applications, {len(ev):,} on tokens with p_before ≥ {TH}; of the {chk} COCO-checkable contested tokens {100*abs_c/max(chk,1):.0f}% name an object absent from the gold annotation)", x=0.01, ha="left", fontsize=8.2, fontweight="bold")
print(S.save(fig, "fig_scrd"))
