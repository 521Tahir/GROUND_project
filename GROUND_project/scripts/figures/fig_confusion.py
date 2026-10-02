"""E52 — router concept confusion at the emitting position (q−1), from the E37 audit v4 router_pairs.jsonl.
Concepts are collapsed to coarse T-Box categories via the ⊑ closure (first matching category in a fixed list; 'other'
otherwise). Left: row-normalised confusion between the mentioned concept's category and the top-1 routed concept's
category. Right: top-1 / top-5 / top-8 exact-concept accuracy per mentioned category (counts in labels)."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.ontology.store import TBox
S.use(); R = Path(os.environ["GROUND_RESULTS"]); CK = Path(os.environ["GROUND_CKPT"])
d = sorted(glob.glob(str(R / "E37" / "E37_ground_gx23_grounding_audit_n*_s0")))[-1]
pairs = [json.loads(l) for l in open(Path(d) / "router_pairs.jsonl")]
tb = TBox.load(CK / "geometry_v23_s0" / "tbox_train_pruned.json"); up = tb.sub_closure(); c2i = tb.c2i
CATS = ["person", "animal", "vehicle", "food", "furniture", "clothing", "container", "plant", "structure", "device", "body part"]
cat_ids = {c: c2i[c] for c in CATS if c in c2i}
def cat_of(c):
    anc = up.get(c, set()) | {c}
    for k, v in cat_ids.items():
        if v in anc: return k
    return "other"
labs = list(cat_ids) + ["other"]; n = len(labs); M = np.zeros((n, n)); acc = {k: [0, 0, 0, 0] for k in labs}
for p in pairs:
    a, b = cat_of(p["mention"]), cat_of(p["topk"][0]); M[labs.index(a), labs.index(b)] += 1
    r = acc[a]; r[3] += 1; r[0] += p["topk"][0] == p["mention"]; r[1] += p["mention"] in p["topk"][:5]; r[2] += p["mention"] in p["topk"][:8]
keep = [i for i, k in enumerate(labs) if acc[k][3] >= 20]; labs_k = [labs[i] for i in keep]; Mk = M[np.ix_(keep, keep)]; Mn = Mk / np.maximum(Mk.sum(1, keepdims=True), 1)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]; cmap = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#ffffff"] + list(S.SEQ[:5])); im = ax.imshow(Mn, cmap=cmap, vmin=0, vmax=1)
for i in range(len(keep)):
    for j in range(len(keep)):
        if Mn[i, j] >= 0.02: ax.text(j, i, f"{100*Mn[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if Mn[i, j] > 0.55 else S.INK)
ax.set_xticks(range(len(keep))); ax.set_xticklabels(labs_k, rotation=35, ha="right"); ax.set_yticks(range(len(keep))); ax.set_yticklabels([f"{k} (n={acc[k][3]})" for k in labs_k])
ax.set_xlabel("category of the top-1 routed concept"); ax.set_ylabel("category of the mentioned concept"); ax.set_title("Router confusion at q−1 (row %)", fontsize=9); ax.grid(False); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02); cb.set_label("row-normalised share", fontsize=7.5); cb.ax.tick_params(labelsize=7)
ax = axs[1]; y = np.arange(len(keep))[::-1]; w = 0.26
for off, (lab, idx, col) in zip((-w, 0, w), (("top-1", 0, S.SEQ[4]), ("top-5", 1, S.SEQ[2]), ("top-8 (deployed k)", 2, S.SEQ[1]))):
    vals = [100 * acc[k][idx] / acc[k][3] for k in labs_k]; ax.barh(y + off, vals, height=w, color=col, label=lab)
    for yi, v in zip(y + off, vals): ax.annotate(f"{v:.0f}", (v, yi), xytext=(2, 0), textcoords="offset points", va="center", fontsize=6.5, color=S.INK2)
ax.set_yticks(y); ax.set_yticklabels(labs_k); ax.set_xlabel("exact-concept routing accuracy (%)"); ax.set_xlim(0, 108); ax.legend(loc="lower right", fontsize=7.5); ax.grid(axis="y", visible=False); ax.set_title("Exact-concept accuracy by category", fontsize=9)
tot = [sum(acc[k][i] for k in labs) for i in range(4)]
fig.suptitle(f"Concept router diagnostics (E52 / E37 audit v4; {tot[3]:,} mention tokens on 500 DEV captions): top-1 {100*tot[0]/tot[3]:.1f}%, top-5 {100*tot[1]/tot[3]:.1f}%, top-8 {100*tot[2]/tot[3]:.1f}% exact-concept accuracy overall", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_confusion"))
# E52 metrics JSON (R1): per-category exact accuracies and the row-normalised confusion
import hashlib, time
from datetime import datetime, timezone
from ground.eval.harness import git_state
t0 = time.time(); out = R / "E52" / "E52_router_confusion_s0"; out.mkdir(parents=True, exist_ok=True)
metrics = {"source_audit": d, "n_mention_tokens": tot[3], "top1_acc": tot[0] / tot[3], "top5_acc": tot[1] / tot[3], "top8_acc": tot[2] / tot[3], "categories": labs,
           "per_category": {k: {"n": acc[k][3], "top1": acc[k][0] / max(acc[k][3], 1), "top5": acc[k][1] / max(acc[k][3], 1), "top8": acc[k][2] / max(acc[k][3], 1)} for k in labs},
           "confusion_row_norm": {a: {b: float(M[i, j] / max(M[i].sum(), 1)) for j, b in enumerate(labs)} for i, a in enumerate(labs)},
           "confusion_counts": {a: {b: int(M[i, j]) for j, b in enumerate(labs)} for i, a in enumerate(labs)}}
man = {"run_id": out.name, "exp": "E52", "model": "analysis_router_confusion", "benchmark": "router", "seed": 0, "n": tot[3], "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": metrics}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps({k: metrics["per_category"][k] for k in labs}, indent=0)); print({a: {b: round(v, 2) for b, v in r.items() if v >= 0.1} for a, r in metrics["confusion_row_norm"].items()})
