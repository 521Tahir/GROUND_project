"""E45 — latent-space visualisation. Backbone last-layer state h (3584-d) vs GROUND projected box coordinate x (128-d)
at the emitting position of category mentions in teacher-forced COCO captions (DEV images). PCA / t-SNE / UMAP side by
side, coloured by the ontology category; silhouette and 10-NN purity in the ORIGINAL spaces (not the 2-D embeddings).
Writes the quantitative numbers to $GROUND_RESULTS/E45/E45_latent_metrics_s0/metrics.json (R1)."""
import glob, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.eval.harness import git_state
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import umap
S.use(); t0 = time.time()
R = Path(os.environ["GROUND_RESULTS"]); src = sorted(glob.glob(str(R / "E45" / "E45_ground_gx23_latent_n*_s0" / "states.npz")))[-1]
z = np.load(src); h = z["h"].astype(np.float32); x = z["x"].astype(np.float32); lab = z["label"]
cats = ["animal", "vehicle", "person", "furniture", "food"]; col = dict(zip(cats, S.SERIES[:5])); y = np.array([cats.index(l) for l in lab])
rng = np.random.RandomState(0)
# balanced subset for the pictures (person dominates); metrics on both the full and the balanced set
cap = 120; keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:cap] for c in range(len(cats))]); keep.sort()

def knn_purity(X, y, k=10):
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X); idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    return float((y[idx] == y[:, None]).mean())
def sil(X, y): return float(silhouette_score(X, y, metric="cosine"))
metrics = {"source": src, "n_mentions": int(len(y)), "n_balanced": int(len(keep)), "per_category": {c: int((y == i).sum()) for i, c in enumerate(cats)}}
for name, X in (("backbone_h", h), ("ground_x", x)):
    metrics[name] = {"silhouette_cosine_all": sil(X, y), "knn10_purity_all": knn_purity(X, y), "silhouette_cosine_balanced": sil(X[keep], y[keep]), "knn10_purity_balanced": knn_purity(X[keep], y[keep]), "dim": int(X.shape[1])}
# chance level for purity on the balanced set
metrics["knn10_purity_chance_balanced"] = float(np.sum((np.bincount(y[keep]) / len(keep)) ** 2))
metrics["knn10_purity_chance_all"] = float(np.sum((np.bincount(y) / len(y)) ** 2))

fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.6))
for row, (name, X, title) in enumerate((("backbone_h", h, "Qwen2.5-VL last-layer state h (3,584-d)"), ("ground_x", x, "GROUND box coordinate x = Π(h) (128-d)"))):
    Xb = StandardScaler().fit_transform(X[keep]); yb = y[keep]
    embs = [("PCA", PCA(2, random_state=0).fit_transform(Xb)), ("t-SNE", TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Xb)),
            ("UMAP", umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Xb))]
    for colx, (en, E) in enumerate(embs):
        ax = axs[row, colx]
        for c in range(len(cats)):
            mk = yb == c; ax.scatter(E[mk, 0], E[mk, 1], s=11, color=col[cats[c]], alpha=0.8, linewidths=0, label=cats[c])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(en if row == 0 else "", fontsize=9)
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(S.GRID)
        ax.grid(False)
        if colx == 0: ax.set_ylabel(title, fontsize=8.5)
    m = metrics[name]; axs[row, 2].annotate(f"silhouette {m['silhouette_cosine_balanced']:.3f}   10-NN purity {m['knn10_purity_balanced']:.3f}\n(in the original space, balanced subset)", (0.98, 0.02), xycoords="axes fraction", ha="right", va="bottom", fontsize=7.3, color=S.INK2, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=S.GRID, lw=0.5))
axs[0, 0].legend(loc="upper left", fontsize=7.5, markerscale=1.6, handletextpad=0.3, frameon=True, framealpha=0.85, edgecolor=S.GRID)
fig.suptitle(f"Latent states at category mentions (E45): {len(keep)} mentions, ≤{cap} per category, from {metrics['n_mentions']} mentions on 400 DEV COCO images; colour = T-Box category of the mentioned concept", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_latent"))
out = R / "E45" / "E45_latent_metrics_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E45", "model": "analysis_latent_metrics", "benchmark": "latent", "seed": 0, "n": int(len(y)), "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": metrics}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps({k: v for k, v in metrics.items() if k != "source"}, indent=1))
