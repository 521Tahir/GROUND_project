"""E53/E24 — qualitative panels from the E24 POPE analysis rows (deployed GROUND-X vs backbone) and the E19/E03 captions.
  fig_qual_pope      8 POPE cases: 5 where GROUND corrects the backbone, 1 both wrong, 2 failure cases where GROUND breaks a
                     correct answer. Each panel: image + ABox entities of the queried concept and of the conflicting entities,
                     the claim, T-Box ancestors, ê, LM margin m, fused P(yes). Selection: first rows per outcome in file order
                     (no cherry-picking by image); the per-outcome counts are printed in the caption.
  fig_qual_captions  4 caption cases: 2 where a backbone-hallucinated COCO object disappears under GROUND, 2 where GROUND
                     hallucinates an object the backbone did not (failure). Counts over the 500 test images in the caption.
"""
import io, json, os, sys, textwrap, zipfile
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(__file__)); import style as S
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.chair import extract_coco_objects
S.use()
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"])
os.environ.setdefault("HF_DATASETS_OFFLINE", "1"); os.environ.setdefault("HF_HUB_OFFLINE", "1")

def pope_rows():
    d = R / "E24" / os.environ.get("E24_RUN", "E24_gx23c_pope_analysis_s0")      # v4.2.6 corrected-runtime records (G06)
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]; globals()["E24_DIR"] = d
    import datasets as hf; ds = hf.load_dataset("lmms-lab/POPE", split="test")
    return rows, ds

def draw_pope(ax_img, ax_txt, r, ds, tag):
    img = ds[int(r["id"].split("/")[1])]["image"].convert("RGB"); W, H = img.size; ax_img.imshow(img); ax_img.axis("off")
    q = r["concept"]; conflicts = {c["entity"] for c in r.get("disjoint_conflicts", [])[:3]}
    for e in r["entities"]:
        if e["concept"] == q or e["concept"] in conflicts:
            x0, y0, x1, y1 = e["bbox"]; colr = S.GROUND if e["concept"] == q else S.DIV_NEG
            ax_img.add_patch(Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, edgecolor=colr, lw=1.2))
            ax_img.annotate(f"{e['concept']} {e['prob']:.2f}", (x0 * W, y0 * H), xytext=(1, -1), textcoords="offset points", fontsize=5.8, color="white", va="top", bbox=dict(boxstyle="square,pad=0.12", fc=colr, ec="none"))
    ok_g = (r["ground_rerun"].lower().startswith("y")) == r["gold"]; ok_b = (r["backbone"].lower().startswith("y")) == r["gold"]
    ax_img.set_title(f"{tag} · “{q}?”", fontsize=7.8, loc="left", pad=3)
    ax_txt.axis("off"); anc = ", ".join(r["ancestors"][:3]) if r.get("ancestors") else "–"
    lines = [("gold", "yes" if r["gold"] else "no", S.INK), ("backbone", r["backbone"].lower() + (" ✓" if ok_b else " ✗"), S.BACKBONE), ("GROUND-X", r["ground_rerun"].lower() + (" ✓" if ok_g else " ✗"), S.GROUND),
             ("claim", f"∃e. {q}(e)", S.INK2), ("T-Box", f"{q} ⊑ {anc}", S.INK2), ("evidence ê", f"{r['e_hat']:.2f}  (LM margin m = {r['m']:+.2f})", S.INK2), ("P(yes)", f"{r['p_yes']:.2f}", S.INK2)]
    if r.get("disjoint_conflicts"):
        c = max(r["disjoint_conflicts"], key=lambda z: z.get("raw_conflict", z["conflict"]))
        if "raw_conflict" in c:     # v4.2.6 records: Eq. (7) raw conflict ∈ [0,1] with the maximising disjoint concept
            lines.append(("conflict", f"{q} ⊓ {c['conflicting_concept']} ⊑ ⊥ on e{c['entity_id']} ({c['entity']}): raw {c['raw_conflict']:.2f}", S.DIV_NEG))
            if r.get("claim_lambda") is not None: lines.append(("claim term", f"λ_c·min_k conflict = {r['claim_lambda']:.1f}×{r['claim_raw_conflict']:.2f} = {r['claim_weighted_conflict']:.2f}", S.DIV_NEG))
        else:                       # legacy (v≤4.2.5) records: summed evidence mass, NOT Eq. (7)
            lines.append(("conflict", f"{q} ⊓ {c['entity']} ⊑ ⊥ LEGACY summed mass {c['conflict']:.2f}", S.DIV_NEG))
    for k, (lab, val, colr) in enumerate(lines):
        ax_txt.text(0.0, 1.0 - 0.115 * k, f"{lab}:", fontsize=6.4, color=S.INK2, va="top", transform=ax_txt.transAxes)
        ax_txt.text(0.34, 1.0 - 0.115 * k, textwrap.shorten(val, 50), fontsize=6.4, color=colr, va="top", transform=ax_txt.transAxes, fontweight="bold" if lab in ("backbone", "GROUND-X") else "normal")

def fig_qual_pope():
    rows, ds = pope_rows()
    by = {o: [r for r in rows if r["outcome"] == o] for o in ("fixed", "broken", "both_wrong")}
    picks = [(r, "corrected") for r in by["fixed"][:5]] + [(r, "both wrong") for r in by["both_wrong"][:1]] + [(r, "failure") for r in by["broken"][:2]]
    fig = plt.figure(figsize=(11, 6.6)); gs = fig.add_gridspec(4, 4, height_ratios=[1.5, 0.95, 1.5, 0.95], hspace=0.12, wspace=0.08)
    for k, (r, tag) in enumerate(picks):
        rr, cc = (k // 4) * 2, k % 4; draw_pope(fig.add_subplot(gs[rr, cc]), fig.add_subplot(gs[rr + 1, cc]), r, ds, tag)
    n = {o: len(v) for o, v in by.items()}; n["both_right"] = len(rows) - sum(n.values())
    fig.suptitle(f"POPE qualitative cases ({E24_DIR.name}, seed 0, n={len(rows)}): GROUND-X corrects the backbone on {n['fixed']} questions, breaks {n['broken']}, both wrong on {n['both_wrong']}, both right on {n['both_right']}.\n"
                 "Boxes: ABox entities of the queried concept (blue) and of disjoint conflicting entities (red). conflict = Eq. (7) raw score ∈ [0, 1] on the named entity (maximising disjoint concept D); λ_c·min_k conflict is the claim-fusion term (Eq. 14).", x=0.01, ha="left", fontsize=7.8, fontweight="bold")
    return S.save(fig, "fig_qual_pope")

def fig_qual_captions():
    g = {json.loads(l)["image_id"]: json.loads(l) for l in open(R / "E19" / "E19_ground_gx23_captions_n500_s0" / "predictions.jsonl")}
    q = {json.loads(l)["image_id"]: json.loads(l) for l in open(R / "E03" / "E03_qwen2_5_vl_7b_captions_n500_s0" / "predictions.jsonl")}
    zf = zipfile.ZipFile(D / "coco" / "val2014.zip"); fixed, broken, both, none = [], [], 0, 0
    for i in sorted(set(g) & set(q)):
        gold = set(g[i]["gold_objects"]); hq = extract_coco_objects(q[i]["caption"]) - gold; hg = extract_coco_objects(g[i]["caption"]) - gold
        if hq and not hg: fixed.append((i, hq, hg))
        elif hg and not hq: broken.append((i, hq, hg))
        elif hg and hq: both += 1
        else: none += 1
    picks = [(x, "corrected") for x in fixed[:2]] + [(x, "failure") for x in broken[:2]]
    fig = plt.figure(figsize=(11, 5.4)); gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.5, 1, 1.5], hspace=0.18, wspace=0.04)
    def snippet(text, objs, n=330):
        t = " ".join(text.split()); out = t[:n] + ("…" if len(t) > n else "")
        return out
    for k, ((i, hq, hg), tag) in enumerate(picks):
        rr, cc = k // 2, (k % 2) * 2; ax = fig.add_subplot(gs[rr, cc]); img = plt.imread(io.BytesIO(zf.read(f"val2014/COCO_val2014_{i:012d}.jpg")), format="jpg"); ax.imshow(img); ax.axis("off"); ax.set_anchor("N")
        ax.set_title(f"{tag} · COCO {i}", fontsize=7.8, loc="left", pad=3); at = fig.add_subplot(gs[rr, cc + 1]); at.axis("off")
        at.text(0, 1.0, "backbone" + (f"  — hallucinated: {', '.join(sorted(hq))}" if hq else "  — no hallucinated object"), fontsize=6.8, color=S.BACKBONE, fontweight="bold", va="top", transform=at.transAxes)
        at.text(0, 0.94, textwrap.fill(snippet(q[i]["caption"], hq), 66), fontsize=6.1, color=S.INK, va="top", transform=at.transAxes, linespacing=1.15)
        at.text(0, 0.52, "GROUND-X" + (f"  — hallucinated: {', '.join(sorted(hg))}" if hg else "  — no hallucinated object"), fontsize=6.8, color=S.GROUND, fontweight="bold", va="top", transform=at.transAxes)
        at.text(0, 0.46, textwrap.fill(snippet(g[i]["caption"], hg), 66), fontsize=6.1, color=S.INK, va="top", transform=at.transAxes, linespacing=1.15)
        at.text(0, 0.0, "gold COCO objects: " + ", ".join(sorted(set(g[i]["gold_objects"]))), fontsize=6.0, color=S.INK2, va="bottom", transform=at.transAxes)
    fig.suptitle(f"Caption qualitative cases (CHAIR object sets, 500 COCO test images, seed 0): GROUND-X removes every backbone-hallucinated object on {len(fixed)} images, "
                 f"introduces one on {len(broken)}, both hallucinate on {both}, neither on {none}.", x=0.01, ha="left", fontsize=8, fontweight="bold")
    return S.save(fig, "fig_qual_captions")

if __name__ == "__main__":
    for fn in (fig_qual_pope, fig_qual_captions):
        try: print(fn())
        except Exception as e:
            import traceback; traceback.print_exc()
