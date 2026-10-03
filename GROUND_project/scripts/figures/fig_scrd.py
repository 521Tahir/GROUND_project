"""E49 — decoder probability shift under S-CRD (config B) on 60 DEV captions. Each penalty event records the token, its
concept, p_before / p_after and whether the concept's COCO object is in the gold annotation of the image."""
import glob, json, os, sys, textwrap
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use(); R = Path(os.environ["GROUND_RESULTS"])


def annotate_event(e):
    """Figure-3 annotation of one S-CRD trace record. Raw conflict is Eq. (7) (∈ [0,1]); the decoding penalty is
    Eq. (13): γ_v·[τ−ê]_+ + γ_O·conflict. Records from the legacy (v≤4.2.5, summed) runtime carry only `conflict`/`pen`."""
    if "raw_conflict" in e:
        return (f"p {e['p_before']:.2f} → {e['p_after']:.2f}; ê={e['e_hat']:.2f}; raw conflict {e['raw_conflict']:.2f} (D = {e.get('conflicting_concept_name', e.get('conflicting_concept', '–'))})\n"
                f"   γ_O·conflict = {e['weighted_conflict_penalty']:.2f}; total penalty {e['total_decoding_penalty']:.2f}")
    return f"p {e['p_before']:.2f} → {e['p_after']:.2f}; penalty {e['pen']:.2f}; ê={e.get('e_hat', float('nan')):.2f}; LEGACY summed conflict mass {e['conflict']:.2f}"
def main(run_glob=os.environ.get("E49_RUN", "E49_ground_gx23*_scrd_trace_n*_s0")):
    global d, m, ev_all, ev
    d = Path(sorted(glob.glob(str(R / "E49" / run_glob)))[-1]); m = json.load(open(d / "metrics.json"))["metrics"]
    ev_all = [dict(e, image_id=r["image_id"]) for r in map(json.loads, open(d / "trace.jsonl")) for e in r["events"]]
    TH = 0.05   # the span penalty is applied to every braked vocabulary token at every step; the figure keeps the tokens that were actually in contention
    ev = [e for e in ev_all if e["p_before"] >= TH]
    pb = np.array([e["p_before"] for e in ev]); pa = np.array([e["p_after"] for e in ev]); ing = np.array([e.get("in_gold") for e in ev], dtype=object)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    ax = axs[0]; ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls="--")
    for flag, lab, colr, zo in ((None, "not a COCO object (uncheckable)", S.MUTED, 1), (True, "COCO object present in gold", S.SEQ[4], 2), (False, "COCO object absent from gold (hallucination)", S.DIV_NEG, 3)):
        mk = np.array([x is flag for x in ing]); ax.scatter(pb[mk], pa[mk], s=12 if flag is not None else 5, color=colr, alpha=0.75 if flag is not None else 0.35, linewidths=0, label=f"{lab} (n={mk.sum()})", zorder=zo)
    ax.set_xlabel("P(token) before S-CRD"); ax.set_ylabel("P(token) after S-CRD"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.legend(fontsize=6.3, loc="upper left"); ax.set_title("Contested tokens: P before vs after", fontsize=8.5)
    ax = axs[1]; dp = pb - pa
    for flag, colr in ((False, S.DIV_NEG), (True, S.SEQ[4])):
        mk = np.array([x is flag for x in ing])
        if mk.sum(): ax.hist(dp[mk], bins=30, range=(dp.min(), dp.max()), color=colr, alpha=0.65, label="absent" if flag is False else "present")
    ax.set_xlabel("Δp = p_before − p_after"); ax.set_ylabel("events"); ax.legend(fontsize=7); ax.set_title(f"Δp on COCO-checkable tokens\nmean {dp.mean():.3f}, median {np.median(dp):.3f} (all contested)", fontsize=8.5)
    ax = axs[2]; ax.axis("off"); ax.set_title("Largest drops among tokens absent from gold", fontsize=8.5, loc="left")
    ex = sorted([e for e in ev if e.get("in_gold") is False], key=lambda e: -(e["p_before"] - e["p_after"]))[:7]
    for k, e in enumerate(ex):
        ax.text(0, 0.95 - 0.135 * k, f"“{e['token_str'].strip()}” → {e['concept_name']}  (COCO {e['image_id']})", fontsize=7.2, va="top", transform=ax.transAxes, color=S.INK)
        ax.text(0, 0.95 - 0.135 * k - 0.05, annotate_event(e), fontsize=6.4, linespacing=1.2, va="top", transform=ax.transAxes, color=S.INK2)
    abs_c = sum(1 for e in ev if e.get("in_gold") is False); chk = sum(1 for e in ev if e.get("in_gold") is not None)
    fig.suptitle(f"S-CRD probability shift ({d.name}; METHODOLOGY v4.2.6, conflict = Eq. 7 raw maximum ∈ [0,1]). {m['n_images']} DEV captions, {m['n_penalty_events']:,} penalty applications,\n"
                 f"{len(ev):,} on tokens with p_before ≥ {TH}; of the {chk} COCO-checkable contested tokens {100*abs_c/max(chk,1):.0f}% name an object absent from the gold annotation. Penalty = γ_v·[τ−ê]_+ + γ_O·conflict (Eq. 13).", x=0.01, ha="left", fontsize=8.2, fontweight="bold")
    print(S.save(fig, "fig_scrd"))
    import hashlib, time
    from datetime import datetime, timezone
    sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.eval.harness import git_state
    t0 = time.time(); pres = sum(1 for e in ev if e.get("in_gold") is True)
    by = {}
    for e in ev:
        if e.get("in_gold") is None: continue
        by.setdefault(e["concept_name"], [0, 0]); by[e["concept_name"]][0 if e["in_gold"] is False else 1] += 1
    metrics = {"source": str(d), "contested_threshold_p_before": TH, "n_penalty_applications": m["n_penalty_events"], "n_contested": len(ev), "n_contested_coco_checkable": chk, "n_absent_from_gold": abs_c, "n_present_in_gold": pres,
               "frac_absent_among_checkable": abs_c / max(chk, 1), "mean_drop_contested": float(dp.mean()), "median_drop_contested": float(np.median(dp)),
               "mean_drop_absent": float(np.mean([e["p_before"] - e["p_after"] for e in ev if e.get("in_gold") is False])) if abs_c else None, "mean_drop_present": float(np.mean([e["p_before"] - e["p_after"] for e in ev if e.get("in_gold") is True])) if pres else None,
               "top_present_concepts": sorted(((k, v[1]) for k, v in by.items()), key=lambda kv: -kv[1])[:10], "top_absent_concepts": sorted(((k, v[0]) for k, v in by.items()), key=lambda kv: -kv[1])[:10]}
    out = R / "E49" / "E49_scrd_contested_stats_s0"; out.mkdir(parents=True, exist_ok=True)
    man = {"run_id": out.name, "exp": "E49", "model": "analysis_scrd_contested", "benchmark": "captions_dev", "seed": 0, "n": len(ev), "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
    js = json.dumps({"manifest": man, "metrics": metrics}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
