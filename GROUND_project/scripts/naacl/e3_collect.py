"""Collect E3 axiom-intervention runs ($GROUND_RESULTS/E3/*/metrics.json) into experiments/E3_axiom_intervention/{results.md,metrics.csv,metrics.json}."""
import json, glob, os, csv, statistics as st, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"]); out = RUN_ROOT / "experiments" / "E3_axiom_intervention"; out.mkdir(parents=True, exist_ok=True)
runs = sorted(glob.glob(str(R / "E3" / "E3_*_axiom_intervention_*" / "metrics.json")))
rows, lines, allm = [], [], {}
for f in runs:
    d = json.load(open(f)); m = d["metrics"]; man = d["manifest"]; allm[man["run_id"]] = d
    lines.append(f"## {man['run_id']} (seed {man['seed']}, {m['n_images']} images, {m['n_claim_rows']} claim rows, wall {man['wall_s']/60:.0f} min)")
    lines.append(f"restoration identical to T0: **{m['restoration_identical']}**; captions changed under T_rel: {100*m['caption_changed_rate_T_rel']:.1f}%, under T_irr: {100*m['caption_changed_rate_T_irr']:.1f}%")
    lines.append(""); lines.append("| claim kind | n | condition | flip rate % | acc T0 % | acc cond % | mean ΔP(yes) | mean |ΔP| | mean Δ log-odds (pre-fusion) | n with claim branch |"); lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for kind, stt in m["claims"].items():
        for cond in ("T_rel", "T_irr", "T_noop", "T_rest"):
            c = stt.get(cond)
            if not c: continue
            fmt = lambda x, nd=3: "n/a" if x is None else f"{x:.{nd}f}"
            lines.append(f"| {kind} | {c['n']} | {cond} | {100*c['flip_rate']:.1f} | {100*c['acc_T0']:.1f} | {100*c['acc_cond']:.1f} | {fmt(c['mean_dP_yes'])} | {fmt(c['mean_abs_dP_yes'])} | {fmt(c['mean_dlogodds_prefusion'])} | {c['n_with_claim_branch']} |")
            rows.append({"experiment": "E3", "seed": man["seed"], "kind": kind, "condition": cond, "n": c["n"], "flip_rate": c["flip_rate"], "acc_T0": c["acc_T0"], "acc_cond": c["acc_cond"], "mean_dP_yes": c["mean_dP_yes"], "mean_abs_dP_yes": c["mean_abs_dP_yes"], "mean_dlogodds_prefusion": c["mean_dlogodds_prefusion"], "source": f})
    lines.append(""); lines.append("| caption condition | n | dep-ancestor mention % | C mention % | coexist mention % | COCO-gold retention % | words |"); lines.append("|---|---|---|---|---|---|---|")
    for cond, c in m["captions"].items():
        lines.append(f"| {cond} | {c['n']} | {100*c['dep_mention_rate']:.1f} | {100*c['C_mention_rate']:.1f} | {('n/a' if c['coexist_mention_rate'] is None else f'{100*c[chr(99)+chr(111)+chr(101)+chr(120)+chr(105)+chr(115)+chr(116)+chr(95)+chr(109)+chr(101)+chr(110)+chr(116)+chr(105)+chr(111)+chr(110)+chr(95)+chr(114)+chr(97)+chr(116)+chr(101)]:.1f}')} | {100*c['gold_retention']:.1f} | {c['mean_words']:.1f} |")
    lines.append(""); lines.append("Closure verification per concept: " + "; ".join(f"{k}: anc {v['anc_C_T0']}→{v['anc_C_T_rel']} (D entailed {v['D_entailed_T0']}→{v['D_entailed_T_rel']}), U*={v['U_star']} (closure of C unchanged: {v['closure_C_unchanged_irr']}), noop edge: {v['noop_edge']}" for k, v in m["closure_verification"].items())); lines.append("")
txt = "\n".join(lines); print(txt)
(out / "results.md").write_text("# E3 — targeted axiom intervention (fixed geometry, symbolic channel; DEV images)\n\n" + txt + "\nA null intervention effect is a legitimate result; challenge results are separate from benchmark averages.\n")
json.dump(allm, open(out / "metrics.json", "w"), indent=1, default=str)
if rows:
    with open(out / "metrics.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
