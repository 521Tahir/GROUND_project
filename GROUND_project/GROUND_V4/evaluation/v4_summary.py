"""Writes the results section of SUMMARY_FOR_AUTHORS.md from the V4 result JSONs (no number is typed by hand).
Usage: python3 GROUND_V4/evaluation/v4_summary.py > GROUND_V4/results/summary_numbers.md"""
import json
R = "/home/tahirahmad/GROUND_project/GROUND_V4/results"
D, P, C = (json.load(open(f"{R}/{f}.json")) for f in ("v4_confirmatory", "v4_posthoc", "v4_cost")); BM = json.load(open(f"{R}/v4_bool_metrics.json"))
f = lambda x: f"{x:.1f}"; ci = lambda c: f"[{c[0]:.1f}, {c[1]:.1f}]"; pv = lambda p: f"{p:.2g}"
H = D["holm"]; print("## Confirmatory hypotheses (Holm-adjusted, alpha = 0.05)\n")
h1 = D["H1"]; print(f"- **H1** GROUND-V4 vs strongest reasoning-only row selected on CAL-CONF (`{h1['against']}`): Δacc = {f(h1['delta'])} pts {ci(h1['ci95'])}, p_holm = {pv(H['H1'])} → {'supported' if H['H1'] < .05 else 'not supported'}.")
h2 = D["H2"]; print(f"- **H2** certified answers: {h2['n_certified']} certified, {h2['errors']} wrong; conditional error {100*h2['realised']:.2f}% vs mean bound {100*h2['mean_bound']:.1f}%, p_holm = {pv(H['H2'])} → {'supported' if H['H2'] < .05 else 'not supported'}; joint P(certified ∧ wrong) = {100*P['H2_joint']['realised']:.2f}% vs {100*P['H2_joint']['mean_bound']:.1f}% (bound conservative).")
h3 = D["H3"]; print(f"- **H3** CEGTR vs B2-CoT (exact-formula counts, 72 definitions): " + "; ".join(f"{m}: CEGTR {h3[m+'_cegtr']['correct']} vs B2-CoT {h3[m+'_b2cot']['correct']} (discordant {h3[m+'_cegtr_vs_'+m+'_b2cot']['cegtr_only']}/{h3[m+'_cegtr_vs_'+m+'_b2cot']['b2cot_only']})" for m in ("qwen25_32b", "qwen3_32b")) + f", p_holm = {pv(H['H3'])} → {'supported' if H['H3'] < .05 else 'not supported'}. TOST vs exact compiler: " + "; ".join(f"{k} Δ {f(v['delta'])} {ci(v['ci90'])} equivalent={v['equivalent_within_1pt']}" for k, v in h3["tost"].items()) + ".")
h4 = D["H4"]["rho_hat_vs_one_world_macro"]; print(f"- **H4** ρ̂ vs ρ = 1 macro-recall Δ = {f(h4['delta'])} {ci(h4['ci95'])}, p_holm = {pv(H['H4'])} → **not supported (opposite direction)**.")
print("- **H5** (descriptive) panel vs formal gold, κ on determinate items: " + ", ".join(f"{k.replace('panel_','')} {v['kappa_determinate']:.2f}" for k, v in D["H5"].items()) + ".\n")
print("## GROUND-V4 by benchmark (TEST) vs best other method by accuracy\n\n| Benchmark | GROUND-V4 acc [95% CI] | best other method | its acc | GROUND − it [95% CI] |\n|---|---|---|---|---|")
for b, mm in P["T1_ci"].items():
    g = mm["GROUND-V4"]; others = {k: v for k, v in mm.items() if k != "GROUND-V4"}
    ex = {k: v for k, v in (P.get("extra_baselines") or {}).get(b, {}).items() if isinstance(v, dict) and v.get("acc") is not None}
    cand = [(v["acc"], k, v.get("ground_minus_method")) for k, v in others.items()] + [(v["acc"], k + " (post-hoc baseline)", None) for k, v in ex.items()]
    if not cand: print(f"| {b} | {f(g['acc'])} {ci(g['ci95'])} | — | — | — |"); continue
    a, k, d = max(cand); print(f"| {b} | {f(g['acc'])} {ci(g['ci95'])} | {k} | {f(a)} | {(f(d['delta']) + ' ' + ci(d['ci95'])) if d else 'n/a'} |")
print(f"\nBool-V4 GROUND-V4 (descriptive): macro-recall {f(BM['macro_recall'])}, coverage {f(BM['coverage'])}, unjustified NO {f(BM['unjustified_no'])}.")
print("\n## Cost (exclusive GPU, 100 TEST images, mean seconds per image)\n\n| Workload | GROUND-V4 | GROUND-V4 w/o detectors | in-context B1 (cached) |\n|---|---|---|---|")
S = C["summary_seconds"]
for w in ("W1", "W2", "W3", "W4"): print(f"| {w} | {S['ground_full'][w]['mean']:.2f} | {S['ground_nodet'][w]['mean']:.2f} | {S['b1_cached'][w]['mean']:.2f} |")
print("\n## PartialMix-W (world gold, 80% UNKNOWN): primary metric is macro-averaged three-state recall (accuracy is secondary)\n\n| Method | macro-recall | acc | coverage |\n|---|---|---|---|")
W = {"GROUND-V4 (rho-hat)": D["partialmix_w"]["rho_hat"], "GROUND-V4 (rho = 1)": D["partialmix_w"]["rho_one"], "WMC (matched coverage)": D["partialmix_w"]["wmc_matched"]}
W.update({k: v for k, v in (D.get("baselines") or {}).get("partialmix_w", {}).items() if isinstance(v, dict) and v.get("macro_recall") is not None})
W.update({k + " (post-hoc)": v for k, v in (P.get("extra_baselines") or {}).get("partialmix_w", {}).items() if isinstance(v, dict) and v.get("macro_recall") is not None})
for k, v in sorted(W.items(), key=lambda kv: -kv[1]["macro_recall"]): print(f"| {k} | {f(v['macro_recall'])} | {f(v['acc'])} | {f(v['coverage'])} |")
