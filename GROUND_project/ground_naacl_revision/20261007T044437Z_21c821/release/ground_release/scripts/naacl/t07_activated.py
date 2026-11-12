"""Table 7 — activated-constraint diagnostics recomputed from the saved E36 per-run metrics JSON
(one record per method × seed; captions n=500; strict extractor; T_held v23c minus axioms entailed
by T_train). Reports BOTH conventions explicitly:
  R_perp(mean-of-ratios)  = mean over runs of (V_perp_run / Opp_run)        [what Table XX printed]
  R_perp(ratio-of-means)  = 100 * mean(V_perp) / mean(Opp)                   [what the PDF caption claims]
Also: opportunity eligibility (disj_eligible_frac) is NOT the Table-6 full-link eligibility.
"""
import json, os, glob, statistics as st, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
ROWS = [("Qwen2.5-VL-7B (frozen backbone)", "qwen2_5_vl_7b"), ("VCD", "vcd"), ("OPERA", "opera"), ("SPIN", "spin"), ("MR-MKG", "mrmkg"),
        ("KG/Ontology-RAG", "kg_rag"), ("Post-hoc DL verifier", "posthoc_verifier"), ("ASD/AOD (DEV direction)", "aod"), ("VTI (port)", "vti"),
        ("GROUND-X v2.3 legacy conflict (v4.2.5, ground_gx23)", "ground_gx23"), ("GROUND-X v2.3 deployed v4.2.7 config B (ground_gx23c8)", "ground_gx23c8"),
        ("  shuffled ontology (control)", "ground_gx23_shuffled"), ("  random geometry (control)", "ground_gx23_random"), ("  w/o S-CRD", "ground_gx23_noscrd"),
        ("  no T-Box reasoning (E29)", "ground_gx23_notbox"), ("  LoRA-only (E35)", "ground_e35_lora_only"), ("  write-back (E35)", "ground_e35_writeback")]
def runs(method):
    out = {}
    for exp in ("E36", "E36b"):
        for f in glob.glob(str(R / exp / f"{exp}_{method}_heldact_n500_s*" / "metrics.json")):
            d = json.load(open(f)); s = d["manifest"]["seed"]
            out.setdefault(s, (d["metrics"], f, d["manifest"].get("source_run")))
    return out
def ms(v): return (st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v))
records, table = [], []
for label, m in ROWS:
    rr = runs(m)
    if not rr: table.append({"method": label, "key": m, "n_runs": 0}); continue
    V = [x[0]["disj_violations"] for x in rr.values()]; O = [x[0]["disj_assertion_opportunities"] for x in rr.values()]
    per = [100 * v / o if o else None for v, o in zip(V, O)]
    row = {"method": label, "key": m, "n_runs": len(rr), "seeds": sorted(rr), "n_captions": [x[0]["n"] for x in rr.values()][0],
           "elig_pct": ms([100 * x[0]["disj_eligible_frac"] for x in rr.values()]), "opp": ms(O), "viol": ms(V),
           "R_mean_of_ratios": ms([p for p in per if p is not None]), "R_ratio_of_means": 100 * st.mean(V) / st.mean(O),
           "cons_given_elig_pct": ms([100 * x[0]["disj_consistency_given_eligible"] for x in rr.values()]),
           "A_disj_axioms_activated": ms([x[0]["disj_axioms_activated"] for x in rr.values()]), "A_sub_isa_activated": ms([x[0]["sub_activated_isa"] for x in rr.values()]),
           "opp_per_output": ms([x[0]["disj_assertion_opportunities"] / x[0]["n"] for x in rr.values()]),
           "sources": [x[1] for x in rr.values()], "caption_runs": [x[2] for x in rr.values()]}
    table.append(row)
    for s, (mm, f, src) in sorted(rr.items()):
        for k in ("disj_eligible_frac", "disj_assertion_opportunities", "disj_violations", "disj_violation_rate_per_opportunity", "disj_consistency_given_eligible", "disj_axioms_activated", "sub_activated_isa", "n"):
            records.append({"experiment": "T07", "variant": m, "seed": s, "metric": k, "value": mm[k], "n_captions": mm["n"], "source": f, "caption_run": src})
def f(t, nd=1): return f"{t[0]:.{nd}f}±{t[1]:.{nd}f}({t[2]})" if isinstance(t, tuple) else str(t)
lines = [f"{'Method':52s}{'Elig%':>14s}{'Opp.':>18s}{'V⊥':>14s}{'R⊥ mean-of-ratios %':>22s}{'R⊥ ratio-of-means %':>22s}{'C⊥|elig %':>14s}{'A⊥':>12s}{'A⊑':>12s}{'Opp/output':>14s}"]
for r in table:
    if r["n_runs"] == 0: lines.append(f"{r['method']:52s}{'no E36 run':>14s}"); continue
    lines.append(f"{r['method']:52s}{f(r['elig_pct']):>14s}{f(r['opp']):>18s}{f(r['viol']):>14s}{f(r['R_mean_of_ratios'],2):>22s}{r['R_ratio_of_means']:>22.3f}{f(r['cons_given_elig_pct']):>14s}{f(r['A_disj_axioms_activated']):>12s}{f(r['A_sub_isa_activated']):>12s}{f(r['opp_per_output'],2):>14s}")
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "T07_activated"; exp.mkdir(parents=True, exist_ok=True); tb = RUN_ROOT / "tables" / "table7"; tb.mkdir(parents=True, exist_ok=True)
json.dump({"convention_note": __doc__, "rows": table, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(exp / "metrics.json", "w"), indent=1, default=str)
with open(exp / "metrics.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)
(exp / "results.md").write_text("# T07 activated-constraint diagnostics (recomputed)\n\n```\n" + txt + "\n```\n\nPDF Table 7 printed R⊥ = mean of per-run ratios for GROUND (1.45) but its caption claims ratio of displayed means (27.0/1858.2 = 1.453); the Qwen cell 1.74 matches neither (1.41 / 1.408). OPERA V⊥ 28.4 and A⊥(VCD)=5.6, A⊑(KG-RAG)=0.4 in the PDF do not match the JSON (24.4, 6.6, 0.0).\n")
(tb / "table7.md").write_text("```\n" + txt + "\n```\n")
tex = ["\\begin{tabular}{lrrrrrrr}", "\\toprule", "Method & Elig.\\,(\\%) & Opp. & $V_\\bot$ & $R_\\bot$ (\\%, mean of per-run) & $R_\\bot$ (\\%, ratio of means) & $C_\\bot\\,|\\,$elig (\\%) & $A_\\bot$ / $A_\\sqsubseteq$ \\\\", "\\midrule"]
for r in table:
    if r["n_runs"] == 0: continue
    tex.append(f"{r['method']} ($n$={r['n_runs']}) & {r['elig_pct'][0]:.1f} & {r['opp'][0]:.1f} & {r['viol'][0]:.1f} & {r['R_mean_of_ratios'][0]:.2f}$\\pm${r['R_mean_of_ratios'][1]:.2f} & {r['R_ratio_of_means']:.2f} & {r['cons_given_elig_pct'][0]:.1f} & {r['A_disj_axioms_activated'][0]:.1f} / {r['A_sub_isa_activated'][0]:.1f} \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]; (tb / "table7.tex").write_text("\n".join(tex))
json.dump({"table": "7", "sources": sorted({s for r in table for s in r.get("sources", [])}), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(tb / "provenance.json", "w"), indent=1)
