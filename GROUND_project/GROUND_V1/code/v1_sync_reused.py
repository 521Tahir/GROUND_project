"""Copies the artefacts that V1 reuses unchanged from the vNext pipeline (regenerated there by generate_all_paper_artifacts.py after the
2026-10-12 parser fix) into GROUND_V1/paper, and records their source and SHA-1 in paper/REUSED_ASSETS.md."""
import shutil, hashlib, os
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; P = "/home/tahirahmad/GROUND_project/GROUND_V1/paper"
TABLES = ["ontocontrol_lvis", "ontocontrol_generality", "robustness", "noise_robustness", "main_hallucination", "main_reasoning", "ontology", "efficiency",
          "ablation", "domain", "muslr_depth", "paired_stats"]
FIGS = ["fig_I_robustness", "fig_M_ontocontrol", "fig_N_ontocontrol_examples", "fig_J_efficiency_pareto", "fig_C_gap_profile", "fig_D_ablation"]
os.makedirs(P + "/tables/reused", exist_ok=True); os.makedirs(P + "/figures/reused", exist_ok=True); rows = []
def cp(src, dst):
    shutil.copy2(src, dst); rows.append((os.path.relpath(dst, P), src, hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]))
for t in TABLES: cp(f"{W}/paper_tables_final/{t}.tex", f"{P}/tables/reused/{t}.tex")
for f in FIGS:
    for ext in ("pdf", "png"): cp(f"{W}/figures_final/{f}.{ext}", f"{P}/figures/reused/{f}.{ext}")
cp(f"{W}/paper/numbers.tex", f"{P}/acl_numbers.tex"); cp(f"{W}/paper/fallback.tex", f"{P}/acl_fallback.tex")
open(P + "/REUSED_ASSETS.md", "w").write("# Reused artefacts (copied by code/v1_sync_reused.py)\n\n| V1 path | source | sha1 |\n|---|---|---|\n" + "".join(f"| {a} | {b} | {c} |\n" for a, b, c in rows))
print(len(rows), "files")
