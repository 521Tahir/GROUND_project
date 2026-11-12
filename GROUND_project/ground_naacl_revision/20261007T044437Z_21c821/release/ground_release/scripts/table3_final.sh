#!/usr/bin/env bash
# Table III/IV/V finalisation for GROUND-X v2.3 (method key ground_gx23, exp E19).
# verify → render → seed-level + paired-bootstrap statistics vs every matched baseline
# (block A only, ADR-006) → numeric sections of docs/TABLE3_FINAL_ANALYSIS.md.
source "$(dirname "$0")/env.sh"; cd "$GROUND_ROOT"; set -u
OUT=reports/analysis_gx23; mkdir -p $OUT
python scripts/verify_results.py > $OUT/verify.txt 2>&1; echo "verify exit=$? ($(tail -1 $OUT/verify.txt | cut -c1-80))"
CUDA_VISIBLE_DEVICES="" python scripts/manuscript_tables.py > reports/manuscript_tables.txt 2>/dev/null
CUDA_VISIBLE_DEVICES="" python scripts/render_results.py > /dev/null 2>&1 || true
BASE="qwen2_5_vl_7b vcd opera spin mrmkg kg_rag posthoc_verifier"
expof(){ case "$1:$2" in pope:vcd|pope:posthoc_verifier) echo E04;; pope:*|captions:*|amber_d:*|amber_g:*|mmhal:*) echo E03;; *) echo E04;; esac; }
for b in pope aokvqa okvqa gqa scienceqa mmmu muslr; do for m in $BASE; do
  CUDA_VISIBLE_DEVICES="" python scripts/analyze.py --exp E19 --exp-a E19 --exp-b $(expof $b $m) --method-a ground_gx23 --method-b $m --benchmarks $b --out $OUT/${b}__vs_${m}.json > $OUT/${b}__vs_${m}.log 2>&1 || echo "analyze failed: $b vs $m (see $OUT/${b}__vs_${m}.log)"
done; done
# seed-level statistics for the non-harness benchmarks (captions, AMBER, MMHal, certify, calibration)
CUDA_VISIBLE_DEVICES="" python - <<'PY' > $OUT/seed_level_generative.md
import json, glob, os, statistics as st
R=os.environ["GROUND_RESULTS"]
COLS=[("captions","chair_s",100,"CHAIR_s ↓"),("captions","chair_i",100,"CHAIR_i ↓"),("amber_d","descriminative_task_f1",1,"AMBER F1 ↑"),("mmhal","mmhal_score",1,"MMHal ↑"),("certify","ccr_assertion",100,"CCR_assertion ↑")]
def vals(exp, key, bench, k):
    out={}
    for d in glob.glob(f"{R}/{exp}/{exp}_{key}_{bench}_*"):
        mp=os.path.join(d,"metrics.json")
        if not os.path.exists(mp): continue
        m=json.load(open(mp)); 
        if k in m["metrics"]: out[m["manifest"]["seed"]]=m["metrics"][k]
    return out
rows=[("GROUND-X v2.3","E19","ground_gx23")]+[(n,"E03" if b!="certify" else "E15",k) for n,k,b in [("Qwen2.5-VL-7B","qwen2_5_vl_7b","x"),("VCD","vcd","x"),("OPERA","opera","x"),("SPIN","spin","x"),("MR-MKG","mrmkg","x"),("KG/Ontology-RAG","kg_rag","x"),("Post-hoc verifier","posthoc_verifier","x")]]
print("| Method | "+" | ".join(c[3] for c in COLS)+" |"); print("|---|"+"---|"*len(COLS))
for name,exp,key in rows:
    cells=[]
    for bench,k,scale,_ in COLS:
        v=vals(exp,key,bench,k) or vals("E03",key,bench,k) or vals("E15",key,bench,k)
        xs=[x*scale for x in v.values()]
        cells.append(f"{st.mean(xs):.1f}±{(st.stdev(xs) if len(xs)>1 else 0):.1f} (n={len(xs)})" if xs else "TBD")
    print(f"| {name} | "+" | ".join(cells)+" |")
PY
# numeric sections of the final analysis document
CUDA_VISIBLE_DEVICES="" python - <<'PY' > $OUT/TABLE3_numeric_sections.md
import json, glob, os
OUT="reports/analysis_gx23"
print("## A. Rendered tables (block A = same backbone, same data, same seeds)\n")
txt=open("reports/manuscript_tables.txt").read()
for tag in ("TABLE III","TABLE IV","TABLE V"):
    i=txt.find(tag); j=txt.find("\n====",i+10); print("```\n"+txt[i:j].rstrip()+"\n```\n")
print("## B. GROUND-X vs each matched baseline: seed-level Δ, paired bootstrap 95% CI, Holm–Bonferroni p, Cohen's d\n")
print("| Benchmark | vs | Δ (pp) | 95% CI | p raw | p Holm | d | seeds |"); print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{OUT}/*__vs_*.json")):
    d=json.load(open(f)); m=os.path.basename(f).split("__vs_")[1][:-5]
    for b,r in d.get("results",{}).items():
        bs=r.get("bootstrap",{}); ci=bs.get("ci95",[float("nan")]*2)
        print(f"| {b} | {m} | {100*r['delta_seed']:+.2f} | [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] | {bs.get('p_raw',float('nan')):.4f} | {bs.get('p_holm',float('nan')):.4f} | {r.get('cohens_d',float('nan')):.2f} | {r.get('n_seeds_a','?')}/{r.get('n_seeds_b','?')} |")
print("\n## C. Generative / certification benchmarks (seed-level)\n"); print(open(f"{OUT}/seed_level_generative.md").read())
PY
echo "numeric sections: $OUT/TABLE3_numeric_sections.md"
