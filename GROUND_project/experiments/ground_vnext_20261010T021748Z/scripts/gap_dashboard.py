"""results/gap_dashboard.csv + PERFORMANCE_GAP_MATRIX.csv, computed ONLY from run directories (metrics.json, 5 or 3 seeds).
gap_m = GROUND_m - best_baseline_m (higher better) or best_baseline_m - GROUND_m (lower better); normalized gap = gap / s_m,
s_m = fixed pre-specified scale = pooled sample SD over seeds of {GROUND config, best baseline} floored at 0.5 metric units.
Baselines = Class A/B same-backbone (Qwen2.5-VL-7B) methods; native models reported separately (never 'best')."""
import glob, json, os, statistics as st, csv, sys
R = os.environ["GROUND_RESULTS"]; W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"
CUR = "/home/tahirahmad/GROUND_Code-Cursor"
M = [  # metric, bench dir suffix, metric key, direction(+1 higher better), scale-to-percent
 ("POPE-R F1", "pope_n1000", "f1_random", 1, 100), ("POPE-P F1", "pope_n1000", "f1_popular", 1, 100), ("POPE-A F1", "pope_n1000", "f1_adversarial", 1, 100),
 ("CHAIR_s", "captions_n500", "chair_s", -1, 100), ("CHAIR_i", "captions_n500", "chair_i", -1, 100), ("AMBER-d F1", "amber_d_n3000", "descriminative_task_f1", 1, 1),
 ("MMHal", "mmhal_n96", "mmhal_score", 1, 1), ("A-OKVQA", "aokvqa_n1000", "accuracy", 1, 100), ("OK-VQA", "okvqa_n1000", "accuracy", 1, 100), ("GQA", "gqa_n1000", "accuracy", 1, 100),
 ("ScienceQA-IMG", "scienceqa_n1000", "accuracy", 1, 100), ("MMMU", "mmmu_n847", "accuracy", 1, 100), ("MuSLR", "muslr_n1000", "accuracy", 1, 100)]
BASE = {"Qwen2.5-VL-7B": "qwen2_5_vl_7b", "VCD": "vcd", "OPERA": "opera", "SPIN": "spin", "MR-MKG": "mrmkg", "KG/Ontology-RAG": "kg_rag", "Post-hoc verifier": "posthoc_verifier", "ASD/AOD": "aod", "VTI": "vti"}
NATIVE = {"LLaVA-1.5-7B": "llava_1_5_7b", "LLaVA-NeXT-7B": "llava_next_7b", "InternVL2.5-8B": "internvl2_5_8b", "mPLUG-Owl3-7B": "mplug_owl3_7b"}
# GROUND configurations (each a single locked identity; never mixed across rows)
GCFG = {"GROUND released v4.2.7 (A: gx23s binary / B: gx23c8 captions)": {"pope_n1000": "ground_gx23s", "amber_d_n3000": "ground_gx23s", "captions_n500": "ground_gx23c8", "mmhal_n96": "ground_gx23c8", "*": "ground_gx23s"},
        "GROUND v4.2.8-rc1 (V2 locked; binary path identical to released)": {"captions_n500": "ground_v428_confonly", "pope_n1000": "ground_gx23s", "amber_d_n3000": "ground_gx23s", "mmhal_n96": None, "*": "ground_gx23s"},
        "GROUND-TL (task-LoRA + modules, v21 ontology; RTCONFIRM reasoning)": {"*": "ground_tl", "reasoning_exp": "RTCONFIRM"}}
def seeds(key, sfx, mk, scale, exp=None):
    if not key: return []
    pats = [f"{R}/{exp or '*'}/*_{key}_{sfx}_s[0-4]"]
    vals = {}
    for d in sorted(set(sum((glob.glob(p) for p in pats), []))):
        if "_superseded" in d or "_dev" in d or "/R2VAL_ground_llava" in d: continue
        try: m = json.load(open(d + "/metrics.json"))["metrics"]
        except Exception: continue
        v = m.get(mk)
        if not isinstance(v, (int, float)): continue
        s = d.rsplit("_s", 1)[1]
        vals.setdefault(s, (d, v * scale))           # first match per seed (deterministic order)
    return [v for _, v in vals.values()]
rows = []
for name, sfx, mk, dirn, sc in M:
    bl = {b: seeds(k, sfx, mk, sc) for b, k in BASE.items()}; bl = {b: v for b, v in bl.items() if len(v) >= 3}
    best_b = (max if dirn > 0 else min)(bl, key=lambda b: st.mean(bl[b])) if bl else None
    nat = {b: seeds(k, sfx, mk, sc) for b, k in NATIVE.items()}; nat = {b: round(st.mean(v), 2) for b, v in nat.items() if v}
    for g, mp in GCFG.items():
        key = mp.get(sfx, mp["*"]); exp = mp.get("reasoning_exp") if sfx in ("aokvqa_n1000", "okvqa_n1000", "gqa_n1000", "scienceqa_n1000", "mmmu_n847", "muslr_n1000") else None
        gv = seeds(key, sfx, mk, sc, exp)
        if not gv or not best_b:
            rows.append({"metric": name, "direction": "higher" if dirn > 0 else "lower", "ground_config": g, "ground_mean": "", "ground_n": len(gv), "best_baseline": best_b, "best_baseline_mean": round(st.mean(bl[best_b]), 2) if best_b else "", "gap": "", "norm_gap": "", "status": "NO_RUN", "native_reference": json.dumps(nat)}); continue
        bm, gm = st.mean(bl[best_b]), st.mean(gv); gap = (gm - bm) * dirn
        sd = st.pstdev(gv + bl[best_b]) if len(gv) > 1 else 0.0; s_m = max(0.5, sd)
        rows.append({"metric": name, "direction": "higher" if dirn > 0 else "lower", "ground_config": g, "ground_mean": round(gm, 2), "ground_n": len(gv), "best_baseline": best_b, "best_baseline_mean": round(bm, 2),
                     "gap": round(gap, 2), "norm_gap": round(gap / s_m, 2), "status": "WIN" if gap > 0 else ("TIE" if abs(gap) < 1e-9 else "LOSS"), "native_reference": json.dumps(nat)})
for path in (W + "/results/gap_dashboard.csv", W + "/results/PERFORMANCE_GAP_MATRIX.csv"):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for g in GCFG:
    rs = [r for r in rows if r["ground_config"] == g and r["norm_gap"] != ""]
    worst = min(rs, key=lambda r: r["norm_gap"]) if rs else None
    print(f"\n### {g}\n{'metric':14s} {'GROUND':>8s} {'best baseline':>26s} {'gap':>7s} {'norm':>6s}")
    for r in [r for r in rows if r["ground_config"] == g]:
        print(f"{r['metric']:14s} {str(r['ground_mean']):>8s} {str(r['best_baseline'])+' '+str(r['best_baseline_mean']):>26s} {str(r['gap']):>7s} {str(r['norm_gap']):>6s} {r['status']} (n={r['ground_n']})")
    if worst: print(f"WORST: {worst['metric']} norm_gap {worst['norm_gap']} (needs {-worst['gap']:+.2f} vs {worst['best_baseline']})")
