"""Evidence map (spec §3.1): every numeric cell printed in the reviewed PDF (GROUND_<AUTHOR> (6).pdf,
Tables 2,3,5,8,9,10,12,13) is matched against the results JSON under $GROUND_RESULTS via the same
cell lookup the rendered tables use (scripts/manuscript_tables.cells). Status per cell:
  VERIFIED      paper value == current value of the DEPLOYED identity (|Δmean| <= 0.051)
  IDENTITY_MIX  paper value matches a DIFFERENT method identity (legacy / random-router / other config)
  STALE         paper value matches no current run of any candidate identity (superseded run)
  UNVERIFIED    no run exists for the row at all
Deployed identity (METHODOLOGY 4.2.7): config-A benchmarks (POPE, AMBER-d, reasoning) = ground_gx23s;
config-B benchmarks (captions/CHAIR, OCR strict, MMHal, AMBER-g) = ground_gx23c8; certify = ground_gx23c.
"""
import importlib.util, json, os, csv, statistics as st, sys, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); CODE = Path(os.environ["GROUND_ROOT"])
spec = importlib.util.spec_from_file_location("mt", CODE / "scripts" / "manuscript_tables.py"); mt = importlib.util.module_from_spec(spec); spec.loader.exec_module(mt)
def val(method, bench, key, scale, seeds=None):
    if seeds is None: v = mt.cells(method, bench, key)
    else: v = [x for s in seeds for x in mt.cells(method, bench, key, seed=s)]
    if not v: return None
    return (st.mean(v) * scale, (st.stdev(v) * scale if len(v) > 1 else 0.0), len(v))
CFG_A = {"pope", "amber_d", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr", "gqa_dev"}
def deployed_key(bench):
    if bench == "certify": return "ground_gx23c"
    return "ground_gx23s" if bench in CFG_A else "ground_gx23c8"
GROUND_CANDS = ["ground_gx23s", "ground_gx23c8", "ground_gx23c", "ground_gx23", "ground_no_lora", "ground_lar2", "ground", "ground_gx23s_nofusion"]
BASE = {"LLaVA-1.5-7B": "llava_1_5_7b", "LLaVA-NeXT-7B": "llava_next_7b", "Qwen2.5-VL-7B": "qwen2_5_vl_7b", "InternVL2.5-8B": "internvl2_5_8b", "mPLUG-Owl3-7B": "mplug_owl3_7b",
        "VCD": "vcd", "OPERA": "opera", "SPIN": "spin", "MR-MKG": "mrmkg", "KG/Ontology-RAG": "kg_rag", "ASD/AOD": "aod", "VTI": "vti", "Post-hoc DL verifier": "posthoc_verifier"}
rows = []
def check(table, row, col, paper, bench, key, scale, method_key=None, seeds=None, cands=None):
    cands = cands or ([method_key] if method_key else [deployed_key(bench)] + [c for c in GROUND_CANDS if c != deployed_key(bench)])
    cur = {c: val(c, bench, key, scale, seeds) for c in cands}
    dep = cands[0]; d = cur[dep]
    status, match, note = "UNVERIFIED", None, ""
    if d is not None and paper is not None and abs(d[0] - paper) <= 0.051: status, match = "VERIFIED", dep
    else:
        for c, v in cur.items():
            if v is not None and paper is not None and abs(v[0] - paper) <= 0.051: status, match = "IDENTITY_MIX" if c != dep else "VERIFIED", c; break
        if match is None: status = "STALE" if any(v is not None for v in cur.values()) else "UNVERIFIED"
    if status == "IDENTITY_MIX": note = f"paper value is {match}; deployed {dep} = {d[0]:.2f}±{d[1]:.2f}(n={d[2]})" if d else f"paper value is {match}; deployed {dep} has no run"
    elif status == "STALE": note = "; ".join(f"{c}={v[0]:.2f}±{v[1]:.2f}(n={v[2]})" for c, v in cur.items() if v is not None)[:300]
    rows.append({"paper_table": table, "row": row, "column": col, "paper_value": paper, "deployed_or_row_key": dep, "current_value": (f"{d[0]:.2f}±{d[1]:.2f}" if d else ""), "n_runs": (d[2] if d else 0),
                 "bench": bench, "metric_key": key, "status": status, "matched_key": match or "", "note": note})
# ---- Table 2 (hallucination)
cols2 = [("POPE-R", "pope", "f1_random", 100), ("POPE-P", "pope", "f1_popular", 100), ("POPE-A", "pope", "f1_adversarial", 100), ("CHAIRs", "captions", "chair_s", 100), ("CHAIRi", "captions", "chair_i", 100), ("AMBER", "amber_d", "descriminative_task_f1", 1), ("MMHal", "mmhal", "mmhal_score", 1)]
T2 = {"LLaVA-1.5-7B": [85.7, 85.0, 81.9, 49.1, 25.3, 76.3, 2.5], "LLaVA-NeXT-7B": [86.2, 86.9, 86.9, 30.8, 16.0, 73.8, 3.4], "Qwen2.5-VL-7B": [87.0, 85.8, 86.3, 33.4, 16.8, 87.4, 3.8],
      "InternVL2.5-8B": [87.6, 86.1, 86.9, 31.1, 15.4, 82.8, 3.5], "mPLUG-Owl3-7B": [86.9, 86.6, 86.8, 34.1, 16.9, 87.0, 1.6], "VCD": [87.9, 86.7, 87.1, 37.6, 18.5, 87.3, 3.8], "OPERA": [87.7, 86.0, 86.9, 25.6, 13.3, 85.2, 3.2],
      "SPIN": [69.7, 67.6, 65.9, 51.0, 47.7, 50.7, 1.5], "MR-MKG": [87.6, 86.1, 86.8, 33.0, 16.5, 87.9, 2.8], "KG/Ontology-RAG": [87.2, 85.4, 85.6, 29.3, 14.9, 84.2, 3.9], "ASD/AOD": [85.2, 83.9, 85.3, 33.8, 16.9, 87.2, 3.5], "GROUND": [91.1, 89.5, 88.3, 24.4, 12.9, 88.3, 4.1]}
for r, vals in T2.items():
    for (c, b, k, sc), pv in zip(cols2, vals): check("T2", r, c, pv, b, k, sc, method_key=BASE.get(r))
# ---- Table 3 (reasoning)
cols3 = [("A-OKVQA", "aokvqa"), ("OK-VQA", "okvqa"), ("GQA", "gqa"), ("ScienceQA-IMG", "scienceqa"), ("MMMU", "mmmu"), ("MuSLR", "muslr")]
T3 = {"LLaVA-1.5-7B": [79.8, 64.1, 59.0, 65.7, 36.1, 58.4], "LLaVA-NeXT-7B": [82.8, 68.0, 61.0, 72.0, 37.9, 58.1], "Qwen2.5-VL-7B": [86.5, 69.5, 60.2, 87.1, 52.7, 58.6], "VCD": [86.6, 64.7, 58.4, 86.6, 49.8, 53.9],
      "OPERA": [83.6, 61.5, 59.7, 84.3, 49.9, 55.5], "SPIN": [81.1, 59.4, 32.0, 77.8, 38.7, 53.0], "KG/Ontology-RAG": [82.8, 48.5, 50.8, 85.9, 46.3, 58.7], "GROUND": [88.4, 71.6, 61.4, 88.6, 53.0, 59.0]}
for r, vals in T3.items():
    for (c, b), pv in zip(cols3, vals): check("T3", r, c, pv, b, "accuracy", 100, method_key=BASE.get(r))
rows.append({"paper_table": "T3", "row": "MR-MKG", "column": "all", "paper_value": None, "deployed_or_row_key": "mrmkg", "current_value": "; ".join(f"{b}={val('mrmkg', b, 'accuracy', 100)[0]:.1f}" for _, b in cols3 if val('mrmkg', b, 'accuracy', 100)), "n_runs": 5, "bench": "reasoning", "metric_key": "accuracy", "status": "OMITTED_ROW", "matched_key": "mrmkg", "note": "MR-MKG has 5-seed runs on every reasoning benchmark but is absent from Table 3 while present in Table 2"})
# ---- Table 5 (consistency): strict + legacy
T5 = {"Qwen2.5-VL-7B": [44.2, 0.9, 30.9, 1.6], "VCD": [36.4, 1.2, 29.7, 1.5], "OPERA": [66.0, 0.9, 56.2, 1.2], "SPIN": [57.0, 0.7, 47.2, 1.3], "MR-MKG": [47.0, 0.8, 35.0, 1.3], "KG/Ontology-RAG": [49.8, 0.7, 35.5, 1.4], "ASD/AOD": [45.4, 0.9, 31.4, 1.6], "VTI": [36.2, 1.1, 24.6, 1.8], "GROUND": [68.4, 0.4, 43.7, 1.1]}
cols5 = [("OCR-in strict", "ocr2", "ocr_in", 100), ("OVC strict", "ocr2", "ovc_in", 1), ("OCR-in legacy", "captions", "ocr_in", 100), ("OVC legacy", "captions", "ovc_in", 1)]
for r, vals in T5.items():
    for (c, b, k, sc), pv in zip(cols5, vals): check("T5", r, c, pv, b, k, sc, method_key=BASE.get(r))
# ---- Table 8 (component controls)
cols8 = [("POPE acc", "pope", "accuracy", 100), ("POPE-adv F1", "pope", "f1_adversarial", 100), ("AMBER F1", "amber_d", "descriminative_task_f1", 1), ("CHAIRs", "captions", "chair_s", 100), ("GQA", "gqa", "accuracy", 100), ("MMMU", "mmmu", "accuracy", 100)]
T8 = [("GROUND", None, [89.1, 88.3, 88.3, 24.4, 61.4, 53.0]), ("POES steering on", "ground_gx23_poeson", [89.1, 87.0, 87.7, 34.3, 60.0, 51.6]), ("AGCA off", "ground_gx23_agcaoff", [88.1, 86.0, 87.3, 31.3, 59.7, 52.8]),
      ("w/o S-CRD", "ground_gx23_noscrd", [None, None, None, 33.9, None, None]), ("shuffled ontology", "ground_gx23_shuffled", [87.5, 86.1, 87.2, 33.3, 60.2, 52.7]), ("random geometry", "ground_gx23_random", [88.8, 87.1, 87.7, 32.4, 60.1, 52.9]),
      ("no T-Box reasoning", "ground_gx23_notbox", [89.2, 87.0, 87.4, 33.3, 60.1, 52.6]), ("LoRA-only", "ground_e35_lora_only", [87.9, 84.4, 85.8, 34.7, 59.8, 52.4]), ("generic write-back", "ground_e35_writeback", [88.4, 87.1, 87.2, 33.8, 60.8, 52.5]), ("oracle ABox", "ground_gx23_oracle_abox", [89.0, 87.7, None, 31.1, None, None])]
for r, key, vals in T8:
    for (c, b, k, sc), pv in zip(cols8, vals):
        if pv is None: continue
        check("T8", r, c, pv, b, k, sc, method_key=key)
# ---- Table 9 (router)
for r, key, vals, seeds in [("learned, deployed", None, [88.3, 61.4, 24.4], None), ("oracle concepts", "ground_gx23_router_oracle", [86.9, 59.8, 32.7], (0, 1, 2)), ("random concepts", "ground_gx23_router_random", [87.1, 59.7, 32.5], (0, 1, 2))]:
    for (c, b, k, sc), pv in zip([("POPE-A F1", "pope", "f1_adversarial", 100), ("GQA", "gqa", "accuracy", 100), ("CHAIRs", "captions", "chair_s", 100)], vals): check("T9", r, c, pv, b, k, sc, method_key=key, seeds=seeds)
# ---- Table 10 (geometry; downstream cells)
for r, key, seeds, vals in [("full, seed 0", "ground_gx23", (0,), [85.6, 60.2, 59.0, 100.0]), ("full, 5-seed", None, None, [88.3, 61.4, 59.0, 99.1]), ("single space, no cones", "ground_e08v23_single_space", (0,), [84.6, 58.0, 57.2, 99.4]), ("fixed curvature", "ground_e08v23_fixed_curvature", (0,), [84.9, 57.8, 58.2, 99.6])]:
    for (c, b, k, sc), pv in zip([("POPE-adv F1", "pope", "f1_adversarial", 100), ("GQA", "gqa", "accuracy", 100), ("MuSLR", "muslr", "accuracy", 100), ("OCR-held", "captions", "ocr_held", 100)], vals): check("T10", r, c, pv, b, k, sc, method_key=key, seeds=seeds)
# ---- Table 12 (DEV sweeps)
for v, pv in zip(("0.0", "0.25", "0.5", "1.0", "2.0"), (76.1, 76.1, 76.1, 76.1, 76.1)): check("T12", f"lambda={v}", "GQA-dev", pv, "gqa_dev", "accuracy", 100, method_key=f"ground_gx23_lam{v}")
for v, pv in zip(("1", "4", "8", "16", "32"), (76.1, 76.1, 76.1, 76.0, 76.1)): check("T12", f"k={v}", "GQA-dev", pv, "gqa_dev", "accuracy", 100, method_key=f"ground_gx23_k{v}")
for v, vals in zip(("1.0", "2.0", "4.0", "8.0"), ([40.7, 1.1, 32.8], [41.3, 1.1, 33.7], [68.4, 0.4, 24.4], [40.8, 1.1, 33.0])):
    for (c, k, sc), pv in zip([("OCR-in dev", "ocr_in", 100), ("OVC dev", "ovc_in", 1), ("CHAIRs dev", "chair_s", 100)], vals): check("T12", f"beta0={v}", c, pv, "captions", k, sc, method_key=f"ground_gx23_b0{v}_dev")
# ---- Table 13 (backbone diff)
for c, b, k, pg, pb in [("POPE-adv F1", "pope", "f1_adversarial", 88.3, 86.3), ("GQA", "gqa", "accuracy", 61.4, 60.2), ("ScienceQA-IMG", "scienceqa", "accuracy", 88.6, 87.1), ("MMMU", "mmmu", "accuracy", 53.0, 52.7)]:
    check("T13", "GROUND", c, pg, b, k, 100); check("T13", "Qwen2.5-VL-7B", c, pb, b, k, 100, method_key="qwen2_5_vl_7b")
# ---- write
RUN_ROOT.joinpath("audit").mkdir(exist_ok=True)
with open(RUN_ROOT / "audit" / "evidence_map.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
from collections import Counter
summ = {t: Counter(r["status"] for r in rows if r["paper_table"] == t) for t in sorted({r["paper_table"] for r in rows})}
lines = ["# Evidence map — reviewed PDF cells vs results JSON", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; lookup = scripts/manuscript_tables.cells over $GROUND_RESULTS.", "", "| Table | VERIFIED | IDENTITY_MIX | STALE | UNVERIFIED | other |", "|---|---|---|---|---|---|"]
for t, c in summ.items(): lines.append(f"| {t} | {c.get('VERIFIED',0)} | {c.get('IDENTITY_MIX',0)} | {c.get('STALE',0)} | {c.get('UNVERIFIED',0)} | {sum(v for k,v in c.items() if k not in ('VERIFIED','IDENTITY_MIX','STALE','UNVERIFIED'))} |")
lines += ["", "## Non-verified cells", "", "| Table | Row | Column | Paper | Deployed/row key | Current | n | Status | Note |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r["status"] != "VERIFIED": lines.append(f"| {r['paper_table']} | {r['row']} | {r['column']} | {r['paper_value']} | {r['deployed_or_row_key']} | {r['current_value']} | {r['n_runs']} | {r['status']} | {r['note']} |")
(RUN_ROOT / "audit" / "evidence_map.md").write_text("\n".join(lines)); print("\n".join(lines))
