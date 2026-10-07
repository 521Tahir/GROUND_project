"""Regenerate manuscript Tables 2, 3, 5, 8, 9, 10, 12 from the results JSON with the DEPLOYED v4.2.7
identities (config A = ground_gx23s; config B = ground_gx23c8), every cell carrying n and its source runs.
Outputs tables/table<k>/{table.csv, table.json, table.md, table.tex, provenance.json}."""
import importlib.util, json, os, csv, glob, statistics as st, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); CODE = Path(os.environ["GROUND_ROOT"]); R = Path(os.environ["GROUND_RESULTS"]); CK = Path(os.environ["GROUND_CKPT"])
spec = importlib.util.spec_from_file_location("mt", CODE / "scripts" / "manuscript_tables.py"); mt = importlib.util.module_from_spec(spec); spec.loader.exec_module(mt)
def runs(method, bench, key, seeds=None):
    out = {}
    pats = [f"*_{method}_{bench}_*"] + ([f"*_ground_{bench}_*"] if method == "ground_no_lora" else [])
    for pat in pats:
        for p in glob.glob(str(R / "*" / pat / "metrics.json")):
            if any(t in p for t in ("_superseded", "SMOKE", "DIAG")): continue
            m = json.loads(Path(p).read_text()); man = m["manifest"]
            ok = man["model"] == method or (method == "ground_no_lora" and man["model"] == "ground" and "e07_no_lora" in str(man.get("model_source", "")))
            if not ok or key not in m["metrics"] or str(man.get("benchmark", bench)) != bench: continue
            if seeds is not None and man["seed"] not in seeds: continue
            out.setdefault(man["seed"], (m["metrics"][key], str(Path(p).parent)))
    return out
def cell(method, bench, key, scale=100, seeds=None):
    rr = runs(method, bench, key, seeds)
    if not rr: return {"text": "n/a (no run)", "mean": None, "sd": None, "n": 0, "sources": []}
    v = [x[0] * scale for x in rr.values()]
    return {"text": f"{st.mean(v):.1f}±{st.stdev(v):.1f} ({len(v)})" if len(v) > 1 else f"{v[0]:.1f} (1)", "mean": st.mean(v), "sd": (st.stdev(v) if len(v) > 1 else 0.0), "n": len(v), "sources": sorted(x[1] for x in rr.values()), "seeds": sorted(rr)}
CFG_A = {"pope", "amber_d", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"}
def dep(bench): return "ground_gx23c" if bench == "certify" else ("ground_gx23s" if bench in CFG_A else "ground_gx23c8")
BASE = [("Qwen2.5-VL-7B (frozen backbone)", "qwen2_5_vl_7b"), ("VCD", "vcd"), ("OPERA", "opera"), ("SPIN", "spin"), ("MR-MKG", "mrmkg"), ("KG/Ontology-RAG", "kg_rag"), ("Post-hoc DL verifier", "posthoc_verifier"), ("ASD/AOD (DEV direction)", "aod"), ("VTI (port, DEV directions)", "vti")]
OTHER = [("LLaVA-1.5-7B", "llava_1_5_7b"), ("LLaVA-NeXT-7B", "llava_next_7b"), ("InternVL2.5-8B", "internvl2_5_8b"), ("mPLUG-Owl3-7B", "mplug_owl3_7b")]
def emit(k, title, cols, rows, notes, best_rows=None):
    """cols: (name, bench, key, scale, dir); rows: (label, method_or_callable, seeds)"""
    data, prov = [], {}
    for label, meth, seeds in rows:
        rec = {"row": label}
        for name, bench, key, scale, d in cols:
            m = meth(bench) if callable(meth) else meth
            c = cell(m, bench, key, scale, seeds) if m else {"text": "n/a", "mean": None, "sd": None, "n": 0, "sources": []}
            rec[name] = c; prov.setdefault(label, {})[name] = {"method": m, "bench": bench, "key": key, "sources": c["sources"]}
        data.append(rec)
    best = {}
    for name, _, _, _, d in cols:
        vals = [(r[name]["mean"], r["row"]) for r in data if r[name]["mean"] is not None and (best_rows is None or r["row"] in best_rows)]
        if vals:
            m = (min if d == "↓" else max)(v for v, _ in vals); best[name] = {l for v, l in vals if v == m}
    out = RUN_ROOT / "tables" / f"table{k}"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["row"] + [c[0] for c in cols] + [c[0] + "_n" for c in cols])
        for r in data: w.writerow([r["row"]] + [("" if r[c[0]]["mean"] is None else f"{r[c[0]]['mean']:.2f}±{r[c[0]]['sd']:.2f}") for c in cols] + [r[c[0]]["n"] for c in cols])
    json.dump({"title": title, "columns": [c[0] for c in cols], "rows": data, "notes": notes, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(out / "table.json", "w"), indent=1)
    json.dump(prov, open(out / "provenance.json", "w"), indent=1)
    md = [f"**Table {k}.** {title}", "", "| " + " | ".join(["Method"] + [c[0] for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in data: md.append("| " + " | ".join([r["row"]] + [("**" + r[c[0]]["text"] + "**" if r["row"] in best.get(c[0], set()) else r[c[0]]["text"]) for c in cols]) + " |")
    md += [""] + [f"- {n}" for n in notes]
    (out / "table.md").write_text("\n".join(md))
    tex = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule", " & ".join(["Method"] + [c[0] for c in cols]) + " \\\\", "\\midrule"]
    for r in data: tex.append(" & ".join([r["row"]] + [("\\textbf{" + r[c[0]]["text"] + "}" if r["row"] in best.get(c[0], set()) else r[c[0]]["text"]) for c in cols]).replace("±", "$\\pm$").replace("↓", "$\\downarrow$").replace("↑", "$\\uparrow$") + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]; (out / "table.tex").write_text("\n".join(tex))
    print("\n".join(md[:4 + len(data)])); print()
# ---- Table 2
cols2 = [("POPE-R F1↑", "pope", "f1_random", 100, "↑"), ("POPE-P F1↑", "pope", "f1_popular", 100, "↑"), ("POPE-A F1↑", "pope", "f1_adversarial", 100, "↑"), ("CHAIR_s↓", "captions", "chair_s", 100, "↓"), ("CHAIR_i↓", "captions", "chair_i", 100, "↓"), ("AMBER-d F1↑", "amber_d", "descriminative_task_f1", 1, "↑"), ("MMHal↑", "mmhal", "mmhal_score", 1, "↑")]
rows2 = [(l, m, None) for l, m in BASE] + [("GROUND (deployed v4.2.7: A=gx23s, B=gx23c8)", dep, None), ("GROUND-X v2.3 legacy runtime (v4.2.5, ground_gx23)", "ground_gx23", None)] + [(l + " [other backbone, reference]", m, None) for l, m in OTHER]
emit(2, "Hallucination results (mean ± sample SD over 5 Stage-II seeds for GROUND; 5 harness seeds for deterministic baselines; n in parentheses). Block A = same backbone Qwen2.5-VL-7B, same files and harness. Bold = best mean in block A.", cols2, rows2,
     ["GROUND deployed = METHODOLOGY 4.2.7: POPE/AMBER-d from config A (ground_gx23s), CHAIR/MMHal from config B (ground_gx23c8, gamma_O = 8).", "Baseline rows are deterministic decoders: their '(5)' are five harness seeds (example order/subsample), not independent training runs.", "Other-backbone rows are reference only (ADR-006) and excluded from 'best'."],
     best_rows={l for l, _ in BASE} | {"GROUND (deployed v4.2.7: A=gx23s, B=gx23c8)"})
# ---- Table 3
cols3 = [(n, b, "accuracy", 100, "↑") for n, b in [("A-OKVQA", "aokvqa"), ("OK-VQA", "okvqa"), ("GQA", "gqa"), ("ScienceQA-IMG", "scienceqa"), ("MMMU", "mmmu"), ("MuSLR", "muslr")]]
rows3 = [(l, m, None) for l, m in BASE] + [("GROUND (deployed v4.2.7, ground_gx23s)", "ground_gx23s", None), ("GROUND-X v2.3 legacy runtime (ground_gx23)", "ground_gx23", None), ("GROUND-TL (task-LoRA → modules, ablation)", "ground_tl", None)] + [(l + " [other backbone, reference]", m, None) for l, m in OTHER]
emit(3, "Reasoning accuracy (benchmark-specific scoring; mean ± SD, n runs). Stage-II mixture includes the TRAIN splits of A-OKVQA, OK-VQA, GQA, ScienceQA-IMG and MuSLR (supervised, same-dataset); MMMU is unseen. MR-MKG retrieves external knowledge.", cols3, rows3,
     ["Supervised same-dataset evaluation (all but MMMU) is NOT zero-shot transfer.", "Bold = best mean among same-backbone rows incl. MR-MKG (which leads 5/6)."], best_rows={l for l, _ in BASE} | {"GROUND (deployed v4.2.7, ground_gx23s)"})
# ---- Table 5
cols5 = [("OCR-in strict↑", "ocr2", "ocr_in", 100, "↑"), ("OVC strict↓", "ocr2", "ovc_in", 1, "↓"), ("OCR-held strict↑", "ocr2", "ocr_held", 100, "↑"), ("OCR-in legacy↑", "captions", "ocr_in", 100, "↑"), ("OVC legacy↓", "captions", "ovc_in", 1, "↓")]
rows5 = [(l, m, None) for l, m in BASE] + [("GROUND (deployed v4.2.7 config B, ground_gx23c8)", "ground_gx23c8", None), ("GROUND-X v2.3 legacy runtime (ground_gx23)", "ground_gx23", None)]
emit(5, "Ontology consistency on the saved captions (N = 500 responses per run; 5 runs). Strict = E44 assertion extractor on the deployed v23c T-Box split; legacy = generation-time checker on the v21 split (not comparable).", cols5, rows5,
     ["OCR-held is saturated for every method (held axioms rarely exercised); see Table 7 for activated constraints."], best_rows={l for l, _ in BASE} | {"GROUND (deployed v4.2.7 config B, ground_gx23c8)"})
# ---- Table 8 (component controls)
cols8 = [("POPE acc↑", "pope", "accuracy", 100, "↑"), ("POPE-A F1↑", "pope", "f1_adversarial", 100, "↑"), ("AMBER-d F1↑", "amber_d", "descriminative_task_f1", 1, "↑"), ("CHAIR_s↓", "captions", "chair_s", 100, "↓"), ("GQA↑", "gqa", "accuracy", 100, "↑"), ("MMMU↑", "mmmu", "accuracy", 100, "↑")]
rows8 = [("GROUND deployed v4.2.7 (A=gx23s, B=gx23c8) [5 Stage-II seeds]", dep, None), ("  w/o claim fusion, v4.2.7 (inference-only; captions identical)", lambda b: "ground_gx23c8" if b == "captions" else "ground_gx23s_nofusion", None),
         ("  evidence-only fusion, no T-Box closure/conflict, v4.2.7 (E2; DEV-refit fusion) [5]", "ground_gx23s_notbox", None),
         ("  generic write-back correction, v4.2.7 claim path (E2; DEV-refit fusion) [3]", "ground_e35_writeback_v427", None),
         ("GROUND-X v2.3 legacy runtime (v4.2.5) [5]", "ground_gx23", None), ("  POES steering on (eta×1), v4.2.5 inference-only [3]", "ground_gx23_poeson", None), ("  AGCA off (lambda=0), v4.2.5 inference-only [3]", "ground_gx23_agcaoff", None),
         ("  w/o S-CRD, v4.2.5 inference-only [3]", "ground_gx23_noscrd", None), ("  shuffled ontology (consistent), RETRAINED [5]", "ground_gx23_shuffled", None), ("  random geometry (logic kept), RETRAINED [5]", "ground_gx23_random", None),
         ("  no T-Box reasoning: lens + fusion only, v4.2.5 [5/3]", "ground_gx23_notbox", None), ("  LoRA-only, same data/budget, RETRAINED [3]", "ground_e35_lora_only", None), ("  generic write-back correction, RETRAINED, v4.2.5 claim path [3]", "ground_e35_writeback", None), ("  oracle ABox (gold COCO boxes), v4.2.5 inference-only [3]", "ground_gx23_oracle_abox", None)]
emit(8, "Component ablations and matched controls. Rows marked v4.2.5 were evaluated under the legacy conflict/claim runtime and are comparable to the legacy GROUND-X row, not to the deployed v4.2.7 row; E2 re-runs the matched controls under v4.2.7.", cols8, rows8,
     ["'inference-only' = same checkpoints; 'RETRAINED' = different trained parameters.", "The claim-fusion branch bypasses caption prompts (byte-identical captions, G08)."])
# ---- Table 9 (router), matched seeds 0-2
cols9 = [("POPE-A F1↑", "pope", "f1_adversarial", 100, "↑"), ("GQA↑", "gqa", "accuracy", 100, "↑"), ("CHAIR_s↓", "captions", "chair_s", 100, "↓")]
rows9 = [("learned router (deployed checkpoints, seeds 0-2, v4.2.5 runtime)", "ground_gx23", (0, 1, 2)), ("oracle concepts (gold concepts fed to the router)", "ground_gx23_router_oracle", (0, 1, 2)), ("random concepts", "ground_gx23_router_random", (0, 1, 2))]
emit(9, "Routing comparisons on matched seeds 0-2 (inference-time GROUND_ROUTER_MODE on the deployed checkpoints; v4.2.5 runtime).", cols9, rows9, ["The oracle row is identical to the learned row on all three metrics: the oracle substitution changes concept support only where the deployed router already routes correctly at the emitting position; see E6."])
# ---- Table 10 geometry
cols10 = [("POPE-A F1↑", "pope", "f1_adversarial", 100, "↑"), ("GQA↑", "gqa", "accuracy", 100, "↑"), ("MuSLR↑", "muslr", "accuracy", 100, "↑"), ("OCR-held↑", "captions", "ocr_held", 100, "↑")]
rows10 = [("full product geometry, seed 0 (v4.2.5 runtime)", "ground_gx23", (0,)), ("full product geometry, 5-seed (v4.2.5 runtime)", "ground_gx23", None), ("single space (no cones), seed 0", "ground_e08v23_single_space", (0,)), ("fixed curvature, seed 0", "ground_e08v23_fixed_curvature", (0,))]
emit(10, "Geometric variants (downstream cells; Stage-II retrained per variant at seed 0). Stage-I fidelity and n_geo in table10/fidelity.json.", cols10, rows10, ["box-only / cone-only / v1 product-form disjointness fail the 0.95 gate (3/3 fits) and have no downstream runs."])
fid = {}
for pref in ("geometry_v23", "e08v23_box_only", "e08v23_cone_only", "e08v23_single_space", "e08v23_fixed_curvature", "e08v23_v1_product_disj"):
    fs = sorted(glob.glob(str(CK / f"{pref}_s*" / "stage1_metrics.json"))); vals = [json.load(open(f))["fidelity_final"] for f in fs]
    fid[pref] = {"n_geo": len(vals), "fidelity_per_fit": vals, "mean": (st.mean(vals) if vals else None), "gate_passed": [json.load(open(f))["gate_passed"] for f in fs]}
json.dump(fid, open(RUN_ROOT / "tables" / "table10" / "fidelity.json", "w"), indent=1); print("fidelity:", {k: (v["n_geo"], round(v["mean"], 4) if v["mean"] else None) for k, v in fid.items()})
# ---- Table 12 DEV sweeps
rows12 = []
for v in ("0.0", "0.25", "0.5", "1.0", "2.0"): rows12.append((f"AGCA lambda={v}" + (" *" if v == "0.5" else ""), f"ground_gx23_lam{v}", None))
for v in ("1", "4", "8", "16", "32"): rows12.append((f"router k={v}" + (" *" if v == "8" else ""), f"ground_gx23_k{v}", None))
emit("12a", "DEV sweeps (GQA-dev n=500; GROUND-X v2.3 checkpoints seeds 0-2). Asterisk = deployed.", [("GQA-dev acc", "gqa_dev", "accuracy", 100, "↑")], rows12, ["Flat within seed noise: the deployed values are operating choices, not unique optima."])
rows12b = [(f"CRD beta0={v}" + (" *" if v == "4.0" else ""), f"ground_gx23_b0{v}_dev", None) for v in ("1.0", "2.0", "4.0", "8.0")]
emit("12b", "DEV sweep of the CRD strength (captions dev n=200; seeds 0-2). The reviewed PDF's beta0=4 row (68.4/0.4/24.4) was the TEST main-result row pasted by mistake; the DEV values are below.", [("OCR-in dev↑", "captions", "ocr_in", 100, "↑"), ("OVC dev↓", "captions", "ovc_in", 1, "↓"), ("CHAIR_s dev↓", "captions", "chair_s", 100, "↓")], rows12b, [])
