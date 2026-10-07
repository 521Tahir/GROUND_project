#!/usr/bin/env python3
"""All manuscript tables (I–XVII) in the document's own format, rendered
from $GROUND_RESULTS JSON only (R1). Missing cells print TBD and fill as
runs land. Prints to screen AND saves reports/manuscript_tables.txt.

  python scripts/manuscript_tables.py [--only III]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

CK = Path(os.environ.get('GROUND_CKPT', '/ceph_data/tahirahmad/GROUND_v2/checkpoints'))
R = Path(os.environ.get("GROUND_RESULTS",
                        "/ceph_data/tahirahmad/GROUND_v2/results"))
ROOT = Path(__file__).resolve().parents[1]

# ADR-006 (2026-09-19): headline tables compare METHODS on ONE backbone
# (Qwen2.5-VL-7B), same benchmark files, same harness, same seeds. Rows that
# are different backbones (LLaVA-1.5, LLaVA-NeXT, InternVL2.5, mPLUG-Owl3) are
# not methods and are rendered in a separate reference block; "best" and Δ are
# computed inside the matched block only. Cross-backbone claims live in the
# generality table (GROUND applied to each backbone).
OTHER_BACKBONE_ROWS = [
    ("LLaVA-1.5-7B [1]", "llava_1_5_7b"),
    ("LLaVA-NeXT-7B [37]", "llava_next_7b"),
    ("InternVL2.5-8B [3]", "internvl2_5_8b"),
    ("mPLUG-Owl3-7B [5]", "mplug_owl3_7b"),
]
METHOD_ROWS = [  # manuscript row label -> results method key (None = not implemented)
    ("Qwen2.5-VL-7B [2]", "qwen2_5_vl_7b"),
    ("VCD [16]", "vcd"),
    ("OPERA [17]", "opera"),
    ("SPIN [18]", "spin"),   # paper's Qwen2.5-VL settings (App. Tables 12/13), runs queued 2026-09-19
    ("MR-MKG [12]", "mrmkg"),
    ("KG/Ontology-RAG [13]", "kg_rag"),
    ("Post-hoc DL verifier [14]", "posthoc_verifier"),
    ("ASD/AOD [7] (DEV-trained direction)", "aod"),   # E38: official code, same backbone, direction fitted on DEV
    ("VTI (latent steering; port, DEV directions)", "vti"),   # E38: port of shengliu66/VTI to Qwen2.5-VL
    # Deployed method = v3.5 LAR (lexically-anchored abstaining router, E15):
    # the only config whose router is measured to work (Concept-F1 12.3 vs
    # 0.0). Relabelled 2026-09-17 once all 5 seeds landed. The v2 row is kept
    # as an ablation: it routed at random (DEFICIT_ANALYSIS D7), so its cells
    # measure added capacity, not the mechanism.
    ("GROUND (ours, LAR v3.5)", "ground_lar2"),
    ("GROUND-X v2.3 (ours)", "ground_gx23"),
    ("GROUND v2 random-router (abl.)", "ground_no_lora"),
]


# E31 (reviewer §1): every rendered cell is registered so the audit at the end can prove that a
# (method, benchmark, metric) appearing in several tables always renders from the SAME runs/seeds.
CELL_REGISTRY = {}
_CURRENT_TABLE = ["?"]


def cells(method, bench, key, seed=None):
    # "ground"-labelled runs whose model_source is an e07_no_lora checkpoint
    # ARE the deployed no-LoRA config (provenance in run manifest) — count
    # them for ground_no_lora rather than re-running finished evals.
    pats = [f"*_{method}_{bench}_*"]
    if method == "ground_no_lora":
        pats.append(f"*_ground_{bench}_*")
    vals = {}
    for pat in pats:
        for p in glob.glob(str(R / "*" / pat / "metrics.json")):
            if any(t in p for t in ("_superseded", "SMOKE", "DIAG")):
                continue
            m = json.loads(Path(p).read_text())
            man = m["manifest"]
            ok = man["model"] == method or (
                method == "ground_no_lora" and man["model"] == "ground"
                and "e07_no_lora" in str(man.get("model_source", "")))
            if not ok or key not in m["metrics"]:
                continue
            # 2026-10-07 (NAACL revision, reporting-only fix): the glob `*_{method}_{bench}_*` also
            # matches `{bench}_dev` run dirs (e.g. RTDEV_ground_gx23s_gqa_dev_*), which silently
            # replaced test cells by DEV cells once such runs existed. Require the manifest benchmark.
            if str(man.get("benchmark", bench)) != bench:
                continue
            if seed is not None and man["seed"] != seed:
                continue
            vals.setdefault(man["seed"], m["metrics"][key])
    return list(vals.values())


def fmt(method, bench, key, scale=100, best=None, seed=None):
    if method is None:
        return "TBD"
    v = cells(method, bench, key, seed=seed)
    if not v:
        return "TBD"
    mu = st.mean(v) * scale
    sd = st.stdev(v) * scale if len(v) > 1 else 0.0
    out = f"{mu:.1f}±{sd:.1f}({len(v)})"
    CELL_REGISTRY.setdefault((method, bench, key, seed), {}).setdefault(out, set()).add(_CURRENT_TABLE[0])
    return out


def table_iii():
    cols = [("pope", "f1_random", "POPE-rand F1"),
            ("pope", "f1_popular", "POPE-pop F1"),
            ("pope", "f1_adversarial", "POPE-adv F1"),
            ("captions", "chair_s", "CHAIR_s ↓"),
            ("captions", "chair_i", "CHAIR_i ↓"),
            ("amber_d", "descriminative_task_f1", "AMBER F1"),
            ("mmhal", "mmhal_score", "MMHal ↑")]
    print("TABLE III. Hallucination results (mean ± std over 5 seeds). Block A: methods on "
          "the SAME backbone (Qwen2.5-VL-7B), same benchmark files, same harness, same "
          "seeds — the comparison the paper makes; * = best in block A. Block B: other "
          "backbones, reference only (not compared; see the generality table).")
    hdr = f"{'Method':28s}" + "".join(f"{c[2]:>16s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    # block A with best-in-block marking (mean only; ties unmarked)
    cells = {}
    for label, key in METHOD_ROWS:
        for bench, k, _ in cols:
            scale = 1 if k in ("descriminative_task_f1", "mmhal_score") else 100
            cells[(label, k)] = fmt(key, bench, k, scale)
    def _mean(txt):
        try: return float(txt.split("±")[0])
        except Exception: return None
    best = {}
    for bench, k, name in cols:
        vals = [(_mean(cells[(l, k)]), l) for l, _ in METHOD_ROWS if _mean(cells[(l, k)]) is not None]
        if vals:
            lower = name.endswith("↓")
            m = min(v for v, _ in vals) if lower else max(v for v, _ in vals)
            best[k] = {l for v, l in vals if v == m} if sum(v == m for v, _ in vals) == 1 else set()
    for label, key in METHOD_ROWS:
        row = f"{label:28s}"
        for bench, k, _ in cols:
            t = cells[(label, k)]
            row += f"{(t + '*') if label in best.get(k, set()) else t:>16s}"
        print(row)
    import glob as _g
    if _g.glob(str(R / "E13" / "*ground_tl_pope*" / "metrics.json")):
        row = f"{'GROUND-TL (2-stage) †':28s}"
        for bench, k, _ in cols:
            scale = 1 if k in ("descriminative_task_f1","mmhal_score") else 100
            v=[]
            import json as _j
            for p_ in _g.glob(str(R/"E13"/f"E13_ground_tl_{bench}_*"/"metrics.json")):
                m=_j.loads(Path(p_).read_text())
                if k in m["metrics"]: v.append(m["metrics"][k])
            if v:
                import statistics as _st
                mu=_st.mean(v)*scale; sd=_st.stdev(v)*scale if len(v)>1 else 0.0
                row += f"{mu:.1f}±{sd:.1f}({len(v)})".rjust(16)
            else:
                row += f"{'TBD':>16s}"
        print(row)
    print("-" * len(hdr) + "\n(B) other backbones — reference only")
    for label, key in OTHER_BACKBONE_ROWS:
        row = f"{label:28s}"
        for bench, k, _ in cols:
            scale = 1 if k in ("descriminative_task_f1", "mmhal_score") else 100
            row += f"{fmt(key, bench, k, scale):>16s}"
        print(row)


def _e13(bench):
    import glob as g, json as j, statistics as _st
    v={}
    for p in g.glob(str(R / "E13" / f"E13_ground_tl_{bench}_*" / "metrics.json")):
        m=j.loads(Path(p).read_text())
        if "accuracy" in m["metrics"]:
            v[m["manifest"]["seed"]]=m["metrics"]["accuracy"]
    v=list(v.values())
    if not v: return "TBD"
    mu=_st.mean(v)*100; sd=_st.stdev(v)*100 if len(v)>1 else 0.0
    return f"{mu:.1f}±{sd:.1f}({len(v)})"


def table_iv():
    cols = [("aokvqa", "A-OKVQA"), ("okvqa", "OK-VQA"), ("gqa", "GQA"),
            ("scienceqa", "ScienceQA-IMG"), ("mmmu", "MMMU"),
            ("muslr", "MuSLR")]
    print("TABLE IV. Reasoning results (mean ± std over 5 seeds), "
          "Qwen2.5-VL-7B backbone. Accuracy.")
    hdr = f"{'Method':28s}" + "".join(f"{c[1]:>16s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS:
        row = f"{label:28s}"
        for bench, _ in cols:
            row += f"{fmt(key, bench, 'accuracy'):>16s}"
        print(row)
    # E13 two-stage variant (ablation row; not a separate method)
    import glob as _g
    if _g.glob(str(R / "E13" / "*ground_tl*" / "metrics.json")):
        row = f"{'GROUND-TL (2-stage) †':28s}"
        for bench, _ in cols:
            row += f"{_e13(bench):>16s}"
        print(row)
        print("  † task-LoRA→modules variant; +QA, −1.8 POPE-adv "
              "(see docs/DEFICIT_ANALYSIS.md)")


def _calib_cell(key, metric):
    """Mean over the three MC calibration benchmarks, per matched seed."""
    if key is None:
        return "TBD"
    per_seed = {}
    for b in ("calib_scienceqa", "calib_aokvqa", "calib_mmmu"):
        # cells() returns values only; need seeds — re-glob with seeds
        for p in glob.glob(str(R / "*" / f"*_{key}_{b}_*" / "metrics.json")):
            if any(t in p for t in ("_superseded", "SMOKE", "DIAG")):
                continue
            m = json.loads(Path(p).read_text())
            if m["manifest"]["model"] != key or metric not in m["metrics"]:
                continue
            per_seed.setdefault(m["manifest"]["seed"], []).append(
                m["metrics"][metric])
    v = [st.mean(x) for x in per_seed.values() if len(x) == 3]
    if not v:
        return "TBD"
    sd = st.stdev(v) if len(v) > 1 else 0.0
    return f"{st.mean(v):.3f}±{sd:.3f}({len(v)})"


def table_v():
    GROUND_KEYS = ("ground_no_lora", "ground_lar2", "ground_gx23")
    cols = [("ocr2", "ocr_in", "OCR-in ↑", 100),          # E44: strict extractor, deployed v23c split
            ("ocr2", "ocr_held", "OCR-held ↑", 100),
            ("certify", "ccr_assertion", "CCR_assert ↑", 100),   # ADR-005 §7: assertion-level
            ("ocr2", "ovc_in", "OVC ↓", 1)]
    print("TABLE V. Ontology consistency, certification, calibration. OCR/OVC: E44 — strict "
          "assertion extractor (HARNESS_CHANGELOG 2026-09-30) scored on the saved captions against the "
          "DEPLOYED ontology split (ontology_v23c train_pruned / held); the legacy extractor on the v21 "
          "split is kept as Table V-legacy in the appendix. OCR-held is saturated for every method — "
          "see Table XX (activated held-out constraints). "
          "ECE/Brier: mean over ScienceQA/A-OKVQA/MMMU first-token "
          "letter distributions (n=500 each); n/a for VCD/OPERA/MR-MKG/KG-RAG/post-hoc, "
          "whose decoding or retrieval defines no single first-token distribution; "
          "CCR_assert = assertion-level certified rate (ADR-005), defined for "
          "GROUND rows only; Concept-F1 vs COCO gold objects (router methods only).")
    hdr = (f"{'Method':28s}" + "".join(f"{c[2]:>13s}" for c in cols)
           + f"{'ECE ↓':>15s}{'Brier ↓':>15s}{'Concept-F1 ↑':>15s}")
    print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS:
        row = f"{label:28s}"
        for bench, k, _, sc in cols:
            if k == "ccr_assertion" and key not in GROUND_KEYS:
                row += f"{'n/a':>13s}"     # baselines: no projection to certify
            elif k == "ccr_assertion":
                c = fmt(key, bench, k, sc)
                row += f"{(c if c != 'TBD' else fmt(key, bench, 'ccr', sc)):>13s}"  # legacy certify: generation CCR
            else:
                row += f"{fmt(key, bench, k, sc):>13s}"
        if key in ("vcd", "opera", "mrmkg", "kg_rag", "posthoc_verifier", "aod"):
            row += f"{'n/a':>15s}{'n/a':>15s}"      # no single first-token distribution (contrastive / retrieval decoding)
        else:
            row += f"{_calib_cell(key, 'ece'):>15s}"
            row += f"{_calib_cell(key, 'brier'):>15s}"
        cf = (fmt(key, "conceptf1", "concept_f1", 100)
              if key in GROUND_KEYS else "n/a")
        row += f"{cf:>15s}"
        print(row)


def table_vi():
    print("TABLE VI. Backbone generality (base vs + GROUND, 5 seeds).")
    cols = [("pope", "f1_adversarial", "POPE-adv F1", 100),
            ("captions", "chair_s", "CHAIR_s ↓", 100),
            ("gqa", "accuracy", "GQA", 100),
            ("mmmu", "accuracy", "MMMU", 100),
            ("captions", "ocr_held", "OCR-held ↑", 100)]
    hdr = (f"{'Backbone':16s}{'Variant':12s}"
           + "".join(f"{c[2]:>14s}" for c in cols) + f"{'Δ avg':>8s}")
    print(hdr); print("-" * len(hdr))
    # 2026-09-22: "+ GROUND" = GROUND-X v2.3 on each backbone (E06 ground_llava_gx23,
    # E19 ground_gx23); the v2 rows (random-router era) are a labelled reference block.
    pairs = [("LLaVA-1.5-7B", "llava_1_5_7b", "ground_llava_gx23", "+ GROUND-X"),
             ("Qwen2.5-VL-7B", "qwen2_5_vl_7b", "ground_gx23", "+ GROUND-X"),
             ("(legacy v2)", None, None, None),
             ("LLaVA-1.5-7B", "llava_1_5_7b", "ground_llava", "+ GROUND v2"),
             ("Qwen2.5-VL-7B", "qwen2_5_vl_7b", "ground_no_lora", "+ GROUND v2")]
    for bb, base, grd, vlabel in pairs:
        if base is None:
            print("-" * len(hdr) + "\n(legacy v2 random-router rows, reference only)"); continue
        deltas = []
        for variant, key in (("base", base), (vlabel, grd)):
            row = f"{bb:16s}{variant:12s}"
            for bench, k, _, sc in cols:
                row += f"{fmt(key, bench, k, sc):>14s}"
            if variant == "base":
                print(row + f"{'—':>8s}")
            else:
                for bench, k, _, sc in cols:
                    b_v, g_v = cells(base, bench, k), cells(key, bench, k)
                    if b_v and g_v:
                        d = (st.mean(g_v) - st.mean(b_v)) * sc
                        deltas.append(-d if "↓" in _ else d)
                da = (f"{st.mean(deltas):+.2f}" if deltas else "TBD")
                print(row + f"{da:>8s}")


def table_vii():
    """Table VII (2026-09-21): GROUND-X v2.3 inference-time ablations (seeds 0-2, E21)
    and ontology controls (5 seeds, E07). Controls share the frozen inference config;
    only the ontology differs. Legacy v2 rows are a labelled reference block."""
    rows = [("GROUND-X v2.3 (full, deployed)", "E19", "ground_gx23"),
            ("  w/o claim fusion (LM-only yes/no)", "E21", "ground_gx23_nofusion"),
            ("  POES steering on (eta x1)", "E21", "ground_gx23_poeson"),
            ("  AGCA off (lambda=0)", "E21", "ground_gx23_agcaoff"),
            ("  w/o S-CRD (captions)", "E21", "ground_gx23_noscrd"),
            ("shuffled ontology, consistent (v4.2.0)", "E07", "ground_gx23_shuffled"),
            ("random geometry (structure destroyed)", "E07", "ground_gx23_random"),
            # reviewer §4 matched controls (2026-09-30)
            ("no T-Box reasoning: lens + fusion only (E29)", "E29", "ground_gx23_notbox"),
            ("LoRA-only, same data/budget (E35)", "E35", "ground_e35_lora_only"),
            ("generic learned write-back correction (E35)", "E35", "ground_e35_writeback"),
            ("oracle ABox: gold COCO boxes (E37, upper bound)", "E37", "ground_gx23_oracle_abox")]
    cols = [("pope", "accuracy", "POPE acc", 100), ("pope", "f1_adversarial", "POPE-adv F1", 100),
            ("amber_d", "descriminative_task_f1", "AMBER F1", 1), ("captions", "chair_s", "CHAIR_s ↓", 100),
            ("gqa", "accuracy", "GQA", 100), ("mmmu", "accuracy", "MMMU", 100),
            ("certify", "ccr_assertion", "CCR_assert", 100)]
    import glob as _g, json as _j, statistics as _st
    def cell(exp, key, bench, k, sc):
        v = []
        for f in _g.glob(str(R / exp / f"{exp}_{key}_{bench}_*" / "metrics.json")):
            m = _j.loads(Path(f).read_text())
            if k in m["metrics"]: v.append(m["metrics"][k] * sc)
        if not v: return "TBD"
        sd = _st.stdev(v) if len(v) > 1 else 0.0
        return f"{_st.mean(v):.1f}±{sd:.1f}({len(v)})"
    print("TABLE VII. GROUND-X v2.3: inference-time component ablations (seeds 0-2) and "
          "ontology controls (5 seeds); same frozen inference config, backbone and harness; "
          "ablations toggle one component each.")
    hdr = f"{'Configuration':42s}" + "".join(f"{c[2]:>13s}" for c in cols)
    print(hdr); print("-" * len(hdr))
    NA = {("ground_gx23_noscrd", "pope"): "= full", ("ground_gx23_noscrd", "amber_d"): "= full", ("ground_gx23_noscrd", "gqa"): "= full",
          ("ground_gx23_noscrd", "mmmu"): "= full", ("ground_gx23_noscrd", "certify"): "= full",          # config A has no S-CRD: QA cells ARE the full row's
          ("ground_e35_lora_only", "certify"): "n/a",                                                    # no geometry → nothing to certify
          ("ground_gx23_oracle_abox", "amber_d"): "n/a", ("ground_gx23_oracle_abox", "gqa"): "n/a", ("ground_gx23_oracle_abox", "mmmu"): "n/a"}  # no COCO gold boxes
    for label, exp, key in rows:
        print(f"{label:42s}" + "".join(f"{NA.get((key, b), None) or cell(exp, key, b, k, sc):>13s}" for b, k, _, sc in cols))
    print("-" * len(hdr) + "\n(legacy v2/v3.5 rows, reference only: OMP/AGCA/CRD grid, geometry-only controls)")
    legacy = [("GROUND v2 rand-router (full)", "ground_no_lora"), ("w/o OMP", "ground_no_omp"),
              ("w/o AGCA", "ground_no_agca"), ("w/o CRD", "ground_no_crd"), ("+ LoRA", "ground"),
              ("shuffled (geometry only, pre-v4.2.0)", "ground_shuffled"), ("random (pre-v4.2.0)", "ground_random")]
    lcols = [("pope", "f1_adversarial", "POPE-adv F1", 100), ("captions", "chair_s", "CHAIR_s ↓", 100),
             ("gqa", "accuracy", "GQA", 100), ("captions", "ocr_held", "OCR-held ↑", 100)]
    for label, key in legacy:
        print(f"{label:42s}" + "".join(f"{fmt(key, b, k, sc):>13s}" for b, k, _, sc in lcols))


def table_viii():
    import glob as g
    CK = Path(os.environ.get("GROUND_CKPT",
                             "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))
    print("TABLE VIII. Geometry ablation: stage-1 fidelity (multi-seed) + "
          "downstream (seed 0, stage-2 retrained per variant).")
    hdr = (f"{'Geometric variant':24s}{'POPE-adv F1':>13s}{'GQA':>12s}"
           f"{'MuSLR':>12s}{'OCR-held ↑':>12s}{'CCR_assert':>12s}{'fidelity ↑':>11s}"
           f"{'gate':>6s}")
    print(hdr); print("-" * len(hdr))
    # v2.3 (2026-09-21): stage-1 variants on the v2.3c T-Box, prefix e08v23_*
    # variants are retrained and evaluated at seed 0; the full row is shown at seed 0
    # (paired comparison) and, for reference, as the 5-seed mean of Tables III/IV
    rows = [("full (v2.3, seed 0)", "geometry_v23", "ground_gx23", 0),
            ("full (v2.3, 5-seed mean)", "geometry_v23", "ground_gx23", None),
            ("box only", "e08v23_box_only", "ground_e08v23_box_only"),
            ("cone only", "e08v23_cone_only", "ground_e08v23_cone_only"),
            ("single space (no cones)", "e08v23_single_space",
             "ground_e08v23_single_space"),
            ("fixed curvature", "e08v23_fixed_curvature",
             "ground_e08v23_fixed_curvature"),
            ("v1 product-form l_disj", "e08v23_v1_product_disj",
             "ground_e08v23_v1_product_disj")]
    for row in rows:
        label, pref, m = row[:3]; sd = row[3] if len(row) > 3 else 0
        fids, gates = [], []
        for f in sorted(g.glob(str(CK / f"{pref}_s*" /
                                   "stage1_metrics.json"))):
            j = json.loads(Path(f).read_text())
            fids.append(j["fidelity_final"]); gates.append(j["gate_passed"])
        fid = (f"{st.mean(fids):.3f}({len(fids)})" if fids else "TBD")
        gate = str(all(gates)) if gates else "TBD"
        # a variant whose stage-1 geometry fails the fidelity gate gets no
        # stage-2 (hard gate, CLAUDE.md §3); its downstream cells read "gate"
        def cell(bench, key):
            v = fmt(m, bench, key, seed=sd)
            return "gate" if (v == "TBD" and gates and not all(gates)) else v
        print(f"{label:24s}"
              f"{cell('pope', 'f1_adversarial'):>13s}"
              f"{cell('gqa', 'accuracy'):>12s}"
              f"{cell('muslr', 'accuracy'):>12s}"
              f"{cell('captions', 'ocr_held'):>12s}"
              f"{cell('certify', 'ccr_assertion'):>12s}"
              f"{fid:>11s}{gate:>6s}")


def table_ix():
    print("TABLE IX. Ontology coverage / corruption (stage-1 fidelity + "
          "downstream, seed 0).")
    hdr = (f"{'T-Box variant':16s}{'fidelity':>10s}{'OCR-in':>13s}"
           f"{'OCR-held':>13s}{'POPE-adv F1':>14s}{'GQA':>13s}"
           f"{'MMMU':>13s}{'CCR_assert':>12s}")
    print(hdr); print("-" * len(hdr))
    CK = Path(os.environ.get("GROUND_CKPT",
                             "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))
    for v in ("cov25", "cov50", "cov75", "cor10", "cor20"):
        f = CK / f"e09v23_{v}_s0" / "stage1_metrics.json"   # v2.3 (2026-09-21)
        fid = (f"{json.loads(f.read_text())['fidelity_final']:.3f}"
               if f.exists() else "TBD")
        m = f"ground_e09v23_{v}"
        row = (f"{v:16s}{fid:>10s}"
               f"{fmt(m, 'captions', 'ocr_in'):>13s}"
               f"{fmt(m, 'captions', 'ocr_held'):>13s}"
               f"{fmt(m, 'pope', 'f1_adversarial'):>14s}"
               f"{fmt(m, 'gqa', 'accuracy'):>13s}"
               f"{fmt(m, 'mmmu', 'accuracy'):>13s}"
               f"{fmt(m, 'certify', 'ccr_assertion'):>12s}")
        print(row)
    # full row = the deployed v2.3 geometry + GROUND-X v2.3 (same keys as
    # Table VIII); the legacy geometry_s0 / ground_no_lora pairing was stale
    f0 = CK / "geometry_v23_s0" / "stage1_metrics.json"
    fid0 = (f"{json.loads(f0.read_text())['fidelity_final']:.3f}"
            if f0.exists() else "TBD")
    for lab, sd in (("full, seed 0", 0), ("full, 5-seed", None)):
        print(f"{lab:16s}{fid0:>10s}"
              f"{fmt('ground_gx23', 'captions', 'ocr_in', seed=sd):>13s}"
              f"{fmt('ground_gx23', 'captions', 'ocr_held', seed=sd):>13s}"
              f"{fmt('ground_gx23', 'pope', 'f1_adversarial', seed=sd):>14s}"
              f"{fmt('ground_gx23', 'gqa', 'accuracy', seed=sd):>13s}"
              f"{fmt('ground_gx23', 'mmmu', 'accuracy', seed=sd):>13s}"
              f"{fmt('ground_gx23', 'certify', 'ccr_assertion', seed=sd):>12s}")


def table_x():
    # 2026-09-24: sweeps on the deployed GROUND-X v2.3 checkpoints (gx23_s0-2, DEV only,
    # exp E10, keys ground_gx23_*); the earlier v2-era sweep (e07_no_lora_s0, keys
    # ground_*) is shown as a reference block while any v2.3 cell is still TBD.
    print("TABLE X. Inference-time hyperparameter sweeps on DEV (gqa_dev n=500 / captions "
          "dev n=200; GROUND-X v2.3, seeds 0-2; deployed value marked *). Never tuned on test.")
    def block(prefix, label):
        print(f"  [{label}]")
        print("  λ (AGCA gate) — GQA-dev accuracy:")
        for v in ("0.0", "0.25", "0.5", "1.0", "2.0"):
            star = " *" if v == "0.5" else ""
            print(f"    λ={v:5s}{fmt(f'{prefix}lam{v}', 'gqa_dev', 'accuracy'):>14s}{star}")
        print("  router top-k — GQA-dev accuracy:")
        for v in ("1", "4", "8", "16", "32"):
            star = " *" if v == "8" else ""
            c = fmt(f'{prefix}k{v}', 'gqa_dev', 'accuracy')
            if c == "TBD" and prefix == "ground_":
                c = "— (not run)"                      # legacy reference sweep: k=1 was never part of it
            print(f"    k={v:6s}{c:>14s}{star}")
        print("  CRD β₀ — OCR-in / OVC / CHAIR_s (captions dev n=200):")
        # v2.3 cells ran with --split dev: the captions harness records the method
        # as <name>_dev and the dir as <name>_dev_captions_*
        suf = "_dev" if prefix == "ground_gx23_" else ""
        for v in ("1.0", "2.0", "4.0", "8.0"):
            star = " *" if v == "4.0" else ""
            k = f"{prefix}b0{v}{suf}"
            print(f"    β₀={v:5s}{fmt(k, 'captions', 'ocr_in'):>13s}"
                  f"{fmt(k, 'captions', 'ovc_in', 1):>12s}"
                  f"{fmt(k, 'captions', 'chair_s'):>13s}{star}")
    block("ground_gx23_", "GROUND-X v2.3 (gx23_s0-2)")
    block("ground_", "legacy v2 random-router sweep (e07_no_lora_s0), reference only")


def table_xi():
    print("TABLE XI. Computational cost (batch 1, 20 COCO images, 256 new "
          "tokens, idle A6000).")
    hdr = (f"{'Method':52s}{'prefill ms':>12s}{'ms/token':>10s}"
           f"{'tokens/s':>10s}{'peak GB':>9s}{'rel. wall':>10s}")
    print(hdr); print("-" * len(hdr))
    rows = [("Qwen2.5-VL-7B (backbone)", "qwen2_5_vl_7b"),
            ("VCD", "vcd"), ("OPERA", "opera"), ("SPIN", "spin"),
            ("Post-hoc DL verifier", "posthoc_verifier"),
            # deployed inference path = eta=0 fast path (METHODOLOGY 4.2.3; outputs
            # identical to the pre-4.2.3 path, reports/stats/e11/)
            ("GROUND-X v2.3 (ours)", "ground_gx23_fastpath2"),
            ("  GROUND-X, 4.2.3 level 1 (all 8 OMP layers routed)", "ground_gx23_fastpath"),
            ("  GROUND-X, pre-4.2.3 path (zero step computed)", "ground_gx23"),
            ("  GROUND-X, S-CRD off", "ground_gx23_noscrd"),
            ("  GROUND-X, S-CRD + AGCA off", "ground_gx23_noscrd_noagca"),
            ("  GROUND-X, CRD off", "ground_gx23_nocrd"),
            ("  GROUND-X, CRD + OMP hooks off", "ground_gx23_nocrd_noomp"),
            ("GROUND v2 rand-router (legacy)", "ground_no_lora")]
    def cost_cells(m, key):
        # E11 repeats are labelled <method>_r1/_r2/_r3 (three independent
        # measurements per method) — aggregate them with any bare-name run
        vals = []
        for p in glob.glob(str(R / "E11" / f"E11_{m}*_cost_*" /
                               "metrics.json")):
            j = json.loads(Path(p).read_text())
            man = j["manifest"]["model"]
            if man == m or (man.startswith(m + "_r")
                            and man[len(m) + 2:].isdigit()):
                if key in j["metrics"]:
                    vals.append(j["metrics"][key])
        return vals

    base_wall = None
    data = {}
    for label, m in rows:
        v = cost_cells(m, "wall_s_per_image")
        data[m] = v
        if m == "qwen2_5_vl_7b" and v:
            base_wall = st.mean(v)
    for label, m in rows:
        pf = cost_cells(m, "prefill_ms")
        dm = cost_cells(m, "decode_ms_per_tok")
        ts = cost_cells(m, "tokens_per_s")
        pk = cost_cells(m, "peak_mem_gb")
        wl = data[m]
        if not wl:
            print(f"{label:52s}{'TBD':>12s}"); continue
        rel = st.mean(wl) / base_wall if base_wall else float("nan")
        print(f"{label:52s}{st.mean(pf):12.0f}{st.mean(dm):10.1f}"
              f"{st.mean(ts):10.1f}{st.mean(pk):9.1f}{rel:10.2f}×")


def table_xii():
    fs = glob.glob(str(R / "E12" / "*agca_scaling*" / "metrics.json"))
    print("TABLE XII. AGCA scaling with ontology size (ms per call / "
          "peak GB).")
    if not fs:
        print("TBD — scale bench queued."); return
    g = json.loads(Path(fs[0]).read_text())["metrics"]
    hdr = (f"{'|C|':>9s}{'dense':>18s}{'sparse top-m':>18s}"
           f"{'rank-64 (ours)':>18s}")
    print(hdr); print("-" * len(hdr))
    for n in (1000, 10000, 30000, 100000):
        row = f"{n:9d}"
        for mode in ("dense", "sparse", "rank"):
            c = g.get(f"{mode}_{n}", {})
            row += (f"{'OOM':>18s}" if c.get("status") == "OOM" else
                    f"{c.get('ms', 0):10.2f}ms/{c.get('peak_gb', 0):4.1f}GB"
                    .rjust(18))
        print(row)


def table_xiv():
    out = subprocess.run([sys.executable,
                          str(ROOT / "scripts/table14_report.py")],
                         capture_output=True, text=True)
    print(out.stdout.rstrip() or
          f"TABLE XIV. MuSLR by depth — {out.stderr.strip()[:120]}")


def table_xv():
    # 2026-09-24: router-quality modes on the deployed GROUND-X v2.3 checkpoints
    # (gx23_s0-2; learned = the deployed E19 cells, oracle/random = GROUND_ROUTER_MODE
    # at inference, exp E15). The v2-era rows (e07_no_lora) are a reference block.
    print("TABLE XV. Router quality (POPE-adv F1 / GQA acc / CHAIR_s; GROUND-X v2.3, seeds 0-2; "
          "oracle = gold concepts fed to the router, random = random concepts).")
    hdr = f"{'Router':28s}{'POPE-adv F1':>13s}{'GQA':>12s}{'CHAIR_s ↓':>12s}"
    print(hdr); print("-" * len(hdr))
    def seeds012(m, b, k):
        v = [x for sd in (0, 1, 2) for x in cells(m, b, k, seed=sd)]
        if not v: return "TBD"
        sdv = st.stdev(v) * 100 if len(v) > 1 else 0.0
        return f"{st.mean(v)*100:.1f}±{sdv:.1f}({len(v)})"
    for label, m in [("learned (deployed)", "ground_gx23"),
                     ("oracle concepts", "ground_gx23_router_oracle"),
                     ("random concepts", "ground_gx23_router_random")]:
        print(f"{label:28s}{seeds012(m, 'pope', 'f1_adversarial'):>13s}"
              f"{seeds012(m, 'gqa', 'accuracy'):>12s}{seeds012(m, 'captions', 'chair_s'):>12s}")
    print("-" * len(hdr) + "\n(legacy v2 random-router checkpoint rows, reference only)")
    for label, m in [("learned (v2)", "ground_router_learned"),
                     ("oracle concepts (v2)", "ground_router_oracle"),
                     ("random concepts (v2)", "ground_router_random")]:
        print(f"{label:28s}{fmt(m, 'pope', 'f1_adversarial'):>13s}"
              f"{fmt(m, 'gqa', 'accuracy'):>12s}{fmt(m, 'captions', 'chair_s'):>12s}")

def table_xiii():
    # 2026-09-27: deployed GROUND-X v2.3 vs the backbone (reports/analysis_gx23, one paired-bootstrap
    # file per benchmark); Holm–Bonferroni applied JOINTLY across the benchmarks here (the per-file
    # "p_holm" covers one hypothesis each). The legacy v2 table (analysis/table13_*) is retired.
    print("TABLE XIII. GROUND-X v2.3 vs Qwen2.5-VL-7B backbone (paired bootstrap 10k, example-level, "
          "matched seeds; Holm–Bonferroni across the 7 benchmarks; seed-level Cohen's d).")
    bench = ["pope", "gqa", "scienceqa", "mmmu", "aokvqa", "okvqa", "muslr"]
    rows = []
    for b in bench:
        f = ROOT / "reports" / "analysis_gx23" / f"{b}__vs_qwen2_5_vl_7b.json"
        if f.exists():
            r = json.loads(f.read_text())["results"].get(b, {})
            if "bootstrap" in r:
                rows.append((b, r))
    if not rows:
        print("TBD — run scripts/table3_final.sh"); return
    ps = sorted(((r["bootstrap"]["p_raw"], b) for b, r in rows))
    m = len(ps); holm = {}; run = 0.0
    for i, (p_, b) in enumerate(ps):
        run = max(run, min(1.0, (m - i) * p_)); holm[b] = run
    hdr = (f"{'Benchmark':12s}{'GROUND':>10s}{'backbone':>10s}{'Δ':>8s}"
           f"{'95% CI':>17s}{'p (raw)':>9s}{'p (Holm)':>9s}{'d':>7s}")
    print(hdr); print("-" * len(hdr))
    pf = lambda p: "<1e-4" if p < 1e-4 else f"{p:.4f}"
    for b, r in rows:
        bo = r["bootstrap"]; ci = f"[{100*bo['ci95'][0]:+.2f},{100*bo['ci95'][1]:+.2f}]"
        print(f"{b:12s}{100*r['mean_a']:9.2f} {100*r['mean_b']:9.2f} {100*bo['delta']:+7.2f}{ci:>17s}"
              f"{pf(bo['p_raw']):>9s}{pf(holm[b]):>9s}{r['cohens_d']:7.2f}")


def table_xvii():
    """Table XVII (2026-09-25): cross-domain transfer. Medical rows: VQA-RAD / SLAKE
    test (exp E23), GROUND-X with a medical T-Box (SLAKE KG + train labels; UMLS not
    licensed) vs the same-backbone baselines, which get the same T-Box where they use
    one. ScienceQA row: general T-Box, the Table IV cells. Baselines are deterministic
    (greedy, full test set) → one seed; GROUND = mean over its training seeds."""
    BASE = [("Qwen2.5-VL-7B", "qwen2_5_vl_7b"), ("VCD", "vcd"), ("OPERA", "opera"),
            ("SPIN", "spin"), ("MR-MKG", "mrmkg"), ("KG/Ontology-RAG", "kg_rag"),
            ("Post-hoc DL verifier", "posthoc_verifier")]
    print("TABLE XVII. Cross-domain transfer with a domain ontology (accuracy %; same backbone "
          "Qwen2.5-VL-7B for every row; closed / open accuracy in brackets). Medical T-Box built "
          "from SLAKE's released KG + train-split labels (UMLS requires a licence and is not used).")
    hdr = (f"{'Domain / dataset':24s}{'Ontology':18s}{'Backbone':>14s}"
           f"{'Best baseline':>30s}{'GROUND':>22s}{'Δ':>7s}")
    print(hdr); print("-" * len(hdr))
    def mean(m, b, k="accuracy"):
        v = cells(m, b, k)
        return (st.mean(v) * 100, st.stdev(v) * 100 if len(v) > 1 else 0.0, len(v)) if v else None
    def grp(m, b):
        c, o = mean(m, b, "accgrp_closed"), mean(m, b, "accgrp_open")
        return f" [{c[0]:.1f}/{o[0]:.1f}]" if c and o else ""
    rows = [("VQA-RAD (radiology)", "vqa_rad", "medical T-Box", "ground_med_x"),
            ("SLAKE (medical VQA)", "slake", "medical T-Box", "ground_med_x"),
            ("ScienceQA (diagrams)", "scienceqa", "general T-Box", "ground_gx23")]
    for label, b, onto, gkey in rows:
        bb = mean("qwen2_5_vl_7b", b)
        cand = [(mean(k, b), n) for n, k in BASE[1:]]
        cand = [(r, n) for r, n in cand if r]
        best = max(cand, key=lambda x: x[0][0]) if cand else None
        g = mean(gkey, b)
        bbs = f"{bb[0]:.1f}" if bb else "TBD"
        bests = f"{best[1]} {best[0][0]:.1f}" if best else "TBD"
        gs = f"{g[0]:.1f}±{g[1]:.1f}({g[2]})" if g else "TBD"
        ref = max([x for x in (bb[0] if bb else None, best[0][0] if best else None) if x is not None], default=None)
        d = f"{g[0]-ref:+.1f}" if g and ref is not None else "TBD"
        print(f"{label:24s}{onto:18s}{bbs:>14s}{bests:>30s}{gs:>22s}{d:>7s}")
        if b != "scienceqa":
            extra = "   closed/open: " + "  ".join(
                f"{n}{grp(k, b)}" for n, k in [("backbone", "qwen2_5_vl_7b")] + [(n, k) for n, k in BASE[1:]] + [("GROUND", gkey)] if grp(k, b))
            print(extra)
            zs = mean("ground_med", b)
            print(f"{'  GROUND-X, zero-shot lens (no in-domain sup.)':42s}{'':>14s}{'':>30s}"
                  f"{(f'{zs[0]:.1f}±{zs[1]:.1f}({zs[2]})' if zs else 'TBD'):>22s}")
            th = mean("ground_med_th", b)
            print(f"{'  GROUND-X, trained head, no abn. claims †':42s}{'':>14s}{'':>30s}"
                  f"{(f'{th[0]:.1f}±{th[1]:.1f}({th[2]})' if th else 'TBD'):>22s}")
            gen = mean("ground_gx23_generaltbox", b)
            print(f"{'  GROUND-X, general T-Box':42s}{'':>14s}{'':>30s}"
                  f"{(f'{gen[0]:.1f}±{gen[1]:.1f}({gen[2]})' if gen else 'TBD'):>22s}")
    print("Δ = GROUND − strongest same-backbone method (backbone or baseline). Medical GROUND row = METHODOLOGY "
          "4.2.4 (existence + abnormality claims), evidence head trained on SLAKE TRAIN annotations, fusion "
          "cross-fitted on SLAKE train (out-of-fold); claim path and AGCA off for VQA-RAD by its DEV split. "
          "† uses SLAKE train annotations; the baselines are zero-shot. No setting was selected on a test split.")


def table_xix():
    """Table XIX (2026-09-27): error analysis of the claim path (E24 instrumented re-runs)."""
    import collections
    print("TABLE XIX. Claim-path error analysis (seed 0; outcome vs the backbone on the same questions). "
          "Broken answers split by cause: evidence miss (gold yes, e < 0.5), evidence false alarm "
          "(gold no, e >= 0.5), fusion error (evidence on the right side, fused answer wrong).")
    hdr = (f"{'Benchmark':12s}{'claims/Qs':>12s}{'cover':>7s}{'fixed':>7s}{'broken':>8s}{'net':>6s}"
           f"{'both✗':>7s}{'agree':>7s} | {'ev.miss':>8s}{'ev.FA':>7s}{'fusion':>8s}")
    print(hdr); print("-" * len(hdr))
    for d in sorted(glob.glob(str(R / "E24" / "E24_*_analysis_s0"))):
        mj = json.loads((Path(d) / "metrics.json").read_text()); m = mj["metrics"]
        rows = [json.loads(l) for l in open(Path(d) / "rows.jsonl")]
        br = [r for r in rows if r["outcome"] == "broken"]
        def ev_yes(r):
            e = r.get("evidence")
            if not isinstance(e, (int, float)):
                return None
            if r["kind"] == "abnormality":
                # stored evidence is the abnormality score s; "yes" evidence is s or 1 − s by polarity
                return (e if r.get("polarity", 1) > 0 else 1.0 - e) >= 0.5
            return e >= 0.5
        cause = collections.Counter()
        for r in br:
            gy = bool(r["gold"]) if isinstance(r["gold"], bool) else None
            ey = ev_yes(r)
            if gy is None or ey is None:
                cause["n/a"] += 1
            elif gy and not ey:
                cause["miss"] += 1
            elif (not gy) and ey:
                cause["fa"] += 1
            else:
                cause["fusion"] += 1
        oc = m["outcomes"]
        print(f"{mj['manifest']['benchmark']:12s}{m['n_claim']:>5d}/{m['n_questions']:<6d}{100*m['claim_coverage']:6.1f}%"
              f"{oc.get('fixed', 0):>7d}{oc.get('broken', 0):>8d}{m['net_gain_questions']:>+6d}"
              f"{oc.get('both_wrong', 0):>7d}{100*m['agree_with_stored']:6.1f}% | "
              f"{cause['miss']:>8d}{cause['fa']:>7d}{cause['fusion']:>8d}")
        for k in m.get("by_kind", {}):
            o = m.get(f"outcomes_{k}", {})
            print(f"{'  ' + k:24s}{'':7s}{o.get('fixed', 0):>7d}{o.get('broken', 0):>8d}"
                  f"{o.get('fixed', 0) - o.get('broken', 0):>+6d}{o.get('both_wrong', 0):>7d}")



def _agg(method, bench, key, scale=1.0, nd=3, seed=None):
    v = cells(method, bench, key, seed=seed)
    if not v:
        return "TBD"
    mu = st.mean(v) * scale; sd = (st.stdev(v) * scale if len(v) > 1 else 0.0)
    out = f"{mu:.{nd}f}±{sd:.{nd}f}({len(v)})"
    CELL_REGISTRY.setdefault((method, bench, key, seed), {}).setdefault(out, set()).add(_CURRENT_TABLE[0])
    return out


CONTROL_ROWS = [("GROUND-X v2.3 (ours)", "ground_gx23"), ("  shuffled ontology (control)", "ground_gx23_shuffled"),
                ("  random geometry (control)", "ground_gx23_random"), ("  w/o S-CRD", "ground_gx23_noscrd")]


def table_v_legacy():
    cols = [("captions", "ocr_in", "OCR-in ↑", 100), ("captions", "ocr_held", "OCR-held ↑", 100), ("captions", "ovc_in", "OVC ↓", 1)]
    print("TABLE V-legacy (appendix). OCR/OVC with the pre-2026-09-30 extractor on the v21 `data/ontology` split, "
          "as computed at generation time by ground/eval/captions.py (kept for reproducibility; superseded by Table V / E44).")
    hdr = f"{'Method':28s}" + "".join(f"{c[2]:>13s}" for c in cols); print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS:
        print(f"{label:28s}" + "".join(f"{fmt(key, b, k, sc):>13s}" for b, k, _, sc in cols))


def table_xx():
    print("TABLE XX. Activated held-out constraints (E36; captions n=500, mean±std over seeds; strict extractor). "
          "T_held (v23c): 909 ⊑ / 829 ⊥ / 2,526 role axioms, of which 34 ⊑ and 1 ⊥ are entailed by T_train and excluded (E34); role axioms are not evaluable from text (0 activated by construction). Descendant closure under T_train ∪ T_held is used, so a held pair A ⊓ B ⊑ ⊥ is exercised by any x ⊑* A, y ⊑* B — unlike the declared-pair OCR-held column of Table V, which therefore saturates. "
          "'opportunities' = extracted same-entity/is-a assertions touching a held-out disjointness family; a violation pairs an "
          "A-descendant with a B-descendant on one entity; 'consistency | eligible' = 1 − violating generations / generations that mention "
          "a concept under a held-out family. Subsumption: is-a assertions whose subject is under a held-out C ⊑ D; correct = object is an ancestor; "
          "violating = object closed-disjoint with the held-out parent.")
    cols = [("disj_eligible_frac", "elig ⊥", 100, 1), ("disj_assertion_opportunities", "opport.", 1, 1), ("disj_violations", "viol ⊥", 1, 1),
            ("disj_violation_rate_per_opportunity", "viol/opp", 100, 2), ("disj_consistency_given_eligible", "cons|elig", 100, 1),
            ("disj_axioms_activated", "#⊥ act.", 1, 1), ("sub_activated_isa", "isa ⊑ act.", 1, 1), ("sub_correct_isa", "isa ok", 1, 1),
            ("sub_violations", "viol ⊑", 1, 1), ("mentions_per_gen", "mentions/gen", 1, 1), ("ocr_in_v23c", "OCR-in", 100, 1), ("ocr_held_v23c", "OCR-held", 100, 1)]
    hdr = f"{'Method':30s}" + "".join(f"{c[1]:>15s}" for c in cols); print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS + CONTROL_ROWS[1:]:
        print(f"{label:30s}" + "".join(f"{_agg(key, 'heldact', k, sc, nd):>15s}" for k, _, sc, nd in cols))


def table_xxi():
    print("TABLE XXI. Accuracy–hallucination–informativeness trade-off on the saved captions (E42; COCO val n=500, mean±std over seeds). "
          "Object precision/recall/F1 vs the CHAIR gold objects; length in words; refusal = empty or refusal opening.")
    cols = [("object_precision", "obj-P ↑", 100, 1), ("object_recall", "obj-R ↑", 100, 1), ("object_f1", "obj-F1 ↑", 100, 1),
            ("words_per_caption", "words", 1, 1), ("object_mentions_per_caption", "obj/cap", 1, 2), ("correct_objects_per_caption", "correct/cap", 1, 2), ("refusal_rate", "refusal", 100, 1)]
    hdr = f"{'Method':30s}" + "".join(f"{c[1]:>15s}" for c in cols); print(hdr); print("-" * len(hdr))
    for label, key in METHOD_ROWS + CONTROL_ROWS[1:]:
        print(f"{label:30s}" + "".join(f"{_agg(key, 'tradeoff', k, sc, nd):>15s}" for k, _, sc, nd in cols))


def table_xxii():
    p = R / "E39" / "E39_stats_v2_s0" / "metrics.json"
    if not p.exists():
        print("TABLE XXII. (E39 pending)"); return
    m = json.loads(p.read_text())["metrics"]
    print(f"TABLE XXII. Statistics v2 (E39): GROUND-X v2.3 vs backbone and vs every block-A baseline on POPE with IMAGE-CLUSTERED paired bootstrap "
          f"(B={m['B']}, images resampled, matched seeds, pooled n per pair); reasoning benchmarks: example-level paired bootstrap vs backbone with a "
          f"non-inferiority margin of 1.0 pp (NI = lower CI bound of Δ > −1.0). p_Holm over the whole family of {m['holm_family_size']} tests.")
    print(f"{'Comparison':34s}{'Δ (pp)':>10s}{'95% CI':>20s}{'p':>9s}{'p_Holm':>9s}{'images':>8s}")
    for other, r in m["pope"].items():
        for k in ("accuracy", "f1_random", "f1_popular", "f1_adversarial"):
            v = r[k]; ph = m["p_holm"].get(f"pope:{other}:{k}", float("nan"))
            print(f"{'POPE ' + k + ' vs ' + other:34s}{v['delta']*100:>+10.2f}{'[' + f'{v['ci_lo']*100:+.2f}, {v['ci_hi']*100:+.2f}' + ']':>20s}{v['p']:>9.4f}{ph:>9.4f}{v['n_images']:>8d}")
    for b, v in m["reasoning"].items():
        ph = m["p_holm"].get(f"reasoning:{b}", float("nan"))
        print(f"{b + ' vs backbone (NI ' + ('yes' if v['non_inferior_at_1pp'] else 'no') + ')':34s}{v['delta']*100:>+10.2f}{'[' + f'{v['ci_lo']*100:+.2f}, {v['ci_hi']*100:+.2f}' + ']':>20s}{v['p']:>9.4f}{ph:>9.4f}{v['n']:>8d}")


def table_xi_b():
    p = R / "E43" / "E43_efficiency_extras_s0" / "metrics.json"
    if not p.exists():
        print("TABLE XI-b. (E43 pending)"); return
    m = json.loads(p.read_text())["metrics"]
    print("TABLE XI-b. Trainable parameters and training cost (E43). Backbone 8.29 B frozen. Stage-2 wall-clock per seed on one A6000 "
          "(cards shared with other jobs at times → upper bound); Stage-1 geometry ≈ 0.43 h per seed.")
    for k, v in m["trainable_params_stage2"].items():
        print(f"  trained   {k:14s} {v/1e6:8.2f} M")
    print(f"  trained   {'TOTAL':14s} {m['trainable_total_M']:8.2f} M")
    for k, v in m["frozen_or_offline_params"].items():
        print(f"  not trained in Stage 2: {k}: {v/1e6:.2f} M")
    s2 = {k: v for k, v in m["stage2_training_wall_h_per_seed"].items() if k.startswith("GX23s") and k[5].isdigit()}
    print(f"  Stage-2 wall-clock (deployed seeds): " + ", ".join(f"{k.split('_')[0]}={v} h" for k, v in sorted(s2.items())) + f"; Stage-1: {m['stage1_training_wall_h_per_seed']}")


def table_ix_b():
    p = R / "E34" / "E34_ontology_audit_s0" / "metrics.json"
    if not p.exists():
        print("TABLE IX-b. (E34 pending)"); return
    m = json.loads(p.read_text())["metrics"]
    print("TABLE IX-b. Ontology audit (E34) and clean-reference fidelity (E41). Held-out axioms entailed by the deployed T_train under EL⊥ "
          "closure (must be 0 for a valid holdout); unsatisfiable concepts after role-filler and subsumption propagation; fidelity of every E09 "
          "corrupted/reduced geometry against its OWN T-Box and against the CLEAN deployed T-Box (seed 0–2).")
    print(f"  held-out axioms entailed by T_train: {m['held_entailed_by_train']} of {m['held_n']}")
    print(f"  unsatisfiable concepts: {m['unsat']}")
    print(f"  axiom counts: sub {m['counts']['sub']['n']}, disj {m['counts']['disj']['n']}, role {m['counts']['role']['n']} {m['counts']['role']['by_role']}")
    pr = R / "E34" / "E34_role_expressivity_s0" / "metrics.json"
    if pr.exists():
        e = json.loads(pr.read_text())["metrics"]
        print(f"  role translation expressivity (E34b): {e['pairs_with_2plus_fillers']} of {e['concept_role_pairs']} (concept, role) pairs have ≥2 fillers; "
              f"{e['pairs_with_disjoint_fillers']} pairs ({e['disjoint_filler_triples']} triples; {e['by_role']}) have DISJOINT fillers, which one translation cannot realise — e.g. {e['examples'][0]}")
    print(f"  {'variant':12s}{'fid vs own T-Box':>18s}{'fid vs clean T-Box':>20s}")
    for k, v in sorted(m["e41_clean_reference_fidelity"].items()):
        own = v.get("fidelity_vs_own_tbox", {}).get("overall"); cl = v["fidelity_vs_clean_tbox"]["overall"]
        print(f"  {k:12s}{(f'{own:.3f}' if own is not None else '—'):>18s}{cl:>20.3f}")



def table_xxiii():
    p = R / "E40" / "E40_image_overlap_s0" / "metrics.json"; pb = R / "E40" / "E40b_overlap_subsets_s0" / "metrics.json"
    if not p.exists():
        print("TABLE XXIII. (E40 pending)"); return
    m = json.loads(p.read_text())["metrics"]; b = json.loads(pb.read_text())["metrics"] if pb.exists() else {}
    print("TABLE XXIII (appendix). Image-level overlap between the Stage-2 instruction mixture (5 seeds; sources and unique images: "
          + ", ".join(f"{k} {v}" for k, v in m["train_sources"].items()) + ") and the evaluation image sets, by perceptual hash "
          "(dHash-64; exact / Hamming ≤ 4), and the GROUND-X − backbone Δ (pp, example-level paired bootstrap 95% CI) on the overlapping vs clean subsets (E40b).")
    print(f"{'benchmark':24s}{'eval imgs':>10s}{'exact':>7s}{'near':>6s}{'main source':>14s}{'Δ overlap [CI] (n)':>30s}{'Δ clean [CI] (n)':>30s}")
    key = {"pope": "pope", "okvqa": "okvqa", "scienceqa": "scienceqa", "muslr": "muslr", "aokvqa": "aokvqa", "gqa": "gqa", "captions_coco_val2014": "captions_chair_s", "mmmu": None, "amber": None}
    for bench, v in m["overlap"].items():
        src = max(v["exact_by_source"].items(), key=lambda x: x[1]) if v["exact_by_source"] else ("—", 0)
        def cell(part):
            r = b.get(key.get(bench) or "", {}).get(part, {})
            return f"{r['delta']*100:+.2f} [{r['ci_lo']*100:+.2f},{r['ci_hi']*100:+.2f}] ({r['n']})" if r.get("n") else "—"
        print(f"{bench:24s}{v['n_eval_images']:>10d}{v['exact']:>7d}{v['near_le4']:>6d}{(src[0] if src[1] else '—'):>14s}{cell('overlap'):>30s}{cell('clean'):>30s}")



def table_xxiv():
    p = sorted((R / "E37").glob("E37_*_grounding_audit_*/metrics.json")) if (R / "E37").exists() else []
    if not p:
        print("TABLE XXIV. (E37 grounding audit pending)"); return
    m = json.loads(p[0].read_text())["metrics"]
    print("TABLE XXIV. Direct evaluation of the image ABox and the router (E37; COCO val2014 CHAIR images, seed 0, n=500; deployed lens L27). "
          "Detection over the 79 COCO categories with a T-Box concept (image-level ê vs instance gold) at τ=0.5 and at the deployed entity threshold τ_e; "
          "ABox entities are cell clusters, so an entity is credited when its centre lies inside a gold box of a compatible (⊑*) category; "
          "the router is audited on the backbone's own caption (teacher-forced) at the EMITTING position q−1 of each lexicon mention (the decoder state that produces the mention token; "
          "same-position scoring is shown for reference). Oracle-ABox rows: Table VII.")
    d = m["abox_detection"]; t = d["at_deployed_tau_e"]; e = m["abox_entity_rates"]; r = m["router"]; n = m["abox_entities"]
    print(f"  ABox detection: AUC {d['auc']:.3f}  ECE {d['ece10']:.3f};  τ=0.5: P {d['precision']*100:.1f} R {d['recall']*100:.1f} F1 {d['f1']*100:.1f};  τ_e={t['threshold']:.2f}: P {t['precision']*100:.1f} R {t['recall']*100:.1f} F1 {t['f1']*100:.1f}  ({d['n_category_decisions']} decisions)")
    print(f"  entities: {n['entities']} on {m['n_images']} images, {e['coco_typed_entity_frac']*100:.1f}% COCO-typed; of those {e['coco_typed_entity_centre_in_gold_frac']*100:.1f}% have their centre in a compatible gold box; "
          f"gold instances covered by ≥1 entity centre {e['gold_instance_covered_by_centre_frac']*100:.1f}%, by ≥2 (split) {e['gold_instance_split_2plus_entities_frac']*100:.1f}%  (IoU≥0.5 matches: {e['matched_frac_iou50']*100:.1f}% — not a meaningful criterion for cell clusters)")
    print(f"  hierarchy lift: ancestors of a detected gold category also ≥0.5 in {m['hierarchy_lift_ancestor_detected']*100:.1f}% of {m['lift_checks']} checks")
    print(f"  router @ q−1 of {r['mention_positions']} mention tokens: top-1 {r['top1_acc']*100:.1f}%  top-8 {r['top8_acc']*100:.1f}%  (first token of a mention: {r['first_top1_acc']*100:.1f}% / {r['first_top8_acc']*100:.1f}%, n={r['first_token_positions']});  same-position: {r['top1_acc_samepos']*100:.1f}% / {r['top8_acc_samepos']*100:.1f}%")
    print(f"  abstention: mean p_t {r['mention_mean_p']:.2f} before mention tokens vs {r['nonmention_mean_p']:.2f} elsewhere; {r['nonmention_routed_frac']*100:.1f}% of {r['nonmention_positions']} non-mention positions still routed (p_t > .5)")


def table_xxv():
    rows = [("GROUND-X v2.3", "ground_gx23_cert2"), ("  shuffled ontology", "ground_gx23_shuffled_cert2"), ("  random geometry", "ground_gx23_random_cert2")]
    if not any(cells(k, "certify", "e32_entity_consistency_rate") for _, k in rows):
        print("TABLE XXV. (E32 certification v2 pending)"); return
    print("TABLE XXV. Certification v2 (E32; captions n=200, 5 seeds). Local certificate (Prop. 1, m=0.05) per assertion; ENTITY-level: the locally certified assertions of one mention scope checked jointly against Disj* (the Dog(e)∧Vehicle(e) case); factual accuracy of certified vs uncertified assertions against COCO gold objects; coverage = certified assertions / concept mentions. Roles are not certified.")
    cols = [("ccr_assertion", "CCR_assert", 100, 1), ("e32_entity_groups_multi", "multi-ent. groups", 1, 1), ("e32_entity_consistency_rate", "entity-consistent", 100, 1),
            ("e32_gens_locally_certified_but_entity_inconsistent", "local ok∧entity bad", 1, 1), ("e32_factual_acc_certified", "factual|cert", 100, 1),
            ("e32_factual_acc_uncertified", "factual|uncert", 100, 1), ("e32_n_checkable_certified", "n cert checkable", 1, 0), ("e32_certificate_coverage_of_mentions", "coverage", 100, 1)]
    hdr = f"{'Model':26s}" + "".join(f"{c[1]:>20s}" for c in cols); print(hdr); print("-" * len(hdr))
    for label, key in rows:
        print(f"{label:26s}" + "".join(f"{_agg(key, 'certify', k, sc, nd):>20s}" for k, _, sc, nd in cols))



def table_xxvi():
    rows = [("Qwen2.5-VL-7B [2]", "qwen2_5_vl_7b"), ("VCD [16]", "vcd"), ("OPERA [17]", "opera"), ("SPIN [18]", "spin"),
            ("KG/Ontology-RAG [13]", "kg_rag"), ("Post-hoc DL verifier [14]", "posthoc_verifier"), ("GROUND-X v2.3 (ours)", "ground_gx23")]
    print("TABLE XXVI. Additional hallucination benchmarks (E27): MME hallucination subsets (existence / count / position / color; n=240, official prompt) "
          "and HallusionBench image split (VD / VS; n=951; yes/no on gt_answer). Accuracy and per-category F1; GROUND-X at 3 seeds (checkpoints), "
          "deterministic baselines at seed 0 on the full sets. Claim-parser v4.2.5: only bare existence questions reach the claim path.")
    cols = [("mme_hal", "accuracy", "MME acc", 100), ("mme_hal", "f1_existence", "exist. F1", 100), ("mme_hal", "f1_count", "count F1", 100),
            ("mme_hal", "f1_position", "position F1", 100), ("mme_hal", "f1_color", "color F1", 100),
            ("hallusionbench", "accuracy", "HB acc", 100), ("hallusionbench", "f1_VD", "HB-VD F1", 100), ("hallusionbench", "f1_VS", "HB-VS F1", 100)]
    hdr = f"{'Method':28s}" + "".join(f"{c[2]:>14s}" for c in cols); print(hdr); print("-" * len(hdr))
    for label, key in rows:
        print(f"{label:28s}" + "".join(f"{fmt(key, b, k, sc):>14s}" for b, k, _, sc in cols))


def table_xxvii():
    print("TABLE XXVII. Inference-time component grid (E50) on the trained GROUND-X checkpoints (3 seeds; full model 5) and the POES-scale "
          "DEV sweep (η × trained η₀; GQA-dev n=500, seeds 0–2; selection on DEV only). AGCA off = λ=0.")
    print(f"{'POPE-adv F1':22s}{'AGCA on':>16s}{'AGCA off':>16s}")
    for lab, on, off in (("fusion on", "ground_gx23", "ground_gx23_agcaoff"), ("fusion off", "ground_gx23_nofusion", "ground_gx23_nofusion_agcaoff")):
        print(f"{lab:22s}{fmt(on, 'pope', 'f1_adversarial'):>16s}{fmt(off, 'pope', 'f1_adversarial'):>16s}")
    print(f"{'CHAIR_s / OCR-in':22s}{'AGCA on':>30s}{'AGCA off':>30s}")
    for lab, on, off in (("S-CRD on", "ground_gx23", "ground_gx23_agcaoff"), ("S-CRD off", "ground_gx23_noscrd", "ground_gx23_noscrd_agcaoff")):
        print(f"{lab:22s}{fmt(on, 'captions', 'chair_s') + ' / ' + fmt(on, 'captions', 'ocr_in'):>30s}{fmt(off, 'captions', 'chair_s') + ' / ' + fmt(off, 'captions', 'ocr_in'):>30s}")
    print("  POES scale η (GQA-dev accuracy):")
    eta0 = "ground_gx23_lam0.5"     # the deployed inference config (λ=0.5, k=8, η=0) on GQA-dev at 3 seeds — same cells as the λ/k sweeps
    print(f"    η=0 (deployed) {fmt(eta0, 'gqa_dev', 'accuracy'):>16s}   " + "   ".join(f"η={e} {fmt(f'ground_gx23_eta{e}_dev', 'gqa_dev', 'accuracy')}" for e in ("0.25", "0.5", "1", "2")))
    print("  POES scale η (presence-dev F1 / accuracy, n=600):")
    print(f"    η=0 (deployed) {fmt('ground_gx23_full_dev', 'presence_dev', 'f1_dev') + ' / ' + fmt('ground_gx23_full_dev', 'presence_dev', 'acc_dev'):>28s}   " + "   ".join(f"η={e} {fmt(f'ground_gx23_eta{e}_dev', 'presence_dev', 'f1_dev')} / {fmt(f'ground_gx23_eta{e}_dev', 'presence_dev', 'acc_dev')}" for e in ("0.25", "0.5", "1", "2")))


def table_xxviii():
    print("TABLE XXVIII. Geometry dimension sensitivity (E51; seed 0; Stage 1 and Stage 2 retrained per d on the v23c T-Box; d=128 is the deployed model).")
    hdr = f"{'d_E = d_H':12s}{'fidelity':>10s}{'CCR_assert':>12s}{'POPE-adv F1':>13s}{'CHAIR_s':>10s}{'OCR-in':>10s}"; print(hdr); print("-" * len(hdr))
    for d in (64, 128, 256):
        g = CK / ("geometry_v23_s0" if d == 128 else f"geometry_v23_d{d}_s0") / "stage1_metrics.json"
        fid = f"{json.loads(g.read_text())['fidelity_final']*100:.1f}" if g.exists() else "TBD"
        m = "ground_gx23" if d == 128 else f"ground_gx23_d{d}"
        print(f"{d:<12d}{fid:>10s}{fmt(m, 'certify', 'ccr_assertion', seed=0):>12s}{fmt(m, 'pope', 'f1_adversarial', seed=0):>13s}{fmt(m, 'captions', 'chair_s', seed=0):>10s}{fmt(m, 'captions', 'ocr_in', seed=0):>10s}")


def table_xxix():
    print("TABLE XXIX. Mechanistic diagnostics on DEV data (E45–E49, E52; seed-0 checkpoint). Every value is read from the analysis metrics JSON named in brackets.")
    def J(rel):
        p = R / rel / "metrics.json"
        return json.loads(p.read_text())["metrics"] if p.exists() else None
    m = J("E46/E46_geometry_diagnostics_s0")
    if m: print(f"  [E46] exact ⊑ satisfaction {100*m['fidelity_sub_exact']:.1f}% of {m['n_sub_axioms']:,}; narrow coords per box median {m['active_coords_per_concept']['median']:.0f}/128; "
                f"cone ψ≥89° for {100*m['cones']['trained']['psi_ge_89deg_frac']:.1f}% of parents (init {100*m['cones']['init']['psi_ge_89deg_frac']:.1f}%); inside-cone {100*m['cones']['trained']['cone_inside_frac']:.0f}% (init {100*m['cones']['init']['cone_inside_frac']:.0f}%)")
    m = J("E45/E45_latent_metrics_s0")
    if m: print(f"  [E45] 10-NN purity (balanced, chance {m['knn10_purity_chance_balanced']:.3f}): backbone h {m['backbone_h']['knn10_purity_balanced']:.3f}, GROUND x {m['ground_x']['knn10_purity_balanced']:.3f}; "
                f"silhouette {m['backbone_h']['silhouette_cosine_balanced']:.3f} vs {m['ground_x']['silhouette_cosine_balanced']:.3f} ({m['n_mentions']} mentions)")
    m = next((J(p.relative_to(R).parent.as_posix()) for p in sorted((R / "E47").glob("E47_ground_gx23_poes_movement_n*_s0/metrics.json"))), None)
    if m: print(f"  [E47] POES trained step (η₀×1; deployed η=0): box energy ↓ for {100*m['frac_energy_decreased']:.1f}% of {m['n_mentions']} mentions ({m['box_energy_before_mean']:.3f}→{m['box_energy_after_mean']:.3f}); "
                f"inside-box {100*m['inside_box_before']:.1f}%→{100*m['inside_box_after']:.1f}%; cos {m['cos_mean']:.4f}; rel. step {m['rel_step_mean']:.3f}")
    m = J("E48/E48_attention_stats_s0")
    if m: print(f"  [E48] AGCA λ={m['lambda_deployed']}: attention-row L1 change {m['attn_l1_change_mean']:.3f} (max {m['attn_l1_change_max']:.3f}); mass on mention boxes {m['mass_on_mention_boxes_lam0_mean']:.3f}→{m['mass_on_mention_boxes_lamdep_mean']:.3f} "
                f"({m['n_with_abox_entity']} pairs); bias mean |b| {m['bias_mean_abs']:.2f} ({m['n_mention_layer_pairs']} mention×layer pairs, {m['n_images']} images)")
    m = J("E49/E49_scrd_contested_stats_s0")
    if m: print(f"  [E49] S-CRD: {m['n_penalty_applications']:,} penalty applications, {m['n_contested']:,} on contested tokens (p≥{m['contested_threshold_p_before']}); COCO-checkable {m['n_contested_coco_checkable']}: "
                f"absent from gold {m['n_absent_from_gold']} ({100*m['frac_absent_among_checkable']:.0f}%), present {m['n_present_in_gold']}; mean Δp {m['mean_drop_contested']:.3f} (absent {m['mean_drop_absent']:.3f}, present {m['mean_drop_present']:.3f})")
    m = J("E52/E52_router_confusion_s0")
    if m:
        pc = m["per_category"]; print(f"  [E52] router exact-concept top-1 {100*m['top1_acc']:.1f} / top-5 {100*m['top5_acc']:.1f} / top-8 {100*m['top8_acc']:.1f} ({m['n_mention_tokens']:,} mention tokens); "
                                      f"top-1 by category: " + ", ".join(f"{k} {100*pc[k]['top1']:.0f}" for k in m["categories"] if pc[k]["n"] >= 20)
                                      + f"; routed to person-category: animal {100*m['confusion_row_norm']['animal']['person']:.0f}%, vehicle {100*m['confusion_row_norm']['vehicle']['person']:.0f}%")


def table_xxx():
    print("TABLE XXX. G06 corrected-runtime re-evaluation (E54, METHODOLOGY 4.2.6: entity-scoped conflict = bounded Eq. 7 maximum) vs the "
          "legacy summed-conflict cells (v4.2.5, `ground_gx23`). Same checkpoints, seeds, benchmark files and harness; only the conflict "
          "computation (and, for γ_O=8, the DEV re-selected S-CRD conflict weight; ADR-008) differs. Config-A cells (POPE, AMBER-d, certify) are shared by the two corrected rows. OCR-in/OVC: strict extractor (E44 rescoring of the saved captions). γ_O=8 is the deployed corrected configuration (selected on DEV before test evaluation). Row 4 (v4.2.7, ADR-009): claim score = paper Eq. 14 (same-entity), config-A cells from `ground_gx23s`, config-B cells shared with row 3.")
    cols = [("pope", "f1_adversarial", "POPE-adv F1", 100), ("pope", "accuracy", "POPE acc", 100), ("captions", "chair_s", "CHAIR_s ↓", 100), ("captions", "chair_i", "CHAIR_i ↓", 100),
            ("ocr2", "ocr_in", "OCR-in strict ↑", 100), ("ocr2", "ovc_in", "OVC strict ↓", 1), ("amber_d", "descriminative_task_f1", "AMBER-d F1", 1), ("amber_g", "generative_task_chair", "AMBER-g CHAIR ↓", 1),
            ("mmhal", "mmhal_score", "MMHal ↑", 1), ("certify", "ccr_assertion", "CCR_assert", 100)]
    hdr = f"{'Method':34s}" + "".join(f"{c[2]:>15s}" for c in cols); print(hdr); print("-" * len(hdr))
    cfgA = {"pope", "amber_d", "certify"}      # config-A benchmarks do not use S-CRD: the γ_O=8 row shares the ground_gx23c cells
    for label, key in (("GROUND-X v2.3 (legacy conflict sum)", "ground_gx23"), ("GROUND-X v2.3 (Eq. 7 max, γ_O=1)", "ground_gx23c"), ("GROUND-X v2.3 (Eq. 7 max, γ_O=8 DEV-sel.)", "ground_gx23c8"),
                       ("GROUND-X v2.3 (+ same-entity claim, v4.2.7)", "ground_gx23s")):
        def pick(b):
            if key == "ground_gx23c8" and b in cfgA: return "ground_gx23c"
            if key == "ground_gx23s" and b not in cfgA: return "ground_gx23c8"      # config-B cells unchanged by the claim rule
            if key == "ground_gx23s" and b == "certify": return "ground_gx23c"       # the certificate does not use the claim path
            return key
        print(f"{label:34s}" + "".join(f"{fmt(pick(b), b, k, sc):>15s}" for b, k, _, sc in cols))


def table_xxxi():
    print("TABLE XXXI. G08 — claim-fusion ablation isolated under the deployed v4.2.7 configuration (E55/E56; seeds 0–2 unless stated). "
          "Inference-only: same checkpoints, same frozen environment, only GROUND_FUSION removed. Captions do not use the claim branch "
          "(byte-identical outputs, G08 report), so CHAIR cells are the full-model cells by construction.")
    cols = [("pope", "accuracy", "POPE acc", 100), ("pope", "f1_adversarial", "POPE-adv F1", 100), ("amber_d", "descriminative_task_f1", "AMBER-d F1", 1),
            ("captions", "chair_s", "CHAIR_s ↓", 100), ("gqa", "accuracy", "GQA", 100), ("mmmu", "accuracy", "MMMU", 100)]
    hdr = f"{'Configuration':40s}" + "".join(f"{c[2]:>15s}" for c in cols); print(hdr); print("-" * len(hdr))
    for label, key in (("GROUND-X v2.3 (v4.2.7, deployed)", "ground_gx23s"), ("  w/o claim fusion (LM-only yes/no)", "ground_gx23s_nofusion")):
        cells_ = []
        for b, k, _, sc in cols:
            kk = "ground_gx23c8" if b == "captions" else key     # claim branch inert on captions: same cells for both rows
            cells_.append(("= full" if (b == "captions" and key.endswith("nofusion")) else fmt(kk, b, k, sc)))
        print(f"{label:40s}" + "".join(f"{c:>15s}" for c in cells_))
    print("  (legacy v4.2.5 pair, matched seeds 0–2: POPE-adv 86.9 → 85.7, POPE acc 89.0 → 87.5, CHAIR_s 32.7 → 32.7 (identical captions), GQA 59.8 → 59.8, MMMU 52.9 → 52.9, AMBER-d 87.0 → 87.2; see docs/G08_resolution_report.md)")


STUBS = {
    "XVI": "Human evaluation — blinded 200-item pack ready at "
           "reports/human_eval_pack/; awaits annotators.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    import io
    buf = io.StringIO()
    real_stdout = sys.stdout

    class Tee:
        def write(self, s):
            real_stdout.write(s); buf.write(s)
        def flush(self):
            real_stdout.flush()
    sys.stdout = Tee()

    order = ["I", "II", "III", "IV", "V", "V-legacy", "VI", "VII", "VIII", "IX", "IX-b", "X",
             "XI", "XI-b", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV", "XXV", "XXVI", "XXVII", "XXVIII", "XXIX", "XXX", "XXXI"]
    for t in order:
        if a.only and t != a.only:
            continue
        _CURRENT_TABLE[0] = t
        print("=" * 100)
        if t == "I":
            out = subprocess.run([sys.executable,
                                  str(ROOT / "scripts/table1_report.py")],
                                 capture_output=True, text=True)
            print(out.stdout.rstrip())
        elif t == "II":
            print((ROOT / "reports/manuscript_table_II.txt").read_text()
                  .rstrip())
        elif t == "III":
            table_iii()
        elif t == "IV":
            table_iv()
        elif t == "V":
            table_v()
        elif t == "VI":
            table_vi()
        elif t == "VII":
            table_vii()
        elif t == "VIII":
            table_viii()
        elif t == "IX":
            table_ix()
        elif t == "X":
            table_x()
        elif t == "XI":
            table_xi()
        elif t == "XII":
            table_xii()
        elif t == "XIII":
            table_xiii()
        elif t == "XIV":
            table_xiv()
        elif t == "XV":
            table_xv()
        elif t == "XVII":
            table_xvii()
        elif t == "XIX":
            table_xix()
        elif t == "V-legacy":
            table_v_legacy()
        elif t == "IX-b":
            table_ix_b()
        elif t == "XI-b":
            table_xi_b()
        elif t == "XX":
            table_xx()
        elif t == "XXI":
            table_xxi()
        elif t == "XXII":
            table_xxii()
        elif t == "XXIII":
            table_xxiii()
        elif t == "XXIV":
            table_xxiv()
        elif t == "XXV":
            table_xxv()
        elif t == "XXVI":
            table_xxvi()
        elif t == "XXVII":
            table_xxvii()
        elif t == "XXVIII":
            table_xxviii()
        elif t == "XXIX":
            table_xxix()
        elif t == "XXX":
            table_xxx()
        elif t == "XXXI":
            table_xxxi()
        else:
            print(f"TABLE {t}. {STUBS[t]}")
        print()
    sys.stdout = real_stdout
    out = ROOT / "reports/manuscript_tables.txt"
    out.write_text(buf.getvalue())
    print(f"saved → {out}")
    # E31 cross-table cell audit: a (method, benchmark, metric, seed-filter) key that renders
    # differently in two tables is a protocol inconsistency (the reviewer's Table 1 vs 5 case).
    shared = {k: v for k, v in CELL_REGISTRY.items() if len({t for ts in v.values() for t in ts}) > 1}
    conflicts = {" | ".join(map(str, k)): {val: sorted(ts) for val, ts in v.items()} for k, v in shared.items() if len(v) > 1}
    audit = {"n_cells_rendered": len(CELL_REGISTRY), "n_keys_in_several_tables": len(shared), "conflicts": conflicts,
             "shared_keys": {" | ".join(map(str, k)): sorted({t for ts in v.values() for t in ts}) for k, v in shared.items()}}
    (ROOT / "reports/stats").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports/stats/e31_cell_audit.json").write_text(json.dumps(audit, indent=1))
    print(f"[E31] {len(CELL_REGISTRY)} cells; {len(shared)} keys appear in several tables; conflicts: {len(conflicts)}")
    for k, v in conflicts.items():
        print("  CONFLICT", k, v)


if __name__ == "__main__":
    main()
