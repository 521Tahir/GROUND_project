#!/usr/bin/env python3
"""build_extended_table_final.py — Rebuild extended Table 2 adding GROUND-v2-Improved row.

Reads:
  outputs/table2_extended/ocr_{method}.json
  outputs/table2_extended/ece_{method}.json
  outputs/table2_extended/concepts_{method}.json
  /ceph_data/tahirahmad/GROUND/outputs/ground_v2_improved_table2.json  (benchmark acc)

Writes:
  outputs/table2_extended/table2_extended_final.csv
  outputs/table2_extended/table2_extended_final.md
  outputs/table2_extended/table2_extended_final.tex
"""
from __future__ import annotations
import json, sys, math
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np

OUTDIR  = Path("outputs/table2_extended")
N_BOOT  = 10_000
RNG     = 42

METHODS_ORDER = [
    ("internvl2_5",         "InternVL2.5"),
    ("mplug_owl3",          "mPLUG-Owl3"),
    ("llava_1_5",           "LLaVA-1.5"),
    ("llava_next",          "LLaVA-NeXT"),
    ("spin",                "SPIN"),
    ("vcd",                 "VCD"),
    ("kg_onto_rag",         "KG/Onto-RAG"),
    ("qwen2_5_vl",          "Qwen2.5-VL"),
    ("crd_only",            "CRD-only"),
    ("ground",              "GROUND"),
    ("ground_v2",           "GROUND-v2"),
    ("ground_v2_improved",  "GROUND-v2-Impr."),
    ("ground_v2_multistage", "GROUND-v2-MS"),
]

DS_KEYS   = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa_img", "mmmu", "muslr"]
DS_LABELS = {
    "pope":          "POPE-F1",
    "aokvqa":        "A-OKVQA",
    "okvqa":         "OK-VQA",
    "gqa":           "GQA",
    "scienceqa_img": "ScienceQA",
    "mmmu":          "MMMU",
    "muslr":         "MuSLR",
}
DS_ALIASES = {
    "scienceqa": "scienceqa_img",
    "scienceqa_img": "scienceqa_img",
}
SEEDS = [13, 42, 100]


# ── bootstrap ─────────────────────────────────────────────────────────────────
def bci(vals, n_boot=N_BOOT, seed=RNG):
    if not vals: return float("nan"), float("nan"), float("nan"), float("nan")
    a = np.array(vals, dtype=float)
    m = float(a.mean()); s = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    if len(a) == 1: return m, s, m, m
    rng = np.random.default_rng(seed)
    b = rng.choice(a, (n_boot, len(a)), replace=True).mean(1)
    return m, s, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt_acc(m, s, lo, hi):
    if np.isnan(m): return "—"
    return f"{m:.1f}±{s:.1f}"

def fmt_full(m, s, lo, hi, scale=1, prec=2):
    if np.isnan(m): return "—"
    f = f".{prec}f"
    return f"{m*scale:{f}}±{s*scale:{f}} [{lo*scale:{f}},{hi*scale:{f}}]"


# ── load accuracy data ─────────────────────────────────────────────────────────
def load_accuracy() -> dict:
    """Returns {method_key: {ds_key: [val_per_seed]}}."""
    acc = {}

    # Load baseline accuracy from table2_extended.csv (authoritative source)
    old_csv = OUTDIR / "table2_extended.csv"
    if old_csv.exists():
        import csv
        with open(old_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                method_name = row.get("Method", "").strip()
                method_key  = {v: k for k, v in METHODS_ORDER}.get(method_name)
                if method_key is None: continue
                ds_map2 = {"POPE_F1": "pope", "A_OKVQA": "aokvqa", "OK_VQA": "okvqa",
                           "GQA": "gqa", "ScienceQA": "scienceqa_img",
                           "MMMU": "mmmu", "MuSLR": "muslr"}
                m_acc = {}
                for col, ds in ds_map2.items():
                    val_str = row.get(col, "").strip()
                    if val_str and val_str != "—":
                        try:
                            m_acc[ds] = [float(val_str.split("±")[0])]
                        except (ValueError, IndexError): pass
                if m_acc:
                    acc[method_key] = m_acc

    # Load GROUND-v2-Improved accuracy from saved JSON (3 seeds)
    improved_json = Path("/ceph_data/tahirahmad/GROUND/outputs/ground_v2_improved_table2.json")
    if improved_json.exists():
        d = json.loads(improved_json.read_text())
        improved_acc = {}
        DS_MAP = {"pope": "pope", "aokvqa": "aokvqa", "okvqa": "okvqa",
                  "gqa": "gqa", "scienceqa": "scienceqa_img", "mmmu": "mmmu", "muslr": "muslr"}
        for ds_src, ds_dst in DS_MAP.items():
            entry = d.get("datasets", {}).get(ds_src, {})
            vals = [entry.get("s13"), entry.get("s42"), entry.get("s100")]
            vals = [v for v in vals if v is not None]
            if vals:
                improved_acc[ds_dst] = vals
        acc["ground_v2_improved"] = improved_acc

    # Load GROUND-v2-MS accuracy from JSONL predictions (3 seeds)
    import re as _re
    def _norm(t):
        t = str(t).lower().strip()
        t = _re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())
    _letter_re = _re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _choice_re  = _re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", _re.MULTILINE)
    def _resolve_letter(pred, prompt):
        m = _letter_re.match(str(pred))
        if not m: return pred
        letter = m.group(1).upper()
        opts = {}
        for om in _choice_re.finditer(prompt):
            opts[om.group(1).upper()] = om.group(2).strip()
        return opts.get(letter, pred)
    def _is_correct(pred, gold, prompt):
        pred_r = _resolve_letter(pred, prompt)
        p, g = _norm(pred_r), _norm(gold)
        return float(p == g or (g and g in p) or (g and p in g))

    DS_MAP_JSONL = {"pope": "pope", "aokvqa": "aokvqa", "okvqa": "okvqa",
                    "gqa": "gqa", "scienceqa": "scienceqa_img",
                    "mmmu": "mmmu", "muslr": "muslr"}
    ms_acc = {}
    for seed in SEEDS:
        path = OUTDIR / f"preds_ground_v2_multistage_s{seed}.jsonl"
        if not path.exists(): continue
        by_ds: dict = {}
        for line in path.open():
            try:
                r = json.loads(line)
            except Exception: continue
            ds_raw = r.get("dataset", "")
            ds_key = DS_MAP_JSONL.get(ds_raw)
            if ds_key is None: continue
            correct = _is_correct(r.get("prediction",""), r.get("answer",""), r.get("prompt",""))
            by_ds.setdefault(ds_key, []).append(correct)
        for ds_key, vals in by_ds.items():
            if vals:
                ms_acc.setdefault(ds_key, []).append(float(np.mean(vals)) * 100)
    if ms_acc:
        acc["ground_v2_multistage"] = ms_acc

    return acc


# ── load extended metrics ──────────────────────────────────────────────────────
def load_metric_json(fname_pattern: str, key_fn) -> dict:
    """Generic loader for OCR/Concept/ECE JSON files.
    Returns {method_key: {ds_key: [val_per_seed]}}.
    """
    results = {}
    for method_key, _ in METHODS_ORDER:
        path = OUTDIR / fname_pattern.format(method=method_key)
        if not path.exists(): continue
        d = json.loads(path.read_text())
        method_vals = {}
        for ds_key in DS_KEYS:
            ds_aliases = [ds_key, ds_key.replace("_img","")]
            seed_vals = []
            for da in ds_aliases:
                if da in d:
                    for seed in SEEDS:
                        v = key_fn(d[da].get(seed, d[da].get(str(seed), {})))
                        if v is not None: seed_vals.append(v)
                    break
            if seed_vals:
                method_vals[ds_key] = seed_vals
        if method_vals:
            results[method_key] = method_vals
    return results


def _ocr(r): return r.get("ocr") * 100 if isinstance(r, dict) and "ocr" in r else None
def _ovc(r): return r.get("ovc") if isinstance(r, dict) and "ovc" in r else None
def _f1(r):  return r.get("macro_f1") * 100 if isinstance(r, dict) and "macro_f1" in r else None
def _ece(r): return r.get("ece") if isinstance(r, dict) and "ece" in r else None


# ── build rows ─────────────────────────────────────────────────────────────────
def build_table():
    acc      = load_accuracy()
    ocr_data = load_metric_json("ocr_{method}.json",      _ocr)
    ovc_data = load_metric_json("ocr_{method}.json",      _ovc)   # same file
    f1_data  = load_metric_json("concepts_{method}.json", _f1)
    ece_data = load_metric_json("ece_{method}.json",      _ece)

    rows = []
    for method_key, method_label in METHODS_ORDER:
        row = {"method": method_label}

        # Accuracy columns
        m_acc = acc.get(method_key, {})
        for ds in DS_KEYS:
            vals = m_acc.get(ds, [])
            m, s, lo, hi = bci(vals)
            row[DS_LABELS[ds]] = fmt_acc(m, s, lo, hi)

        # OCR
        ocr_vals = []
        for ds in DS_KEYS:
            ocr_vals.extend(ocr_data.get(method_key, {}).get(ds, []))
        m, s, lo, hi = bci(ocr_vals)
        row["OCR"] = fmt_full(m, s, lo, hi, prec=2) if not np.isnan(m) else "—"

        # OVC
        ovc_vals = []
        for ds in DS_KEYS:
            ovc_vals.extend(ovc_data.get(method_key, {}).get(ds, []))
        m, s, lo, hi = bci(ovc_vals)
        row["OVC"] = fmt_full(m, s, lo, hi, prec=4) if not np.isnan(m) else "—"

        # ECE
        ece_vals = []
        for ds in DS_KEYS:
            ece_vals.extend(ece_data.get(method_key, {}).get(ds, []))
        m, s, lo, hi = bci(ece_vals)
        row["ECE"] = fmt_full(m, s, lo, hi, prec=4) if not np.isnan(m) else "— (unavailable)"

        # Concept-F1
        cf1_all, cpre_all, cre_all = [], [], []
        for ds in DS_KEYS:
            cf1_all.extend(f1_data.get(method_key, {}).get(ds, []))

        def load_concept_p_r(method_key):
            path = OUTDIR / f"concepts_{method_key}.json"
            if not path.exists(): return [], []
            d = json.loads(path.read_text())
            pvals, rvals = [], []
            for ds_key in DS_KEYS:
                for da in [ds_key, ds_key.replace("_img","")]:
                    if da in d:
                        for seed in SEEDS:
                            r = d[da].get(seed, d[da].get(str(seed), {}))
                            if isinstance(r, dict):
                                if "macro_precision" in r: pvals.append(r["macro_precision"]*100)
                                if "macro_recall"    in r: rvals.append(r["macro_recall"]*100)
                        break
            return pvals, rvals

        pvals, rvals = load_concept_p_r(method_key)
        m, s, lo, hi = bci(pvals)
        row["Concept_Precision"] = fmt_full(m, s, lo, hi, prec=2) if not np.isnan(m) else "—"
        m, s, lo, hi = bci(rvals)
        row["Concept_Recall"] = fmt_full(m, s, lo, hi, prec=2) if not np.isnan(m) else "—"
        m, s, lo, hi = bci(cf1_all)
        row["Concept_F1"] = fmt_full(m, s, lo, hi, prec=2) if not np.isnan(m) else "—"

        row["MMHal"] = "N/A"
        rows.append(row)
    return rows


# ── write outputs ──────────────────────────────────────────────────────────────
COLS_ORDER = (["method"] +
              list(DS_LABELS.values()) +
              ["OCR", "OVC", "ECE", "Concept_Precision", "Concept_Recall", "Concept_F1", "MMHal"])

def write_csv(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS_ORDER)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "—") for k in COLS_ORDER})
    print(f"  CSV  → {path}")


def write_md(rows, path):
    header = "| " + " | ".join(COLS_ORDER) + " |"
    sep    = "|" + "|".join(":---:" for _ in COLS_ORDER) + "|"
    lines  = ["## Table 2 Extended — Final", "", header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k, "—")) for k in COLS_ORDER) + " |")
    path.write_text("\n".join(lines))
    print(f"  MD   → {path}")


def write_tex(rows, path):
    ncols = len(COLS_ORDER)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Table 2 Extended: Main Benchmarks + Ontology Metrics}",
        r"\label{tab:table2_extended}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{l" + "c"*(ncols-1) + "}",
        r"\toprule",
        " & ".join(c.replace("_", "\\_") for c in COLS_ORDER) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        if row["method"] in {"GROUND-v2", "GROUND-v2-Impr."}:
            lines.append(r"\midrule")
        cells = [str(row.get(k, "—")).replace("%","\\%").replace("±","$\\pm$") for k in COLS_ORDER]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table*}"]
    path.write_text("\n".join(lines))
    print(f"  TEX  → {path}")


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print("\n[build_extended_table_final] Building final extended Table 2...")
    rows = build_table()

    write_csv(rows,  OUTDIR / "table2_extended_final.csv")
    write_md(rows,   OUTDIR / "table2_extended_final.md")
    write_tex(rows,  OUTDIR / "table2_extended_final.tex")

    # Print table to stdout
    print("\n" + "="*130)
    hdr = ["Method"] + list(DS_LABELS.values()) + ["OCR", "OVC", "ECE", "Concept_F1"]
    print("  |  ".join(f"{h:<18}" for h in hdr))
    print("-"*130)
    for row in rows:
        vals = [row.get("method", "—")]
        for ds in DS_LABELS.values():
            vals.append(row.get(ds, "—"))
        for k in ["OCR", "OVC", "ECE", "Concept_F1"]:
            vals.append(row.get(k, "—"))
        print("  |  ".join(f"{str(v):<18}" for v in vals))
    print("="*130)


if __name__ == "__main__":
    main()
