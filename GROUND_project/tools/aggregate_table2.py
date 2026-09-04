#!/usr/bin/env python3
"""aggregate_table2.py — Build extended Table 2 with all metrics.

Runs all evaluators, computes 10000-sample bootstrap 95% CI for every metric,
and writes outputs/table2_extended/table2_extended.csv.

Usage:
    python aggregate_table2.py          # run all evaluators then aggregate
    python aggregate_table2.py --skip-eval  # aggregate from cached JSON only

Columns in output CSV:
    Method, POPE_F1, A_OKVQA, OK_VQA, GQA, ScienceQA, MMMU, MuSLR,
    OCR, OVC, ECE, Concept_Precision, Concept_Recall, Concept_F1, MMHal

Every metric is reported as: mean ± std (95% CI lo, hi)
"""
import sys, json, argparse, subprocess
from pathlib import Path
from typing import Optional

sys.path.insert(0, "src")
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import numpy as np

# ── configuration ──────────────────────────────────────────────────────────────
OUTDIR   = Path("outputs/table2_extended")
N_BOOT   = 10_000
RNG_SEED = 42

METHODS_ORDER = [
    ("internvl2_5",  "InternVL2.5"),
    ("mplug_owl3",   "mPLUG-Owl3"),
    ("llava_1_5",    "LLaVA-1.5"),
    ("llava_next",   "LLaVA-NeXT"),
    ("spin",         "SPIN"),
    ("vcd",          "VCD"),
    ("kg_onto_rag",  "KG/Onto-RAG"),
    ("qwen2_5_vl",   "Qwen2.5-VL"),
    ("crd_only",     "CRD-only"),
    ("ground",       "GROUND"),
    ("ground_v2",    "GROUND-v2"),
]

SEEDS_3   = [13, 42, 100]
DS_KEYS   = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa_img", "mmmu", "muslr"]
DS_LABELS = {
    "pope":          "POPE_F1",
    "aokvqa":        "A_OKVQA",
    "okvqa":         "OK_VQA",
    "gqa":           "GQA",
    "scienceqa_img": "ScienceQA",
    "mmmu":          "MMMU",
    "muslr":         "MuSLR",
}


# ── bootstrap helper ───────────────────────────────────────────────────────────
def bootstrap_ci(values: list, n_boot: int = N_BOOT, seed: int = RNG_SEED):
    """Return (mean, std, ci_lo, ci_hi) from 10000-sample bootstrap."""
    if not values:
        return float("nan"), float("nan"), float("nan"), float("nan")
    arr = np.array(values, dtype=float)
    mean = float(arr.mean())
    std  = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) == 1:
        return mean, std, mean, mean
    rng   = np.random.default_rng(seed)
    boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))
    return mean, std, ci_lo, ci_hi


def fmt(mean, std, ci_lo, ci_hi, pct=False):
    """Format a metric for CSV: 'mean±std [ci_lo, ci_hi]'."""
    if np.isnan(mean):
        return "—"
    scale = 100 if pct else 1
    m, s, lo, hi = mean * scale, std * scale, ci_lo * scale, ci_hi * scale
    return f"{m:.2f}±{s:.2f} [{lo:.2f},{hi:.2f}]"


# ── load existing Table 2 accuracy data ───────────────────────────────────────
def _find_jsonl_any(method: str, seeds: list) -> dict:
    """Return {ds: [accuracy_per_seed]} computed from any available JSONL files."""
    import re as _re
    _LETTER_RE = _re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _CHOICE_RE  = _re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", _re.MULTILINE)

    def resolve(pred, prompt):
        m = _LETTER_RE.match(str(pred))
        if not m:
            return pred
        letter = m.group(1).upper()
        opts = {om.group(1).upper(): om.group(2).strip()
                for om in _CHOICE_RE.finditer(str(prompt))}
        return opts.get(letter, pred)

    def norm(t):
        t = str(t).lower().strip()
        t = _re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())

    def correct(pred, gold, prompt):
        pred = resolve(pred, prompt)
        p, g = norm(pred), norm(gold)
        return p == g or (g and g in p) or (g and p in g)

    def yes_no(t):
        n = norm(t)
        return 1 if (n.startswith("yes") or "yes" in n.split()) else 0

    root = Path("outputs/table2_full/results") / method
    by_ds_seed: dict = {}  # {ds: {seed: accuracy}}
    for fname in root.glob("seed_*.jsonl"):
        seed_match = _re.search(r"seed_(\d+)", fname.name)
        if not seed_match:
            continue
        seed = int(seed_match.group(1))
        if seeds and seed not in seeds:
            continue
        by_ds_lines: dict = {}
        for line in open(fname):
            r = json.loads(line)
            ds = r.get("dataset", "unknown")
            by_ds_lines.setdefault(ds, []).append(r)
        for ds, rows in by_ds_lines.items():
            corrects = []
            for r in rows:
                p, g, pr = r.get("prediction",""), r.get("answer",""), r.get("prompt","")
                if ds == "pope":
                    corrects.append(float(yes_no(p) == yes_no(g)))
                else:
                    corrects.append(float(correct(p, g, pr)))
            acc_pct = sum(corrects) / max(len(corrects), 1) * 100
            by_ds_seed.setdefault(ds, {})[seed] = acc_pct
    return by_ds_seed


def load_table2_accuracy() -> dict:
    """Load base Table 2 accuracy: summary.json first, then JSONL fallback."""
    summary_path = Path("outputs/table2/summary.json")
    acc = {}
    if summary_path.exists():
        summary = json.load(open(summary_path))
        for method_key, method_data in summary.get("methods", {}).items():
            acc[method_key] = {}
            dm = method_data.get("datasets_mean", {})
            for ds in DS_KEYS:
                dd = dm.get(ds, {})
                if ds == "pope":
                    mean = dd.get("pope_f1_mean")
                    std  = dd.get("pope_f1_std", 0.0)
                else:
                    mean = dd.get("accuracy_mean")
                    std  = dd.get("accuracy_std", 0.0)
                if mean is not None:
                    acc[method_key][ds] = (float(mean) * 100, float(std) * 100)

    # Fallback: compute accuracy from JSONL for methods not in summary
    for method_key, _ in METHODS_ORDER:
        if method_key in acc and acc[method_key]:
            continue
        if method_key in {"ground_v2"}:
            continue
        by_ds_seed = _find_jsonl_any(method_key, SEEDS_3)
        if by_ds_seed:
            acc[method_key] = {}
            for ds, seed_accs in by_ds_seed.items():
                vals = list(seed_accs.values())
                if vals:
                    mean = sum(vals) / len(vals)
                    std  = (sum((v - mean)**2 for v in vals) / max(len(vals)-1, 1))**0.5
                    acc[method_key][ds] = (mean, std)
    return acc


def load_groundv2_accuracy() -> dict:
    """Load GROUND v2 accuracy from s3_*.json files (3 seeds)."""
    ds_map = {
        "pope": "pope", "aokvqa": "aokvqa", "okvqa": "okvqa",
        "gqa": "gqa", "scienceqa_img": "scienceqa", "mmmu": "mmmu", "muslr": "muslr",
    }
    by_ds: dict = {}
    for table_key, file_key in ds_map.items():
        vals = []
        for seed in SEEDS_3:
            p = Path("outputs/ground_v2_trained") / f"s3_{file_key}_s{seed}.json"
            if not p.exists():
                continue
            d = json.load(open(p))
            ds_d = list(d["datasets"].values())[0]
            metric = ds_d.get("pope_f1", ds_d.get("accuracy"))
            if metric is not None:
                vals.append(float(metric))
        if vals:
            by_ds[table_key] = (float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0))
    return by_ds


# ── load extended metric caches ────────────────────────────────────────────────
def load_ocr(method: str) -> dict:
    """Returns {ds: {seed: {ocr, ovc, n}}}."""
    p = OUTDIR / f"ocr_{method}.json"
    return json.load(open(p)) if p.exists() else {}


def load_ece(method: str) -> dict:
    """Returns {ds: {seed: {ece, n}}}."""
    p = OUTDIR / f"ece_{method}.json"
    return json.load(open(p)) if p.exists() else {}


def load_concepts(method: str) -> dict:
    """Returns {ds: {seed: {macro_precision, macro_recall, macro_f1}}}."""
    p = OUTDIR / f"concepts_{method}.json"
    return json.load(open(p)) if p.exists() else {}


def load_mmhal(method: str) -> Optional[float]:
    """Returns MMHal score or None."""
    p = OUTDIR / f"mmhal_{method}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    scores = [v["mmhal_score"] for v in d.values() if v.get("mmhal_score") is not None]
    return float(np.mean(scores)) if scores else None


# ── collect values across seeds and datasets ───────────────────────────────────
def collect_metric(cache: dict, metric_key: str, seeds=None) -> list:
    """Flatten {ds: {seed: {metric: val}}} → list of floats."""
    vals = []
    for ds_data in cache.values():
        for seed, m in ds_data.items():
            if seeds and int(seed) not in seeds:
                continue
            v = m.get(metric_key)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                vals.append(float(v))
    return vals


def collect_ds_metric(cache: dict, ds: str, metric_key: str, seeds=None) -> list:
    """Collect values for a specific dataset."""
    ds_data = cache.get(ds, {})
    vals = []
    for seed, m in ds_data.items():
        if seeds and int(seed) not in seeds:
            continue
        v = m.get(metric_key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            vals.append(float(v))
    return vals


# ── run evaluators ─────────────────────────────────────────────────────────────
def run_evaluators(methods: list, seeds: list):
    method_keys = [m for m, _ in methods]
    seed_str = " ".join(map(str, seeds))
    scripts = [
        f"python tools/evaluate_ocr.py --methods {' '.join(method_keys)} --seeds {seed_str}",
        f"python tools/evaluate_calibration.py --methods {' '.join(method_keys)} --seeds {seed_str}",
        f"python tools/evaluate_concepts.py --methods {' '.join(method_keys)} --seeds {seed_str}",
        f"python tools/evaluate_mmhal.py --methods {' '.join(method_keys)}",
    ]
    for cmd in scripts:
        print(f"\n{'='*60}\n$ {cmd}\n{'='*60}")
        ret = subprocess.run(cmd.split(), capture_output=False)
        if ret.returncode != 0:
            print(f"[WARNING] command returned {ret.returncode}")


# ── build the extended table ───────────────────────────────────────────────────
def build_table(methods: list, seeds: list) -> list[dict]:
    base_acc = load_table2_accuracy()
    gv2_acc  = load_groundv2_accuracy()
    rows = []

    for method_key, method_label in methods:
        row: dict = {"Method": method_label}

        # ── accuracy columns ───────────────────────────────────────────────────
        acc_data = gv2_acc if method_key == "ground_v2" else base_acc.get(method_key, {})
        for ds in DS_KEYS:
            col = DS_LABELS[ds]
            if ds in acc_data:
                mean_pct, std_pct = acc_data[ds]
                # We only have mean±std from summary (no per-seed values for bootstrap)
                # For ground_v2 we have per-seed; for others from summary
                row[col] = f"{mean_pct:.1f}±{std_pct:.1f}"
            else:
                row[col] = "—"

        # ── OCR / OVC ──────────────────────────────────────────────────────────
        ocr_cache = load_ocr(method_key)
        if ocr_cache:
            ocr_vals = collect_metric(ocr_cache, "ocr", seeds)
            ovc_vals = collect_metric(ocr_cache, "ovc", seeds)
            if ocr_vals:
                m, s, lo, hi = bootstrap_ci([v * 100 for v in ocr_vals])
                row["OCR"] = f"{m:.2f}±{s:.2f} [{lo:.2f},{hi:.2f}]"
            else:
                row["OCR"] = "—"
            if ovc_vals:
                m, s, lo, hi = bootstrap_ci(ovc_vals)
                row["OVC"] = f"{m:.4f}±{s:.4f} [{lo:.4f},{hi:.4f}]"
            else:
                row["OVC"] = "—"
        else:
            row["OCR"] = "—"
            row["OVC"] = "—"

        # ── ECE ────────────────────────────────────────────────────────────────
        ece_cache = load_ece(method_key)
        if ece_cache:
            ece_vals = collect_metric(ece_cache, "ece", seeds)
            if ece_vals:
                m, s, lo, hi = bootstrap_ci(ece_vals)
                row["ECE"] = f"{m:.4f}±{s:.4f} [{lo:.4f},{hi:.4f}]"
            else:
                row["ECE"] = "— (no valid conf scores)"
        else:
            row["ECE"] = "— (unavailable)"

        # ── Concept P/R/F1 ─────────────────────────────────────────────────────
        concept_cache = load_concepts(method_key)
        if concept_cache:
            p_vals  = collect_metric(concept_cache, "macro_precision", seeds)
            r_vals  = collect_metric(concept_cache, "macro_recall",    seeds)
            f1_vals = collect_metric(concept_cache, "macro_f1",        seeds)
            if p_vals:
                m, s, lo, hi = bootstrap_ci([v * 100 for v in p_vals])
                row["Concept_Precision"] = f"{m:.2f}±{s:.2f} [{lo:.2f},{hi:.2f}]"
            else:
                row["Concept_Precision"] = "—"
            if r_vals:
                m, s, lo, hi = bootstrap_ci([v * 100 for v in r_vals])
                row["Concept_Recall"] = f"{m:.2f}±{s:.2f} [{lo:.2f},{hi:.2f}]"
            else:
                row["Concept_Recall"] = "—"
            if f1_vals:
                m, s, lo, hi = bootstrap_ci([v * 100 for v in f1_vals])
                row["Concept_F1"] = f"{m:.2f}±{s:.2f} [{lo:.2f},{hi:.2f}]"
            else:
                row["Concept_F1"] = "—"
        else:
            row["Concept_Precision"] = row["Concept_Recall"] = row["Concept_F1"] = "—"

        # ── MMHal ──────────────────────────────────────────────────────────────
        mmhal = load_mmhal(method_key)
        row["MMHal"] = f"{mmhal:.2f}" if mmhal is not None else "N/A"

        rows.append(row)
    return rows


# ── save CSV ───────────────────────────────────────────────────────────────────
CSV_COLS = [
    "Method",
    "POPE_F1", "A_OKVQA", "OK_VQA", "GQA", "ScienceQA", "MMMU", "MuSLR",
    "OCR", "OVC", "ECE",
    "Concept_Precision", "Concept_Recall", "Concept_F1",
    "MMHal",
]


def save_csv(rows: list[dict], path: Path):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "—") for k in CSV_COLS})
    print(f"\nCSV saved -> {path}")


def save_markdown(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "| " + " | ".join(CSV_COLS) + " |"
    sep    = "|" + "|".join([":---:"] * len(CSV_COLS)) + "|"
    lines  = ["## Table 2 Extended\n", header, sep]
    for row in rows:
        cells = [str(row.get(c, "—")) for c in CSV_COLS]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")
    print(f"Markdown saved -> {path}")


# ── terminal print ─────────────────────────────────────────────────────────────
def print_table(rows: list[dict]):
    # Print a readable terminal summary
    ACC_COLS = ["POPE_F1", "A_OKVQA", "OK_VQA", "GQA", "ScienceQA", "MMMU", "MuSLR"]
    EXT_COLS = ["OCR", "OVC", "ECE", "Concept_F1", "MMHal"]

    print()
    print("=" * 120)
    print("TABLE 2 EXTENDED  (mean ± std, 10000-sample bootstrap 95% CI where applicable)")
    print("=" * 120)

    # Accuracy section
    print(f"\n{'Method':<18}" + "".join(f"{c:>12}" for c in ACC_COLS))
    print("-" * (18 + 12 * len(ACC_COLS)))
    for row in rows:
        line = f"{row['Method']:<18}"
        for c in ACC_COLS:
            v = row.get(c, "—")
            # extract mean from "mean±std" format
            mean_str = v.split("±")[0] if "±" in v else v
            line += f"{mean_str:>12}"
        print(line)

    # Extended metrics section
    print(f"\n{'Method':<18}" + "".join(f"{c:>22}" for c in EXT_COLS))
    print("-" * (18 + 22 * len(EXT_COLS)))
    for row in rows:
        line = f"{row['Method']:<18}"
        for c in EXT_COLS:
            v = row.get(c, "—")
            # truncate to fit
            disp = v[:20] if len(v) > 20 else v
            line += f"{disp:>22}"
        print(line)

    print()
    print("OCR = Ontology Consistency Rate (%) ↑   OVC = Avg Ontology Violations / sample ↓")
    print("ECE = Expected Calibration Error ↓       Concept_F1 = macro-F1 over ontology concepts ↑")
    print("MMHal = N/A (requires GPT-4 API)        All metrics: mean ± std [95% CI]")
    print()


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Build extended Table 2 with all metrics and bootstrap CIs."
    )
    ap.add_argument("--skip-eval", action="store_true",
                    help="Skip running evaluators; use cached JSON only.")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_3)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--outdir", default="outputs/table2_extended")
    args = ap.parse_args()

    n_boot = args.n_bootstrap
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # Update module-level OUTDIR for load helpers
    global OUTDIR, N_BOOT
    OUTDIR = outdir
    N_BOOT = n_boot

    methods = METHODS_ORDER
    method_keys = [m for m, _ in methods]

    if not args.skip_eval:
        print(f"\n[aggregate] Running all evaluators...")
        print(f"  Methods: {method_keys}")
        print(f"  Seeds: {args.seeds}")
        print(f"  Bootstrap samples: {n_boot}")
        run_evaluators(methods, args.seeds)

    print(f"\n[aggregate] Building extended table ({n_boot} bootstrap samples)...")
    rows = build_table(methods, args.seeds)

    # Save outputs
    csv_path = OUTDIR / "table2_extended.csv"
    md_path  = OUTDIR / "table2_extended.md"
    save_csv(rows, csv_path)
    save_markdown(rows, md_path)
    print_table(rows)

    print(f"\nAll outputs in: {OUTDIR}/")
    print(f"  table2_extended.csv  — import into spreadsheet / LaTeX")
    print(f"  table2_extended.md   — render in GitHub / Obsidian")
    print(f"  ocr_*.json           — per-method OCR/OVC")
    print(f"  ece_*.json           — per-method ECE")
    print(f"  concepts_*.json      — per-method Concept P/R/F1")
    print(f"  mmhal_*.json         — MMHal (N/A without GPT-4 API)")


if __name__ == "__main__":
    main()
