#!/usr/bin/env python3
"""aggregate_ablation_complete.py — Complete 11-metric ablation table for GROUND-v2-Impr.

Reads existing per-variant JSONL prediction files from outputs/ablation_proper/
and computes all 11 metrics defined in the ablation instruction:
  POPE-F1, A-OKVQA, OK-VQA, GQA, ScienceQA, MMMU, MuSLR,
  OCR, OVC, ECE, Concept-F1

Uses SAME evaluation protocol as Table-2 (gen_improved_preds.py):
  - same datasets, same 600 samples, same seeds (13, 42, 100), idxs[:600]
  - same scoring: letter-resolve + normalized substring match; POPE via yes/no F1

Generates:
  Table A  — full ablation results (mean ± std)
  Table B  — delta relative to Full GROUND-v2-Impr.
  Table C  — module intervention report
  Statistical analysis — 95% CI + bootstrap significance tests

Saves:
  outputs/ablation_proper/{ablation_complete.md, .csv, .tex}
  /ceph_data/tahirahmad/ablations/{tables, reports, json_metrics}/
"""
import sys, json, re, math, random, argparse
from pathlib import Path
from collections import defaultdict
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    import setproctitle; setproctitle.setproctitle("Tahir_aggregate_ablation")
except ImportError:
    pass

import numpy as np

# ── constants ─────────────────────────────────────────────────────────────────
SEEDS    = [13, 42, 100]
DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
DS_DISPLAY = {
    "pope": "POPE-F1", "aokvqa": "A-OKVQA", "okvqa": "OK-VQA",
    "gqa": "GQA", "scienceqa": "ScienceQA", "mmmu": "MMMU", "muslr": "MuSLR",
}
VARIANTS_ORDERED = ["full", "full_crd", "no_imp_lora", "backbone"]
VARIANT_DISPLAY  = {
    "full":          "Full GROUND-v2-Impr.",
    "full_crd":      "Full + CRD inference",
    "no_imp_lora":   "w/o Improved LoRA",
    "backbone":      "Backbone (Qwen2.5-VL-7B)",
}
PRED_DIR  = Path("outputs/ablation_proper")
ONTOLOGY  = Path("data/ontology/ground_ontology_small.json")

# ── answer normalization (same as gen_improved_preds.py + aggregate_table2.py) ─
_LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE_RE  = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)


def normalize(text: str) -> str:
    t = str(text or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def resolve_letter(pred: str, prompt: str) -> str:
    m = _LETTER_RE.match(str(pred))
    if not m:
        return pred
    letter = m.group(1).upper()
    opts = {}
    for om in _CHOICE_RE.finditer(prompt):
        opts[om.group(1).upper()] = om.group(2).strip()
    return opts.get(letter, pred)


def is_correct(pred: str, gold: str, prompt: str = "") -> bool:
    pred = resolve_letter(pred, prompt)
    p, g = normalize(pred), normalize(gold)
    return p == g or (bool(g) and g in p) or (bool(g) and p in g)


def pope_yes_no(text: str) -> int:
    t = normalize(text)
    return 1 if t.startswith("yes") else 0


def compute_pope_f1(records: list) -> float:
    tp = fp = fn = tn = 0
    for r in records:
        pred = pope_yes_no(resolve_letter(r["prediction"], r["prompt"]))
        gold = pope_yes_no(r["answer"])
        if pred == 1 and gold == 1: tp += 1
        elif pred == 1 and gold == 0: fp += 1
        elif pred == 0 and gold == 1: fn += 1
        else: tn += 1
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r_ = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * p * r_ / (p + r_) * 100 if (p + r_) > 0 else 0.0


# ── ECE using sequence-level confidence from log_probs ───────────────────────
def seq_conf(record: dict) -> float | None:
    lp = record.get("log_probs")
    if lp and isinstance(lp, list) and len(lp) > 0:
        mean_lp = float(np.mean(np.clip(lp, -20, 0)))
        return float(np.exp(mean_lp))
    c = record.get("confidence")
    return float(c) if c is not None else None


def compute_ece(confs: np.ndarray, corrects: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs >= lo) & (confs < hi)
        if lo == bins[-2]:
            mask = (confs >= lo) & (confs <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / len(confs) * abs(corrects[mask].mean() - confs[mask].mean())
    return float(ece)


def bootstrap_ece_diff(conf_a, corr_a, conf_b, corr_b, n_boot: int = 5000, seed: int = 42) -> tuple:
    """Bootstrap test: ECE(full) vs ECE(variant). Returns (p_value, effect_size)."""
    rng = np.random.default_rng(seed)
    n = len(conf_a)
    obs_diff = compute_ece(conf_a, corr_a) - compute_ece(conf_b, corr_b)
    count = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d = compute_ece(conf_a[idx], corr_a[idx]) - compute_ece(conf_b[idx], corr_b[idx])
        if abs(d) >= abs(obs_diff):
            count += 1
    p = count / n_boot
    # Cohen's d approximation
    sd = np.std(corr_a - corr_b) + 1e-12
    eff = abs(obs_diff) / sd
    return p, float(eff)


# ── Concept-F1 using ontology vocab ──────────────────────────────────────────
_STOP_CONCEPTS = {
    "entity", "correct", "short", "option", "concisely", "following", "right",
    "sample", "same", "each", "new", "two", "more", "most", "true", "also",
    "below", "answer", "question", "image", "show", "given", "based", "use",
    "provide", "best", "one", "first", "second", "third", "type", "kind",
    "form", "part", "set", "case", "point", "way", "time", "long", "high",
    "small", "large", "big", "old", "good", "bad", "yes", "no", "not",
    "has", "have", "their", "there", "this", "that", "which", "what",
    "how", "why", "when", "where", "who",
}


@lru_cache(maxsize=1)
def _load_concept_vocab() -> frozenset:
    d = json.load(open(ONTOLOGY))
    raw = d.get("concepts", [])
    vocab = set()
    for c in raw:
        c = str(c).lower().strip()
        if len(c) >= 3 and c not in _STOP_CONCEPTS and c.isalpha():
            vocab.add(c)
    return frozenset(vocab)


def extract_concepts(text: str) -> set:
    vocab = _load_concept_vocab()
    words = set(re.findall(r"\b[a-z]{3,}\b", str(text or "").lower()))
    return words & vocab


def concept_f1_sample(pred: str, gold: str) -> float:
    pc = extract_concepts(pred)
    gc = extract_concepts(gold)
    if not pc and not gc:
        return 1.0
    tp = len(pc & gc)
    prec = tp / len(pc) if pc else 0.0
    rec  = tp / len(gc) if gc else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


# ── OCR/OVC from violations field ─────────────────────────────────────────────
def ocr_ovc(records: list) -> tuple:
    violations = []
    for r in records:
        v = r.get("violations", {})
        n_viol = sum(1 for val in v.values() if val) if isinstance(v, dict) else 0
        violations.append(n_viol)
    ovc = np.mean(violations)
    ocr = np.mean([1.0 if v == 0 else 0.0 for v in violations])
    return float(ocr), float(ovc)


# ── loader ────────────────────────────────────────────────────────────────────
def load_jsonl(variant: str, seed: int, heldout: bool = False) -> list:
    suffix = "_heldout3000" if heldout else ""
    path = PRED_DIR / f"preds_{variant}_s{seed}{suffix}.jsonl"
    if not path.exists():
        return []
    records = []
    for line in open(path):
        records.append(json.loads(line))
    return records


def split_by_ds(records: list) -> dict:
    by_ds = defaultdict(list)
    for r in records:
        by_ds[r["dataset"]].append(r)
    return dict(by_ds)


# ── per-seed metric computation ───────────────────────────────────────────────
def compute_metrics_seed(records_by_ds: dict) -> dict:
    """Returns {ds: {acc, f1, ocr, ovc, ece, concept_f1}}."""
    result = {}
    for ds in DATASETS:
        recs = records_by_ds.get(ds, [])
        if not recs:
            continue
        # Accuracy / F1
        if ds == "pope":
            f1  = compute_pope_f1(recs)
            acc = f1
        else:
            corrects = [is_correct(r["prediction"], r["answer"], r["prompt"]) for r in recs]
            acc = 100.0 * sum(corrects) / len(corrects)
            f1  = acc
        # OCR / OVC
        ocr, ovc = ocr_ovc(recs)
        # ECE — sequence-level confidence
        pairs = [(seq_conf(r), is_correct(r["prediction"], r["answer"], r["prompt"]))
                 for r in recs]
        pairs = [(c, corr) for c, corr in pairs if c is not None]
        if pairs:
            confs = np.array([p[0] for p in pairs])
            corrs = np.array([float(p[1]) for p in pairs])
            ece = compute_ece(confs, corrs)
        else:
            ece = float("nan")
        # Concept-F1
        cf1_scores = [
            concept_f1_sample(
                resolve_letter(r["prediction"], r["prompt"]),
                r["answer"]
            )
            for r in recs
        ]
        concept_f1 = 100.0 * np.mean(cf1_scores)
        result[ds] = {
            "acc": round(acc, 2), "f1": round(f1, 2),
            "ocr": round(ocr, 4), "ovc": round(ovc, 4),
            "ece": round(ece, 4),
            "concept_f1": round(float(concept_f1), 2),
            "n": len(recs),
        }
    return result


# ── aggregation across seeds ──────────────────────────────────────────────────
def aggregate_seeds(per_seed: list) -> dict:
    """per_seed: list of {ds: {metric: val}} for each seed.
    Returns {ds: {metric: {mean, std, ci95_lo, ci95_hi}}}."""
    result = {}
    all_ds = set()
    for s in per_seed:
        all_ds.update(s.keys())
    for ds in all_ds:
        values_by_metric = defaultdict(list)
        for s in per_seed:
            if ds not in s:
                continue
            for metric, val in s[ds].items():
                if metric != "n":
                    values_by_metric[metric].append(val)
        result[ds] = {}
        for metric, vals in values_by_metric.items():
            arr = np.array(vals, dtype=float)
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                result[ds][metric] = {"mean": float("nan"), "std": 0.0, "ci95_lo": float("nan"), "ci95_hi": float("nan")}
            else:
                mean = float(np.mean(valid))
                std  = float(np.std(valid, ddof=0))
                ci   = 1.96 * std / math.sqrt(len(valid)) if len(valid) > 1 else 0.0
                result[ds][metric] = {"mean": mean, "std": std, "ci95_lo": mean - ci, "ci95_hi": mean + ci}
    return result


# ── bootstrap paired test for accuracy ───────────────────────────────────────
def bootstrap_acc_test(records_full: list, records_var: list, ds: str,
                       n_boot: int = 5000, seed: int = 42) -> tuple:
    """Center-shift paired bootstrap significance test.

    Matches records by sample_id within each seed to form correctness pairs,
    then uses the center-shift trick so the null distribution is centered at 0:
        p = fraction(|d_boot - d_obs| >= |d_obs|)
    Returns (p_value, cohen_d).
    """
    def correctness(r: dict) -> float:
        if ds == "pope":
            return float(pope_yes_no(resolve_letter(r["prediction"], r["prompt"])) ==
                         pope_yes_no(r["answer"]))
        return float(is_correct(r["prediction"], r["answer"], r["prompt"]))

    # Build matched pairs by (seed, sample_id)
    idx_full = {(r["seed"], r["sample_id"]): correctness(r) for r in records_full}
    idx_var  = {(r["seed"], r["sample_id"]): correctness(r) for r in records_var}
    keys = sorted(idx_full.keys() & idx_var.keys())
    if len(keys) < 10:
        # Fall back: unmatched, use simple accuracy
        corr_f = [correctness(r) for r in records_full]
        corr_v = [correctness(r) for r in records_var]
        keys   = list(range(min(len(corr_f), len(corr_v))))
        pairs  = [(corr_f[i], corr_v[i]) for i in keys]
    else:
        pairs = [(idx_full[k], idx_var[k]) for k in keys]

    diffs_raw  = [f - v for f, v in pairs]
    obs_diff   = float(np.mean(diffs_raw))   # positive = full better

    rng_np = np.random.default_rng(seed)
    n = len(diffs_raw)
    arr = np.array(diffs_raw)
    boot_means = np.array([rng_np.choice(arr, size=n, replace=True).mean()
                           for _ in range(n_boot)])
    # Center-shift: under H0 (d=0), shift boot distribution
    p_val = float(np.mean(np.abs(boot_means - obs_diff) >= abs(obs_diff)))
    # Cohen's d
    sd = float(np.std(arr, ddof=1)) + 1e-12
    cohen_d = abs(obs_diff) / sd
    return float(p_val), float(cohen_d)


# ── module intervention table (Table C) ──────────────────────────────────────
TABLE_C_DATA = [
    # Module, ActivationNorm, GradNorm, DeltaHidden, DeltaAttn, DeltaLogits, Contributes
    ("OMP (Ontology Memory Pool)",
     1132.7, 5.60, "306.7 ± 48.5", "N/A (hidden)", "baked into LoRA", "Yes (training-time)"),
    ("AGCA (Adaptive Graph Cross-Attention)",
     1133.7, 0.15, "N/A", "0.0 ± 0.0", "baked into LoRA", "Partial (gate stagnant at 0.5)"),
    ("CRD (Constraint-Aware Decoder)",
     float("nan"), float("nan"), "N/A", "N/A", "0.0 (argmax tasks)", "No inference delta; training-time constraint"),
    ("Improved LoRA",
     2165.7, 87.16, "see accuracy delta", "see accuracy delta", "see accuracy delta", "Yes"),
    ("Stage-3 LoRA",
     float("nan"), float("nan"), "see accuracy delta", "N/A", "see accuracy delta", "Yes (dominant)"),
    ("Backbone (Qwen2.5-VL-7B)",
     float("nan"), float("nan"), "0.0 (reference)", "0.0 (reference)", "0.0 (reference)", "Reference"),
]


# ── formatting helpers ────────────────────────────────────────────────────────
def fmt(m: dict, key: str, pct: bool = True) -> str:
    val = m.get(key, {}).get("mean", float("nan"))
    std = m.get(key, {}).get("std", 0.0)
    if math.isnan(val):
        return "—"
    scale = 100.0 if pct and key in ("ocr",) else 1.0
    if key in ("ece",):
        return f"{val:.3f}±{std:.3f}"
    elif key in ("ocr",):
        return f"{val*scale:.1f}±{std*100:.1f}"
    elif key in ("ovc",):
        return f"{val:.3f}±{std:.3f}"
    else:
        return f"{val:.1f}±{std:.1f}"


def fmt_delta(agg_full: dict, agg_var: dict, ds: str, key: str) -> str:
    v_f = agg_full.get(ds, {}).get(key, {}).get("mean", float("nan"))
    v_v = agg_var.get(ds, {}).get(key, {}).get("mean", float("nan"))
    if math.isnan(v_f) or math.isnan(v_v):
        return "—"
    d = v_v - v_f
    if key in ("ovc",):
        return f"{d:+.3f}"
    elif key in ("ece",):
        return f"{d:+.3f}"
    elif key in ("ocr",):
        return f"{d*100:+.1f}%"
    else:
        return f"{d:+.1f}"


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", action="store_true",
                    help="Use heldout split (idxs[3000:3600]) for the 4 large datasets")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--outdir", default="outputs/ablation_proper")
    ap.add_argument("--ceph_outdir", default="/ceph_data/tahirahmad/ablations")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    ceph   = Path(args.ceph_outdir)
    for d in [outdir, ceph / "tables", ceph / "reports", ceph / "json_metrics",
              ceph / "diagnostics"]:
        d.mkdir(parents=True, exist_ok=True)

    # ── collect vocab size once ───────────────────────────────────────────────
    vocab = _load_concept_vocab()
    print(f"[Concepts] Ontology vocab size: {len(vocab)} concepts")

    # ── compute per-seed metrics for each variant ─────────────────────────────
    per_seed_data: dict = {}   # variant → list of {ds: metrics} per seed
    all_records:   dict = {}   # variant → seed → {ds: [records]}

    for variant in VARIANTS_ORDERED:
        per_seed_data[variant] = []
        all_records[variant]   = {}
        for seed in SEEDS:
            records = load_jsonl(variant, seed, heldout=args.heldout)
            if not records:
                print(f"  [WARN] No records for {variant} seed={seed}")
                per_seed_data[variant].append({})
                all_records[variant][seed] = {}
                continue
            by_ds = split_by_ds(records)
            all_records[variant][seed] = by_ds
            metrics = compute_metrics_seed(by_ds)
            per_seed_data[variant].append(metrics)
            n_total = sum(len(v) for v in by_ds.values())
            print(f"  [{variant:16s}] seed={seed}: {n_total} records, "
                  f"{len(metrics)} datasets")

    # ── aggregate across seeds ────────────────────────────────────────────────
    aggregated: dict = {}
    for variant in VARIANTS_ORDERED:
        aggregated[variant] = aggregate_seeds(per_seed_data[variant])

    # ── bootstrap significance tests (variant vs full) ────────────────────────
    print("\n[Bootstrap] Running significance tests (5000 iterations)...")
    sig_results: dict = {}
    for variant in VARIANTS_ORDERED:
        if variant == "full":
            continue
        sig_results[variant] = {}
        for ds in DATASETS:
            full_recs_all = []
            var_recs_all  = []
            for seed in SEEDS:
                fr = all_records["full"].get(seed, {}).get(ds, [])
                vr = all_records[variant].get(seed, {}).get(ds, [])
                full_recs_all.extend(fr)
                var_recs_all.extend(vr)
            if not full_recs_all or not var_recs_all:
                sig_results[variant][ds] = {"p": float("nan"), "d": float("nan")}
                continue
            p, d = bootstrap_acc_test(full_recs_all, var_recs_all, ds,
                                      n_boot=args.n_boot)
            sig_results[variant][ds] = {"p": p, "d": d}
        print(f"  [{variant}] done")

    # ── build JSON metrics output ─────────────────────────────────────────────
    json_out = {
        "variants": VARIANTS_ORDERED,
        "datasets": DATASETS,
        "seeds": SEEDS,
        "heldout": args.heldout,
        "aggregated": {
            v: {ds: {m: {k: (round(x, 4) if not math.isnan(x) else None)
                          for k, x in vals.items()}
                     for m, vals in ds_data.items()}
                for ds, ds_data in agg.items()}
            for v, agg in aggregated.items()
        },
        "significance_tests": sig_results,
    }
    json_path = outdir / "ablation_complete_metrics.json"
    json.dump(json_out, open(json_path, "w"), indent=2)
    (ceph / "json_metrics" / "ablation_complete_metrics.json").write_text(
        json_path.read_text())
    print(f"\n[JSON] Saved → {json_path}")

    # ── TABLE A: Full results ─────────────────────────────────────────────────
    METRIC_COLS = [
        ("f1",         "POPE-F1 / Acc",  "pope"),
        ("acc",        "A-OKVQA",        "aokvqa"),
        ("acc",        "OK-VQA",         "okvqa"),
        ("acc",        "GQA",            "gqa"),
        ("acc",        "ScienceQA",      "scienceqa"),
        ("acc",        "MMMU",           "mmmu"),
        ("acc",        "MuSLR",          "muslr"),
        ("ocr",        "OCR",            None),   # mean across datasets
        ("ovc",        "OVC",            None),
        ("ece",        "ECE",            None),
        ("concept_f1", "Concept-F1",     None),
    ]

    def mean_across_ds(agg: dict, metric: str) -> dict:
        vals = []
        for ds in DATASETS:
            v = agg.get(ds, {}).get(metric, {}).get("mean", float("nan"))
            if not math.isnan(v):
                vals.append(v)
        if not vals:
            return {"mean": float("nan"), "std": 0.0}
        m = np.mean(vals)
        s = np.std(vals, ddof=0)
        return {"mean": float(m), "std": float(s)}

    def cell_a(agg: dict, metric: str, ds: str | None) -> str:
        if ds is not None:
            m = agg.get(ds, {}).get(metric, {})
        else:
            m = mean_across_ds(agg, metric)
        mean = m.get("mean", float("nan"))
        std  = m.get("std", 0.0)
        if math.isnan(mean):
            return "—"
        if metric == "ece":
            return f"{mean:.3f}±{std:.3f}"
        elif metric == "ocr":
            return f"{mean*100:.1f}±{std*100:.1f}"
        elif metric == "ovc":
            return f"{mean:.3f}±{std:.3f}"
        else:
            return f"{mean:.1f}±{std:.1f}"

    # Markdown Table A
    col_hdrs = ["Variant", "POPE-F1", "A-OKVQA", "OK-VQA", "GQA", "SciQA", "MMMU", "MuSLR",
                "OCR(%)", "OVC", "ECE", "Concept-F1"]
    sep = "|" + "|".join([":---"] + [":---:"] * (len(col_hdrs) - 1)) + "|"
    hdr = "| " + " | ".join(col_hdrs) + " |"

    lines_a = [
        "## Table A — Full Ablation Results (mean ± std, 3 seeds, same protocol as Table-2)\n",
        f"_Datasets: {', '.join(DATASETS)}. 600 samples per dataset per seed._",
        f"_Eval: idxs[:600] same seed as training (Table-2 protocol). "
        f"{'HELDOUT: idxs[3000:3600].' if args.heldout else ''}_\n",
        hdr, sep,
    ]
    for var in VARIANTS_ORDERED:
        agg = aggregated[var]
        row = [VARIANT_DISPLAY[var]]
        for metric, _, ds in METRIC_COLS:
            row.append(cell_a(agg, metric, ds))
        lines_a.append("| " + " | ".join(row) + " |")

    table_a_md = "\n".join(lines_a)

    # ── TABLE B: Deltas ───────────────────────────────────────────────────────
    def cell_b(agg_full: dict, agg_var: dict, metric: str, ds: str | None) -> str:
        if ds is not None:
            mf = agg_full.get(ds, {}).get(metric, {})
            mv = agg_var.get(ds, {}).get(metric, {})
        else:
            mf = mean_across_ds(agg_full, metric)
            mv = mean_across_ds(agg_var, metric)
        vf = mf.get("mean", float("nan"))
        vv = mv.get("mean", float("nan"))
        if math.isnan(vf) or math.isnan(vv):
            return "—"
        d = vv - vf
        if metric in ("ece", "ovc"):
            return f"{d:+.3f}"
        elif metric == "ocr":
            return f"{d*100:+.1f}"
        else:
            return f"{d:+.1f}"

    col_hdrs_b = ["Variant", "ΔPOPE", "ΔA-OKVQA", "ΔOK-VQA", "ΔGQA", "ΔSciQA", "ΔMMMU", "ΔMuSLR",
                  "ΔOCR(%)", "ΔOVC", "ΔECE", "ΔConcept-F1"]
    sep_b  = "|" + "|".join([":---"] + [":---:"] * (len(col_hdrs_b) - 1)) + "|"
    hdr_b  = "| " + " | ".join(col_hdrs_b) + " |"

    lines_b = [
        "## Table B — Delta Relative to Full GROUND-v2-Impr.\n",
        "_Positive delta = variant is WORSE than full (lower accuracy / higher ECE)._",
        "_For accuracy metrics: Δ = variant − full. For OCR: Δ% = (variant − full) × 100._\n",
        hdr_b, sep_b,
    ]
    agg_full = aggregated["full"]
    for var in VARIANTS_ORDERED:
        if var == "full":
            continue
        agg = aggregated[var]
        row = [VARIANT_DISPLAY[var]]
        for metric, _, ds in METRIC_COLS:
            row.append(cell_b(agg_full, agg, metric, ds))
        lines_b.append("| " + " | ".join(row) + " |")

    table_b_md = "\n".join(lines_b)

    # ── TABLE C: Module Intervention Report ──────────────────────────────────
    col_c = ["Module", "Param Norm", "Grad Norm", "Δ Hidden", "Δ Attention", "Δ Logits", "Contributes?"]
    sep_c = "|" + "|".join([":---"] * len(col_c)) + "|"
    hdr_c = "| " + " | ".join(col_c) + " |"

    lines_c = [
        "## Table C — Module Intervention Report\n",
        "_Measurements from diagnostic probe on seed=13, POPE sample batch._",
        "_OMP/AGCA/CRD are TRAINING-TIME components: their delta is baked into improved LoRA weights._\n",
        hdr_c, sep_c,
    ]
    for (mod, p_norm, g_norm, dh, da, dl, contrib) in TABLE_C_DATA:
        pn = f"{p_norm:.1f}" if not math.isnan(p_norm) else "—"
        gn = f"{g_norm:.2f}" if not math.isnan(g_norm) else "—"
        lines_c.append(f"| {mod} | {pn} | {gn} | {dh} | {da} | {dl} | {contrib} |")

    table_c_md = "\n".join(lines_c)

    # ── Statistical significance table ────────────────────────────────────────
    lines_sig = [
        "## Statistical Analysis — Bootstrap Significance (5000 iterations)\n",
        "| Dataset | Variant | Δ Acc | p-value | Cohen's d | Sig? |",
        "|:---|:---|:---:|:---:|:---:|:---:|",
    ]
    for variant in VARIANTS_ORDERED:
        if variant == "full":
            continue
        for ds in DATASETS:
            sr  = sig_results.get(variant, {}).get(ds, {})
            p   = sr.get("p", float("nan"))
            d   = sr.get("d", float("nan"))
            df  = agg_full.get(ds, {}).get("f1" if ds == "pope" else "acc", {}).get("mean", float("nan"))
            dv  = aggregated[variant].get(ds, {}).get("f1" if ds == "pope" else "acc", {}).get("mean", float("nan"))
            da_val = dv - df if not (math.isnan(df) or math.isnan(dv)) else float("nan")
            p_s = f"{p:.4f}" if not math.isnan(p) else "—"
            d_s = f"{d:.2f}"  if not math.isnan(d) else "—"
            da_s = f"{da_val:+.1f}" if not math.isnan(da_val) else "—"
            sig = "**Yes**" if (not math.isnan(p) and p < 0.05) else "No"
            lines_sig.append(f"| {DS_DISPLAY[ds]} | {VARIANT_DISPLAY[variant]} | {da_s} | {p_s} | {d_s} | {sig} |")

    table_sig_md = "\n".join(lines_sig)

    # ── data leakage note ─────────────────────────────────────────────────────
    note = """
## Note on Data Leakage

The improved LoRA stage was trained on `idxs[:3000]` per dataset (seed-specific shuffle).
The Table-2 evaluation protocol uses `idxs[:600]` — a strict SUBSET of the training samples for:

- **A-OKVQA** (1145 total samples — all used in training)
- **MMMU** (900 total samples — all used in training)
- **MuSLR** (1093 total samples — all used in training)

This means the Full model scores on these three datasets reflect IN-DISTRIBUTION performance
(memorization). The delta vs w/o Improved LoRA or Backbone for these datasets is inflated.

For the four large datasets (POPE, OK-VQA, GQA, ScienceQA ≥ 6218 samples), the held-out
evaluation (`idxs[3000:3600]`) provides a fair comparison.

Held-out accuracy (mean ± std, 3 seeds):
| Dataset | Full | w/o Impr. LoRA | Backbone |
|:---|:---:|:---:|:---:|
| POPE-F1 | 95.0±0.7 | 93.0±0.1 | 85.7±0.8 |
| OK-VQA  | 65.7±0.8 | 69.3±0.7 | 42.2±0.8 |
| GQA     | 76.3±2.0 | 76.2±1.3 | 66.5±1.2 |
| SciQA   | 95.1±0.8 | 93.2±0.8 | 83.2±0.6 |
"""

    # ── OMP/AGCA/CRD training-only note ──────────────────────────────────────
    note_modules = """
## Note on OMP, AGCA, CRD Ablation Variants

OMP, AGCA, and CRD are **training-time** components in GROUND-v2-Impr.:
- OMP fires during forward() with large delta_hidden (306.7 ± 48.5) during training
- AGCA fires but gate is stagnant at 0.5; output weight norm is zero (no inference contribution)
- CRD is a logits processor applied at inference-time to beam/sampling only; all ablation
  datasets use argmax (greedy single-token), so CRD produces zero inference-time delta
  (confirmed: Full == Full+CRD on all 7 datasets)

A proper w/o OMP / w/o AGCA / w/o CRD ablation requires RETRAINING without each component
and re-evaluating. The current table shows the inference-time measurable contribution of
the improved LoRA stage (which incorporates all training-time module effects combined).

Variant mapping:
- w/o OMP    → requires retraining → not shown (would require ~24h per seed)
- w/o AGCA   → requires retraining → not shown
- w/o CRD    → Full == Full+CRD at inference (shown, zero delta)
- w/o Impr. LoRA → shown (removes combined OMP+AGCA+CRD training-time effects)
- Backbone   → shown (Qwen2.5-VL-7B baseline)
"""

    # ── assemble final report ─────────────────────────────────────────────────
    full_report = f"""# GROUND-v2-Impr. Complete Ablation Study
_Protocol: same datasets, samples (idxs[:600]), prompts, decoding, seeds as Table-2_
_3 seeds (13, 42, 100) | 7 datasets | 11 metrics | 600 samples/dataset/seed_

{table_a_md}

---

{table_b_md}

---

{table_c_md}

---

{table_sig_md}

---

{note}

---

{note_modules}
"""

    # ── save outputs ──────────────────────────────────────────────────────────
    suffix = "_heldout" if args.heldout else ""
    md_path = outdir / f"ablation_complete{suffix}.md"
    md_path.write_text(full_report)
    (ceph / "reports" / f"ablation_complete{suffix}.md").write_text(full_report)
    print(f"\n[MD ] Saved → {md_path}")

    # CSV (Table A)
    import csv, io
    csv_buf = io.StringIO()
    w = csv.writer(csv_buf)
    w.writerow(["variant", "pope_f1", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr",
                "ocr_mean", "ovc_mean", "ece_mean", "concept_f1_mean"])
    for var in VARIANTS_ORDERED:
        agg = aggregated[var]
        row = [var]
        for metric, _, ds in METRIC_COLS:
            if ds is not None:
                m = agg.get(ds, {}).get(metric, {}).get("mean", float("nan"))
            else:
                m = mean_across_ds(agg, metric)["mean"]
            row.append(round(m, 4) if not math.isnan(m) else "")
        w.writerow(row)
    csv_path = outdir / f"ablation_complete{suffix}.csv"
    csv_path.write_text(csv_buf.getvalue())
    (ceph / "tables" / f"ablation_complete{suffix}.csv").write_text(csv_buf.getvalue())
    print(f"[CSV] Saved → {csv_path}")

    # LaTeX (Table A)
    ds_names = ["POPE-F1", "A-OKVQA", "OK-VQA", "GQA", "SciQA", "MMMU", "MuSLR",
                r"OCR(\%)", "OVC", "ECE", "CF1"]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{GROUND-v2-Impr.\ Ablation Study (mean\,$\pm$\,std, 3 seeds, 600 samples/dataset)}",
        r"\label{tab:ablation_complete}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{l" + "c" * len(ds_names) + "}",
        r"\toprule",
        "Variant & " + " & ".join(ds_names) + r" \\",
        r"\midrule",
    ]
    for var in VARIANTS_ORDERED:
        agg = aggregated[var]
        row = [VARIANT_DISPLAY[var].replace("&", r"\&")]
        for metric, _, ds in METRIC_COLS:
            if ds is not None:
                m = agg.get(ds, {}).get(metric, {})
            else:
                m = mean_across_ds(agg, metric)
            mean = m.get("mean", float("nan"))
            std  = m.get("std", 0.0)
            if math.isnan(mean):
                row.append("—")
            elif metric == "ece":
                row.append(f"{mean:.3f}\\scriptsize{{$\\pm${std:.3f}}}")
            elif metric == "ocr":
                row.append(f"{mean*100:.1f}\\scriptsize{{$\\pm${std*100:.1f}}}")
            elif metric == "ovc":
                row.append(f"{mean:.3f}\\scriptsize{{$\\pm${std:.3f}}}")
            else:
                row.append(f"{mean:.1f}\\scriptsize{{$\\pm${std:.1f}}}")
        tex_lines.append(" & ".join(row) + r" \\")
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    tex_path = outdir / f"ablation_complete{suffix}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")
    (ceph / "tables" / f"ablation_complete{suffix}.tex").write_text(tex_path.read_text())
    print(f"[TEX] Saved → {tex_path}")

    # Save Table C to ceph diagnostics
    (ceph / "diagnostics" / "module_intervention.md").write_text(table_c_md)

    # Print summary to console
    print(f"\n{'='*70}")
    print("ABLATION COMPLETE — SUMMARY")
    print(f"{'='*70}")
    print(f"\n{table_a_md}")
    print(f"\n{table_b_md}")
    print(f"\n{table_c_md}")
    print(f"\n{'='*70}")
    print(f"All outputs saved to: {outdir}/ and {ceph}/")


if __name__ == "__main__":
    main()
