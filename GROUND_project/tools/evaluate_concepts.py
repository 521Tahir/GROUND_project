#!/usr/bin/env python3
"""evaluate_concepts.py — Concept Precision, Recall, and F1.

For each (prediction, gold_answer) pair:
  1. Extract predicted concepts: words in prediction that appear in the ontology concept list.
  2. Extract gold concepts: words in gold answer that appear in the ontology concept list.
  3. Compute:
       concept_precision = |pred_concepts ∩ gold_concepts| / max(|pred_concepts|, 1)
       concept_recall    = |pred_concepts ∩ gold_concepts| / max(|gold_concepts|, 1)
       concept_f1        = 2 * P * R / (P + R) if P+R > 0 else 0

Micro average: computed over all (pred, gold) pairs pooled.
Macro average: computed per dataset, then averaged.

Both versions reported in output.

Concept vocabulary: data/ontology/ground_ontology_small.json → 'concepts' list.
  Filtered to words ≥ 3 chars and NOT stopwords/prompt boilerplate.

Output: outputs/table2_extended/concepts_{method}.json
"""
import sys, json, re, argparse
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, "src")
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

SEEDS_DEFAULT = [13, 42, 100]
ONTOLOGY_PATH = "data/ontology/ground_ontology_small.json"

# Words from the ontology that are too generic / come from prompt templates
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
def _load_concepts() -> frozenset:
    d = json.load(open(ONTOLOGY_PATH))
    raw = d.get("concepts", [])
    vocab = set()
    for c in raw:
        c = str(c).lower().strip()
        if len(c) >= 3 and c not in _STOP_CONCEPTS and c.isalpha():
            vocab.add(c)
    return frozenset(vocab)


def extract_concepts(text: str) -> set:
    vocab = _load_concepts()
    words = set(re.findall(r"\b[a-z]{3,}\b", str(text or "").lower()))
    return words & vocab


def concept_scores(pred: str, gold: str) -> dict:
    pc = extract_concepts(pred)
    gc = extract_concepts(gold)
    tp = len(pc & gc)
    prec = tp / len(pc) if pc else 0.0
    rec  = tp / len(gc) if gc else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "precision": prec, "recall": rec, "f1": f1,
        "n_pred_concepts": len(pc), "n_gold_concepts": len(gc),
    }


# ── answer normalization helpers (consistent with calibration script) ─────────
_LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE_RE  = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)


def resolve_letter(pred: str, prompt: str) -> str:
    m = _LETTER_RE.match(str(pred))
    if not m:
        return pred
    letter = m.group(1).upper()
    opts = {}
    for om in _CHOICE_RE.finditer(prompt):
        opts[om.group(1).upper()] = om.group(2).strip()
    return opts.get(letter, pred)


# ── evaluation ────────────────────────────────────────────────────────────────
def _find_jsonl(method: str, seed: int) -> Path | None:
    root = Path("outputs/table2_full/results") / method
    for name in [f"seed_{seed}.jsonl", f"seed_{seed}_test.jsonl",
                 f"seed_{seed}_full.jsonl"]:
        p = root / name
        if p.exists():
            return p
    ext = Path("outputs/table2_extended") / f"preds_{method}_s{seed}.jsonl"
    if ext.exists():
        return ext
    return None


def evaluate_method(method: str, seeds: list) -> dict:
    """Returns {ds: {seed: {micro_p, micro_r, micro_f1, macro_p, macro_r, macro_f1, n}}}."""
    output: dict = {}
    for seed in seeds:
        path = _find_jsonl(method, seed)
        if path is None:
            if method == "ground_v2":
                print(f"  [Concepts] ground_v2 seed={seed}: "
                      "per-example JSONL not yet generated — run gen_groundv2_preds.py first")
            continue

        by_ds: dict = {}
        for line in open(path):
            r = json.loads(line)
            ds = r.get("dataset", "unknown")
            pred = resolve_letter(r.get("prediction", ""), r.get("prompt", ""))
            gold = r.get("answer", "")
            scores = concept_scores(pred, gold)
            by_ds.setdefault(ds, []).append(scores)

        for ds, sample_scores in by_ds.items():
            n = len(sample_scores)
            # Micro: pool all tp/pred_count/gold_count
            total_tp_p = sum(s["precision"] * s["n_pred_concepts"]
                              for s in sample_scores)
            total_pred = sum(s["n_pred_concepts"] for s in sample_scores)
            total_tp_r = sum(s["recall"] * s["n_gold_concepts"]
                              for s in sample_scores)
            total_gold = sum(s["n_gold_concepts"] for s in sample_scores)
            micro_p = total_tp_p / total_pred if total_pred > 0 else 0.0
            micro_r = total_tp_r / total_gold if total_gold > 0 else 0.0
            micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)
                        if micro_p + micro_r > 0 else 0.0)
            # Macro: mean of per-sample scores
            macro_p  = sum(s["precision"] for s in sample_scores) / n
            macro_r  = sum(s["recall"]    for s in sample_scores) / n
            macro_f1 = sum(s["f1"]        for s in sample_scores) / n

            output.setdefault(ds, {})[seed] = {
                "micro_precision": micro_p,
                "micro_recall":    micro_r,
                "micro_f1":        micro_f1,
                "macro_precision": macro_p,
                "macro_recall":    macro_r,
                "macro_f1":        macro_f1,
                "n": n,
            }
    return output


def save_results(method: str, results: dict, outdir="outputs/table2_extended"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    path = Path(outdir) / f"concepts_{method}.json"
    json.dump(results, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["internvl2_5", "mplug_owl3", "spin", "vcd",
                             "kg_onto_rag", "qwen2_5_vl", "crd_only",
                             "ground", "ground_v2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--outdir", default="outputs/table2_extended")
    args = ap.parse_args()

    vocab = _load_concepts()
    print(f"[Concepts] Ontology vocab size: {len(vocab)} concepts")
    print(f"[Concepts] Evaluating {len(args.methods)} methods × {args.seeds} seeds")

    for method in args.methods:
        results = evaluate_method(method, args.seeds)
        if not results:
            note = ("(no per-example JSONL; OCR metrics from aggregate)"
                    if method == "ground_v2" else "(no data)")
            print(f"  {method:<16}: Concept F1=—  {note}")
            Path(args.outdir).mkdir(parents=True, exist_ok=True)
            json.dump({}, open(Path(args.outdir) / f"concepts_{method}.json", "w"))
            continue
        path = save_results(method, results, args.outdir)
        all_f1 = [r["macro_f1"]
                  for ds_data in results.values()
                  for r in ds_data.values()]
        mean_f1 = sum(all_f1) / len(all_f1) if all_f1 else 0.0
        print(f"  {method:<16}: macro_F1={mean_f1:.4f}  -> {path.name}")

    print("[Concepts] Done.")


if __name__ == "__main__":
    main()
