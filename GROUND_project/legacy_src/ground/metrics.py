from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from .ontology import OntologyStore, concept_ids_from_text

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def normalize_answer(text: Any) -> str:
    text = str(text).lower().strip()
    text = _ARTICLES.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def exact_match(pred: Any, gold: Any) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


_BARE_LETTER = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_OPTION_LINE = re.compile(r"^\s*([A-Fa-f])[\.\):]\s*(.+?)\s*$", re.MULTILINE)


def resolve_choice_letter(pred: Any, prompt: Any) -> Any:
    """Map a bare option-letter answer (e.g. 'D', '(B)') to its option TEXT using the
    choice list in the prompt ('A. toothpick\\nB. food\\n...'). Models that answer
    multiple-choice with the letter (LLaVA) would otherwise score ~0 against text golds.
    Applied uniformly to all methods; a no-op when the prediction isn't a bare letter."""
    m = _BARE_LETTER.match(str(pred))
    if not m or not prompt:
        return pred
    letter = m.group(1).upper()
    opts = {om.group(1).upper(): om.group(2).strip() for om in _OPTION_LINE.finditer(str(prompt))}
    return opts.get(letter, pred)


def _strip_option_prefix(text: str) -> str:
    """Remove 'A. ', 'B) ', etc. from start of answer (multiple-choice prefix)."""
    import re
    return re.sub(r"^[a-zA-Z][.)]\s*", "", text)


def relaxed_vqa_match(pred: Any, gold: Any) -> float:
    p_raw = normalize_answer(pred)
    g_raw = normalize_answer(gold)
    if not p_raw or not g_raw:
        return float(p_raw == g_raw)
    # Also try stripping the option letter prefix (e.g. "D. cigarette" → "cigarette")
    p_stripped = normalize_answer(_strip_option_prefix(str(pred)))
    # Single-char/short golds (e.g. multiple-choice letters "b", digit "3") must
    # match as a whole token, never as a raw substring — otherwise "b" spuriously
    # matches any sentence containing the letter b. This prevents false positives
    # for rambling predictions against single-letter gold answers.
    if len(g_raw) <= 1:
        for p in (p_raw, p_stripped):
            if p == g_raw or g_raw in p.split():
                return 1.0
        return 0.0
    # Try all combinations: raw vs raw, stripped vs raw
    for p in (p_raw, p_stripped):
        if not p:
            continue
        if p == g_raw or g_raw in p or p in g_raw:
            return 1.0
    return 0.0


def yes_no_label(text: Any) -> int:
    norm = normalize_answer(text)
    if norm.startswith("yes") or norm in {"true", "present", "1"}:
        return 1
    if norm.startswith("no") or norm in {"false", "absent", "0"}:
        return 0
    return 1 if "yes" in norm.split() else 0


def pope_metrics(preds: Sequence[Any], golds: Sequence[Any]) -> Dict[str, float]:
    y_pred = [yes_no_label(p) for p in preds]
    y_true = [yes_no_label(g) for g in golds]
    if not y_true:
        return {"accuracy": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    acc = float(np.mean(np.array(y_pred) == np.array(y_true)))
    return {
        "accuracy": acc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def classification_metrics(preds: Sequence[Any], golds: Sequence[Any]) -> Dict[str, float]:
    """Macro-averaged precision/recall/F1 for open-ended/multiple-choice VQA.

    We treat each example as a classification over the gold-answer vocabulary.
    A prediction that matches its gold (via the same relaxed VQA criterion used
    for accuracy) is assigned that gold class; otherwise it is assigned its own
    normalized surface form, so it lands on the real class it actually named
    (proper confusion-matrix semantics). Precision/recall/F1 are macro-averaged
    over the union of classes — this gives standard binary P/R/F1 for True/False
    and yes/no tasks and meaningful macro P/R/F1 for multi-class answers, while
    staying consistent with the accuracy computation.
    """
    if not golds:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    y_true: List[str] = []
    y_pred: List[str] = []
    for p, g in zip(preds, golds):
        g_norm = normalize_answer(g)
        y_true.append(g_norm)
        if relaxed_vqa_match(p, g) >= 1.0:
            y_pred.append(g_norm)
        else:
            y_pred.append(normalize_answer(p) or "\x00empty\x00")
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def ontology_consistency_rate(preds: Sequence[str], store: OntologyStore) -> float:
    mat = store.violation_matrix().numpy()
    ok = 0
    for text in preds:
        ids = concept_ids_from_text(text, store)
        consistent = True
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                if mat[a, b] > 0:
                    consistent = False
                    break
            if not consistent:
                break
        ok += int(consistent)
    return ok / max(len(preds), 1)


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[float], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_resamples: int = 10000, seed: int = 13) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if len(a_arr) != len(b_arr) or len(a_arr) == 0:
        return {"delta": float("nan"), "p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    deltas = []
    n = len(a_arr)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        deltas.append(float((a_arr[idx] - b_arr[idx]).mean()))
    deltas_arr = np.asarray(deltas)
    delta = float((a_arr - b_arr).mean())
    p_value = float((np.abs(deltas_arr) >= abs(delta)).mean())
    ci_low, ci_high = np.quantile(deltas_arr, [0.025, 0.975])
    return {"delta": delta, "p_value": p_value, "ci_low": float(ci_low), "ci_high": float(ci_high)}


def aggregate_predictions(records: Iterable[Dict[str, Any]], store: OntologyStore | None = None) -> Dict[str, Any]:
    by_dataset: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
    all_preds: List[str] = []
    for r in records:
        ds = r.get("dataset", "unknown")
        # Resolve bare option-letter answers (e.g. LLaVA's 'D') to the choice text via
        # the prompt, so letter-answering models are scored fairly against text golds.
        pred = resolve_choice_letter(r.get("prediction", ""), r.get("prompt", ""))
        gold = r.get("answer", "")
        conf = r.get("confidence", None)
        by_dataset[ds]["pred"].append(pred)
        by_dataset[ds]["gold"].append(gold)
        correct = relaxed_vqa_match(pred, gold)
        by_dataset[ds]["correct"].append(correct)
        if conf is not None:
            by_dataset[ds]["conf"].append(float(conf))
            by_dataset[ds]["conf_correct"].append(correct)
        all_preds.append(str(pred))
    result: Dict[str, Any] = {"datasets": {}}
    all_correct: List[float] = []
    for ds, vals in by_dataset.items():
        preds = vals["pred"]
        golds = vals["gold"]
        correct = vals["correct"]
        all_correct.extend(correct)
        ds_metrics: Dict[str, float] = {
            "accuracy": float(np.mean(correct)) if correct else 0.0,
            "n": float(len(correct)),
        }
        # Macro precision/recall/F1 for every dataset (Table 2 requirement).
        ds_metrics.update(classification_metrics(preds, golds))
        # POPE additionally gets its canonical binary yes/no P/R/F1.
        if ds.lower().startswith("pope") or ds.lower() == "pope":
            ds_metrics.update({f"pope_{k}": v for k, v in pope_metrics(preds, golds).items()})
        # Expected calibration error when token confidences are available.
        if vals.get("conf"):
            ds_metrics["ece"] = expected_calibration_error(vals["conf"], vals["conf_correct"])
        if store is not None:
            ds_metrics["ocr"] = ontology_consistency_rate([str(p) for p in preds], store)
        result["datasets"][ds] = ds_metrics
    result["overall_accuracy"] = float(np.mean(all_correct)) if all_correct else 0.0
    if store is not None:
        result["ocr"] = ontology_consistency_rate(all_preds, store)
    return result
