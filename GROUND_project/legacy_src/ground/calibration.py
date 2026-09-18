"""Calibration metrics — Part 7.

Implements sequence-level confidence estimation and calibration metrics:
  - ECE (Expected Calibration Error)  ↓
  - Brier Score                        ↓
  - NLL (Negative Log-Likelihood)      ↓
  - Reliability diagram data

Sequence-level confidence (fixes the gen_groundv2_preds.py bug):

  For multiple-choice datasets:
    conf = exp( mean( log p(t_i) ) ) over the FIRST-CHOICE TOKEN SEQUENCE
    (the raw letter or word generated before resolve_letter() is applied).

  For free-form datasets:
    conf = exp( mean( log p(t_i) ) ) over all non-trivial answer tokens
    (excluding leading space, BOS, EOS).

The critical fix:
    Confidence is computed on the RAW token sequence from the model,
    NOT on the resolve_letter()-expanded text.  For a model that outputs
    "D" (1 token), conf = p("D"), not p("cigarette" [multiple tokens]).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sequence-level confidence (used in gen_groundv2_preds.py v2)
# ---------------------------------------------------------------------------

def sequence_confidence(
    log_probs: List[float],
    aggregation: str = "mean",
) -> float:
    """Compute scalar confidence from a list of per-token log-probs.

    aggregation:
        "mean"   → exp(mean(log_probs))   — geometric mean of token probs
        "min"    → exp(min(log_probs))    — worst-case token confidence
        "sum"    → exp(sum(log_probs))    — joint probability (very low for long seq)
    """
    if not log_probs:
        return 0.5
    lp = np.array(log_probs, dtype=float)
    if aggregation == "mean":
        val = np.exp(np.mean(lp))
    elif aggregation == "min":
        val = np.exp(np.min(lp))
    elif aggregation == "sum":
        val = np.exp(np.sum(lp))
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    return float(np.clip(val, 0.0, 1.0))


@torch.no_grad()
def get_sequence_log_probs(
    model,
    processor,
    image,
    prompt: str,
    answer_ids: torch.Tensor,   # [T] generated token IDs (raw, before resolve)
    device: torch.device,
) -> List[float]:
    """Run a single forward pass and return log p(t_i | t_<i, context).

    This gives PROPER sequence-level confidence, not first-token-only.
    For short MC answers (1-3 tokens) this is equivalent to first-token conf;
    for free-form answers it averages over all answer tokens.
    """
    try:
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs,
            padding=True, return_tensors="pt"
        ).to(device)

        # Append answer_ids to inputs for teacher-forced forward pass
        input_ids = inputs["input_ids"]                         # [1, L]
        ans = answer_ids.to(device).unsqueeze(0)               # [1, T]
        full_ids = torch.cat([input_ids, ans], dim=1)          # [1, L+T]

        # Extend attention mask
        attn = inputs.get("attention_mask")
        if attn is not None:
            ans_mask = torch.ones(1, ans.shape[1], dtype=attn.dtype, device=device)
            attn = torch.cat([attn, ans_mask], dim=1)

        kw = dict(input_ids=full_ids, return_dict=True)
        if attn is not None:
            kw["attention_mask"] = attn
        pixel_kw = {k: v for k, v in inputs.items()
                    if k not in ("input_ids", "attention_mask")}
        kw.update(pixel_kw)

        out = model(**kw)
        logits = out.logits  # [1, L+T, V]

        # Log probs of answer tokens: logits at positions L-1 to L+T-2
        L = input_ids.shape[1]
        answer_logits = logits[0, L - 1: L - 1 + ans.shape[1], :]   # [T, V]
        log_probs_all = F.log_softmax(answer_logits.float(), dim=-1)  # [T, V]
        ans_ids_flat = ans[0]                                          # [T]
        per_tok_lp = log_probs_all[range(len(ans_ids_flat)), ans_ids_flat]
        return per_tok_lp.cpu().tolist()
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def expected_calibration_error(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict]:
    """Compute ECE (binned calibration error).

    Parameters
    ----------
    confidences : [N] float in [0, 1]
    correctness : [N] float in {0, 1}
    n_bins      : number of equal-width bins

    Returns
    -------
    ece      : scalar ECE
    bin_data : dict with bin statistics for plotting
    """
    assert len(confidences) == len(correctness), "Length mismatch"
    n = len(confidences)
    if n == 0:
        return float("nan"), {}

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf = np.zeros(n_bins)
    bin_acc  = np.zeros(n_bins)
    bin_cnt  = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_conf[i] = confidences[mask].mean()
        bin_acc[i]  = correctness[mask].mean()
        bin_cnt[i]  = mask.sum()

    ece = float((bin_cnt / max(n, 1) * np.abs(bin_conf - bin_acc)).sum())

    bin_data = {
        "bin_conf": bin_conf.tolist(),
        "bin_acc":  bin_acc.tolist(),
        "bin_cnt":  bin_cnt.tolist(),
        "bin_edges": bins.tolist(),
        "ece":       ece,
        "n":         n,
    }
    return ece, bin_data


def brier_score(confidences: np.ndarray, correctness: np.ndarray) -> float:
    """Mean squared error between confidence and correctness."""
    return float(np.mean((confidences - correctness) ** 2))


def negative_log_likelihood(confidences: np.ndarray, correctness: np.ndarray) -> float:
    """NLL: -mean( y * log(p) + (1-y) * log(1-p) )."""
    eps = 1e-8
    conf = np.clip(confidences, eps, 1 - eps)
    nll = -(correctness * np.log(conf) + (1 - correctness) * np.log(1 - conf))
    return float(np.mean(nll))


def compute_all_calibration(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """Compute ECE, Brier, NLL, and reliability diagram data in one call."""
    ece, bin_data = expected_calibration_error(confidences, correctness, n_bins=n_bins)
    bs = brier_score(confidences, correctness)
    nll = negative_log_likelihood(confidences, correctness)
    return {
        "ece":    ece,
        "brier":  bs,
        "nll":    nll,
        "n":      len(confidences),
        "mean_conf":  float(np.mean(confidences)),
        "mean_acc":   float(np.mean(correctness)),
        "bins":       bin_data,
    }


# ---------------------------------------------------------------------------
# Load predictions from JSONL and compute calibration
# ---------------------------------------------------------------------------

def load_predictions_for_calibration(jsonl_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load (confidence, correctness) from a preds_*.jsonl file.

    Expects records with keys: confidence (float), correct (bool/0/1).
    Records with confidence=None are skipped.
    """
    confs, corrs = [], []
    for line in jsonl_path.open():
        r = json.loads(line)
        conf = r.get("confidence")
        if conf is None:
            continue
        correct = float(r.get("correct", 0))
        confs.append(float(conf))
        corrs.append(correct)
    return np.array(confs, dtype=float), np.array(corrs, dtype=float)


def bootstrap_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
    n_bins: int = 10,
) -> Tuple[float, float, float, float]:
    """Bootstrap 95% CI for ECE. Returns (mean, std, ci_lo, ci_hi)."""
    rng = np.random.default_rng(seed)
    n = len(confidences)
    ece_base, _ = expected_calibration_error(confidences, correctness, n_bins)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        e, _ = expected_calibration_error(
            confidences[idx], correctness[idx], n_bins
        )
        boots.append(e)
    boots = np.array(boots)
    return float(ece_base), float(boots.std()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
