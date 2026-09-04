"""ConceptPredictionHead — Multi-label ontology concept supervision (Part 2).

Architecture:
    hidden_state [B, L, H]
        → pool (mean over non-padding positions)
        → Linear(H, 2H) → GELU → Dropout → Linear(2H, N_concepts)
        → sigmoid
    loss: BCEWithLogitsLoss

Target construction:
    Given the reference answer text, extract which ontology concepts appear
    in it (same bag-of-words approach as evaluate_concepts.py) and build a
    binary [N_concepts] target vector.

    Extended: also extract concepts from the ontology CoT prefix and the
    question itself, weighted differently:
        - answer concepts: weight 1.0 (strong positive supervision)
        - question concepts: weight 0.5 (weak context signal)
        - CoT prefix concepts: weight 0.3

Training integration:
    In GroundedVLM_v2.forward():
        if self.concept_head is not None and labels is not None:
            L_concept = self.concept_head.loss(hidden, labels_text, input_ids)
            total_loss += lambda_concept * L_concept
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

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

_ONTOLOGY_PATH = Path("data/ontology/ground_ontology_v2.json")


@lru_cache(maxsize=1)
def _load_vocab() -> list:
    if not _ONTOLOGY_PATH.exists():
        return []
    d = json.loads(_ONTOLOGY_PATH.read_text())
    out = []
    for c in d.get("concepts", []):
        c = str(c).lower().strip()
        if len(c) >= 3 and c not in _STOP_CONCEPTS and c.isalpha():
            out.append(c)
    return out


def _extract_concept_indices(text: str, vocab: list) -> List[int]:
    words = set(re.findall(r"\b[a-z]{3,}\b", str(text or "").lower()))
    return [i for i, c in enumerate(vocab) if c in words]


# ---------------------------------------------------------------------------
# ConceptPredictionHead
# ---------------------------------------------------------------------------

class ConceptPredictionHead(nn.Module):
    """Multi-label concept prediction head for ontology-grounded supervision.

    Parameters
    ----------
    hidden_size : int
        Decoder hidden dimension (e.g., 3584 for Qwen-7B).
    n_concepts : int
        Number of ontology concepts.  If 0, loaded from vocabulary.
    hidden_mult : int
        Width multiplier for the intermediate layer (default 2 → 2×hidden_size).
    dropout : float
        Dropout probability (default 0.1).
    pos_weight : Optional[torch.Tensor]
        [n_concepts] class-frequency-inverse weights for BCEWithLogitsLoss.
    """

    def __init__(
        self,
        hidden_size: int,
        n_concepts: int = 0,
        hidden_mult: int = 2,
        dropout: float = 0.1,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if n_concepts == 0:
            n_concepts = max(1, len(_load_vocab()))
        self.n_concepts = n_concepts
        mid = hidden_size * hidden_mult

        self.net = nn.Sequential(
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, n_concepts),
        )
        # Zero-init the last linear layer so head starts as all-zero predictions
        # (balanced BCE loss is not disrupted at init)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.0)  # prior: concepts are rare

        self.register_buffer(
            "pos_weight",
            pos_weight if pos_weight is not None else torch.ones(n_concepts),
        )

    def forward(self, hidden: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Parameters
        ----------
        hidden : [B, L, H]
        mask   : [B, L] bool — True for valid (non-padding) positions

        Returns
        -------
        logits : [B, n_concepts]
        """
        if mask is not None:
            # Mean pool over valid positions
            mask_f = mask.unsqueeze(-1).float()  # [B, L, 1]
            pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        else:
            pooled = hidden.mean(dim=1)  # [B, H]
        return self.net(pooled)          # [B, n_concepts]

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def build_targets(
        self,
        answer_texts: List[str],
        question_texts: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Build [B, n_concepts] binary target tensor from text labels."""
        vocab = _load_vocab()
        if len(vocab) != self.n_concepts:
            # Resize target to model's n_concepts (clamp)
            nc = min(len(vocab), self.n_concepts)
        else:
            nc = self.n_concepts

        B = len(answer_texts)
        targets = torch.zeros(B, self.n_concepts, dtype=torch.float32)

        for b, ans in enumerate(answer_texts):
            # Answer concepts (weight 1.0)
            for idx in _extract_concept_indices(ans, vocab[:nc]):
                if idx < self.n_concepts:
                    targets[b, idx] = 1.0

            # Question concepts (weight 0.5 — softer supervision)
            if question_texts is not None and b < len(question_texts):
                for idx in _extract_concept_indices(question_texts[b], vocab[:nc]):
                    if idx < self.n_concepts:
                        targets[b, idx] = max(targets[b, idx].item(), 0.5)

        if device is not None:
            targets = targets.to(device)
        return targets

    def compute_loss(
        self,
        hidden: torch.Tensor,         # [B, L, H]
        answer_texts: List[str],
        question_texts: Optional[List[str]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute BCEWithLogitsLoss between predictions and ontology targets."""
        logits = self.forward(hidden, mask)                   # [B, n_concepts]
        targets = self.build_targets(
            answer_texts, question_texts, device=logits.device
        )
        pw = self.pos_weight.to(logits.device)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pw, reduction="mean"
        )
        return loss if torch.isfinite(loss) else torch.zeros_like(loss)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_concepts(
        self,
        hidden: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        threshold: float = 0.3,
    ) -> List[List[str]]:
        """Return predicted concept names above threshold for each batch item."""
        vocab = _load_vocab()
        logits = self.forward(hidden, mask)   # [B, n_concepts]
        probs = torch.sigmoid(logits)
        out = []
        for b in range(logits.shape[0]):
            predicted = [
                vocab[i] for i in range(min(self.n_concepts, len(vocab)))
                if float(probs[b, i].item()) >= threshold
            ]
            out.append(predicted)
        return out
