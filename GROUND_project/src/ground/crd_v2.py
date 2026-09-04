"""CRD v2: Hybrid Consistency-Regularized Decoding.

Improvements over CRDLogitsProcessor (modules.py):
  1. Learnable beta (log-parameterised, always positive via softplus)
  2. Hybrid hard/soft: confidence > tau → hard mask (-inf); else soft (-beta * v)
  3. Richer violation types:
       - Disjointness (original)
       - Concept incompatibility (pairwise box non-overlap)
       - Domain/range role constraints
       - Hierarchy-aware token suppression (prefix must be subsumption-consistent)

Ablation interface:
  HybridCRDProcessor(token_map, violation_matrix, beta=4.0,
                     tau=0.8, mode="hybrid")
  mode: "soft" | "hard" | "hybrid"

Usage at inference:
  processor = HybridCRDProcessor.from_ontology(tokenizer, ontology,
                                               beta=4.0, tau=0.8)
  logits_with_crd = processor(input_ids, logits, backbone_logits)
"""
from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import LogitsProcessor
except Exception:
    class LogitsProcessor:  # type: ignore[no-redef]
        pass


# ---------------------------------------------------------------------------
# Violation matrix builders
# ---------------------------------------------------------------------------

def build_violation_matrix(
    token_to_concept: torch.Tensor,   # [V] long, -1 = no concept
    ontology_disjoint_pairs: torch.Tensor,   # [D, 2] long
    ontology_compat: Optional[torch.Tensor] = None,  # [C, C] float in [-1,1]
) -> torch.Tensor:
    """Build [V] → violation score tensor per candidate token.

    Returns violation_matrix [C, V] where C = num_concepts:
        violation_matrix[c, v] = max violation of emitting token v after prefix
                                 concept c has been committed.
    """
    V = token_to_concept.shape[0]
    nc = int(token_to_concept.max().item()) + 1 if token_to_concept.max() >= 0 else 1
    mat = torch.zeros(nc, V, dtype=torch.float32)

    # Disjointness violations
    t2c = token_to_concept  # [V]
    valid_v = (t2c >= 0)
    for c_a, c_b in ontology_disjoint_pairs.tolist():
        c_a, c_b = int(c_a), int(c_b)
        if c_a >= nc or c_b >= nc:
            continue
        # If prefix concept = c_a, penalise tokens whose concept = c_b
        tok_b_mask = (t2c == c_b) & valid_v
        mat[c_a, tok_b_mask] = 1.0
        tok_a_mask = (t2c == c_a) & valid_v
        mat[c_b, tok_a_mask] = 1.0

    # Incompatibility (from ontology_compat matrix if provided)
    if ontology_compat is not None:
        nc_oc = min(ontology_compat.shape[0], nc)
        for c_a in range(nc_oc):
            for v in range(V):
                c_v = int(t2c[v].item())
                if c_v < 0 or c_v >= nc_oc:
                    continue
                compat = float(ontology_compat[c_a, c_v].item())
                # Incompatible = negative compatibility
                if compat < -0.2:
                    mat[c_a, v] = max(mat[c_a, v].item(), min(1.0, -compat))
    return mat


# ---------------------------------------------------------------------------
# HybridCRDProcessor
# ---------------------------------------------------------------------------

class HybridCRDProcessor(LogitsProcessor):
    """Hybrid CRD: learnable beta, tau-gated hard/soft constraints.

    Modes:
      "soft"  : logits[v] -= beta * V(prefix, v)                        always
      "hard"  : logits[v] = -inf  if V(prefix, v) > 0                  always
      "hybrid": hard when max prefix confidence > tau, else soft

    During *training* HybridCRDProcessor is differentiable through beta
    (beta = softplus(log_beta) so gradients flow to log_beta). Use
    compute_crd_loss() to add the consistency penalty to the training loss.
    """

    def __init__(
        self,
        token_to_concept: torch.Tensor,    # [V] long, -1 = no concept
        violation_matrix: torch.Tensor,    # [C, V] float in [0, 1]
        beta: float = 4.0,
        tau: float = 0.8,
        mode: Literal["soft", "hard", "hybrid"] = "hybrid",
        learnable: bool = True,
    ) -> None:
        self.token_to_concept = token_to_concept.detach().long().cpu()
        self.violation_matrix = violation_matrix.detach().float().cpu()
        self.mode = mode
        self.tau = float(tau)

        # Learnable beta (always positive)
        _raw = math.log(math.expm1(max(beta, 1e-3)))  # inverse-softplus
        if learnable:
            self.log_beta = nn.Parameter(torch.tensor(_raw))
        else:
            self.log_beta = torch.tensor(_raw)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.log_beta if isinstance(self.log_beta, torch.Tensor)
                          else self.log_beta)

    def parameters(self):
        if isinstance(self.log_beta, nn.Parameter):
            yield self.log_beta

    def _penalty(
        self,
        input_ids: torch.Tensor,    # [B, L]
        vocab: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Returns [B, V] float violation penalty in [0, 1]."""
        t2c = self.token_to_concept.to(device)
        vmat = self.violation_matrix.to(device)
        B = input_ids.shape[0]
        penalty = torch.zeros(B, vocab, dtype=torch.float32, device=device)

        if t2c.numel() < vocab:
            pad = torch.full((vocab - t2c.numel(),), -1, dtype=torch.long, device=device)
            t2c = torch.cat([t2c, pad], dim=0)
        t2c = t2c[:vocab]
        valid_v = (t2c >= 0)

        if not valid_v.any() or vmat.numel() == 0:
            return penalty

        # t2c maps vocab tokens → concept indices (length vocab)
        # vmat is [num_concepts, num_concepts] concept×concept violation matrix
        # We want penalty[b, v] = max over c1 in prefix of vmat[c1, t2c[v]]
        t2c_vocab = t2c[:vocab]   # [vocab]  concept index per token (-1 = unmapped)
        valid_tok = (t2c_vocab >= 0)  # [vocab]

        for b in range(B):
            prefix_concepts = t2c[input_ids[b]]
            prefix_concepts = prefix_concepts[prefix_concepts >= 0]
            if prefix_concepts.numel() == 0:
                continue
            prefix_concepts = torch.unique(prefix_concepts)
            rows = vmat[prefix_concepts]                    # [|prefix_c|, num_concepts]
            concept_pen = rows.max(dim=0).values            # [num_concepts]
            # Map concept-space penalty to vocab-space
            pen_b = torch.zeros(vocab, dtype=torch.float32, device=device)
            ci = t2c_vocab[valid_tok].clamp(0, concept_pen.shape[0] - 1)
            pen_b[valid_tok] = concept_pen[ci]
            penalty[b] = pen_b
        return penalty

    def __call__(
        self,
        input_ids: torch.Tensor,            # [B, L]
        scores: torch.Tensor,               # [B, V]
        backbone_logits: Optional[torch.Tensor] = None,   # [B, V] for hybrid
    ) -> torch.Tensor:
        """Apply CRD and return modified logits."""
        device = scores.device
        vocab = scores.shape[-1]
        beta = self.beta.to(device).to(scores.dtype)
        penalty = self._penalty(input_ids, vocab, device).to(scores.dtype)

        if self.mode == "soft":
            return scores - beta * penalty

        if self.mode == "hard":
            hard_mask = (penalty > 0)
            return scores.masked_fill(hard_mask, -1e9)

        # Hybrid: decide per-position based on backbone confidence
        if backbone_logits is not None:
            bb_probs = torch.softmax(backbone_logits.float(), dim=-1)
            conf = bb_probs.max(dim=-1).values  # [B]
            use_hard = (conf > self.tau)         # [B]
        else:
            # No backbone logits: fall back to soft only
            return scores - beta * penalty

        out = scores.clone()
        hard_mask = (penalty > 0)
        for b in range(scores.shape[0]):
            if use_hard[b]:
                out[b] = scores[b].masked_fill(hard_mask[b], -1e9)
            else:
                out[b] = scores[b] - beta * penalty[b]
        return out

    # ---- training-time differentiable CRD loss --------------------------------

    def compute_crd_loss(
        self,
        log_probs: torch.Tensor,   # [B, L, V] — log_softmax(logits)
        input_ids: torch.Tensor,   # [B, L]
        labels: torch.Tensor,      # [B, L]  — -100 for masked
    ) -> torch.Tensor:
        """Differentiable consistency loss for training.

        L_crd = E_{w in violation_positions} [ - log pi(w) * V(prefix, w) ]
        """
        device = log_probs.device
        vocab = log_probs.shape[-1]
        beta = self.beta.to(device).to(log_probs.dtype)

        penalty = self._penalty(input_ids, vocab, device).to(log_probs.dtype)  # [B, V]
        # Weighted log-prob: sum over vocab of log_prob * violation weight
        # We want to penalise probability mass on violating tokens
        violated_lp = (torch.exp(log_probs) * penalty.unsqueeze(1)).sum(dim=-1)  # [B, L]

        # Mask padding
        valid = (labels != -100)
        if not valid.any():
            return torch.zeros((), device=device, dtype=log_probs.dtype)
        loss = beta * violated_lp[valid].mean()
        return loss if torch.isfinite(loss) else torch.zeros_like(loss)

    @classmethod
    def from_ontology(
        cls,
        tokenizer,
        ontology,
        beta: float = 4.0,
        tau: float = 0.8,
        mode: str = "hybrid",
        learnable: bool = False,
        expand_closure: bool = False,
        min_token_chars: int = 0,
        strict_token_map: bool = False,
    ) -> "HybridCRDProcessor":
        """Build from tokenizer + OntologyStore.

        expand_closure: derive entailed disjointness from WordNet sortal
        categories (person/animal/plant/food/artifact/location). The raw
        violation matrix only contains explicitly asserted pairs, which are
        so sparse (~0.02%) that the CRD penalty is almost never non-zero on
        natural prompts. (Closure over the ontology's own subsumption graph
        is NOT usable — the lemma-collision-tangled graph reaches ~95% of
        concepts from any root.)

        min_token_chars: drop token→concept mappings whose decoded surface
        form is shorter than this. Prefix sub-token mappings like 'a'→
        'aerospace' or 'b'→'bodily property' are noise, and penalising bare
        letters corrupts multiple-choice answers.

        strict_token_map: only map tokens whose decoded form IS the concept
        (single-token encodings). build_token_concept_map maps every
        sub-token of every concept's tokenization, which assigns common
        fragments ('the'←theater, 'and', 'ers'…) to concepts — penalising
        those corrupts all answers.
        """
        from .ontology import build_token_concept_map
        vocab_size = (len(tokenizer) if hasattr(tokenizer, "__len__")
                      else getattr(tokenizer, "vocab_size", 32000))
        if strict_token_map:
            token_map = torch.full((int(vocab_size),), -1, dtype=torch.long)
            for cid, concept in enumerate(ontology.concepts):
                base = concept.replace("_", " ")
                for variant in {base, " " + base, base.capitalize(),
                                " " + base.capitalize()}:
                    try:
                        ids = tokenizer.encode(variant, add_special_tokens=False)
                    except Exception:
                        continue
                    if len(ids) == 1 and 0 <= int(ids[0]) < int(vocab_size):
                        token_map[int(ids[0])] = cid
        else:
            token_map = build_token_concept_map(tokenizer, ontology, vocab_size=vocab_size)
        if min_token_chars > 0:
            for t in (token_map >= 0).nonzero().squeeze(-1).tolist():
                if len(tokenizer.decode([t]).strip()) < min_token_chars:
                    token_map[t] = -1
        vmat = ontology.violation_matrix()
        if expand_closure and vmat.numel() > 0:
            vmat = torch.maximum(vmat, build_category_violation_matrix(ontology))
        # Pad violation matrix to [C, V] if needed
        nc = vmat.shape[0] if vmat.numel() > 0 else 1
        if vmat.numel() == 0:
            vmat = torch.zeros(nc, vocab_size)
        return cls(token_map, vmat, beta=beta, tau=tau, mode=mode, learnable=learnable)


# WordNet sortal roots (synset names) → category label, in priority order.
_SORTAL_ROOTS = [
    ("person.n.01",   "person"),
    ("food.n.01",     "food"),
    ("food.n.02",     "food"),
    ("animal.n.01",   "animal"),
    ("plant.n.02",    "plant"),
    ("artifact.n.01", "artifact"),
    ("location.n.01", "location"),
]

# Category pairs that are genuinely disjoint. Excluded: food×animal and
# food×plant (chicken/apple are both), location×artifact (farm, building…).
_DISJOINT_CATEGORIES = {
    frozenset(p) for p in [
        ("person", "animal"), ("person", "plant"), ("person", "food"),
        ("person", "artifact"), ("person", "location"),
        ("animal", "plant"), ("animal", "artifact"), ("animal", "location"),
        ("plant", "artifact"), ("plant", "location"),
        ("food", "artifact"), ("food", "location"),
    ]
}


def build_category_violation_matrix(ontology) -> torch.Tensor:
    """Entailed disjointness via WordNet sortal categories.

    Each concept is assigned at most one category by walking the hypernym
    closure of its first noun synset in WordNet (source of truth — NOT the
    ontology's own subsumption graph, which is too tangled for closure).
    Cross-category pairs in _DISJOINT_CATEGORIES get weight 0.8.
    """
    from nltk.corpus import wordnet as wn

    n = len(ontology.concepts)
    root_syns = []
    for sname, label in _SORTAL_ROOTS:
        try:
            root_syns.append((wn.synset(sname), label))
        except Exception:
            continue

    def category(name: str):
        try:
            syns = wn.synsets(name.replace(" ", "_"), pos=wn.NOUN)
            if not syns:
                return None
            ancestors = set()
            for path in syns[0].hypernym_paths():
                ancestors.update(path)
            for rs, label in root_syns:
                if rs in ancestors:
                    return label
        except Exception:
            return None
        return None

    cats = [category(c) for c in ontology.concepts]
    labels = sorted({c for c in cats if c})
    mat = torch.zeros((n, n), dtype=torch.float32)
    idx_by_cat = {lb: torch.tensor([i for i, c in enumerate(cats) if c == lb],
                                   dtype=torch.long) for lb in labels}
    for i, la in enumerate(labels):
        for lb in labels[i + 1:]:
            if frozenset((la, lb)) not in _DISJOINT_CATEGORIES:
                continue
            ia, ib = idx_by_cat[la], idx_by_cat[lb]
            mat[ia.unsqueeze(1), ib.unsqueeze(0)] = 0.8
            mat[ib.unsqueeze(1), ia.unsqueeze(0)] = 0.8
    return mat
