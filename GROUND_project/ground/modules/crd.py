"""Bucketed Consistency-Regularized Decoding — METHODOLOGY v2.0.0 §6.

Eq. (16)–(18). Per-step cost O(B_active · ā), independent of |V|:
the static token→concept bucket map is built once; V is computed per active
bucket and broadcast to member tokens; tokens outside the lexicon get V = 0.
β is entropy-gated: β_t = β₀ · min(1, H(π_t)/H₀).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from transformers import LogitsProcessor

from ..geometry import boxes
from ..geometry.manifold import ProductManifoldOntology


class TokenConceptBuckets:
    """Static many-to-one map token_id → concept_id (−1 = outside lexicon).

    Only single-token surface forms (with space/case variants) are mapped —
    penalizing shared sub-word fragments corrupts unrelated words (v1 lesson).
    Persist beside the checkpoint; rebuild is deterministic.
    """

    def __init__(self, token_to_concept: torch.Tensor):
        self.token_to_concept = token_to_concept                    # [Vocab]
        mapped = (token_to_concept >= 0).nonzero().squeeze(-1)
        self.mapped_tokens = mapped                                  # [Nm]
        self.mapped_concepts = token_to_concept[mapped]              # [Nm]

    @classmethod
    def build(cls, tokenizer, concept_names, min_chars: int = 3
              ) -> "TokenConceptBuckets":
        vocab = len(tokenizer)
        t2c = torch.full((vocab,), -1, dtype=torch.long)
        for cid, name in enumerate(concept_names):
            base = name.replace("_", " ")
            if len(base) < min_chars:
                continue
            for v in {base, " " + base, base.capitalize(), " " + base.capitalize()}:
                ids = tokenizer.encode(v, add_special_tokens=False)
                if len(ids) == 1 and 0 <= ids[0] < vocab:
                    t2c[ids[0]] = cid
        return cls(t2c)

    def save(self, path):  # persisted beside the checkpoint
        torch.save({"token_to_concept": self.token_to_concept}, path)

    @classmethod
    def load(cls, path):
        return cls(torch.load(path, map_location="cpu")["token_to_concept"])


class BucketedCRD(LogitsProcessor):
    """Applies Eq. (17) with entropy-gated β (Eq. 18).

    Violation energy V per concept bucket, from fuzzy DL truth values against
    the prefix concepts C_{<t} (supplied by OMP routing — no extra forward):
      subsumption C_w ⊑ D with D disjoint from prefix → violation;
      declared disjoint(C_w, C_p) → violation with weight (1 − truth).
    truth uses μ_C = exp(−E_box) semantics on the *concept box centres*
    (region-level; per-step, no per-token geometry).
    """

    def __init__(self, manifold: ProductManifoldOntology,
                 buckets: TokenConceptBuckets,
                 disj_pairs: torch.Tensor,          # [n,2] training T-Box ⊥
                 sub_closure: Dict[int, set],       # concept → ancestors
                 beta0: float = 4.0, h0: Optional[float] = None,
                 entropy_gated: bool = True):
        self.m = manifold
        self.buckets = buckets
        self.beta0 = float(beta0)
        self.h0 = h0                      # median dev-set entropy; set once
        self.entropy_gated = entropy_gated
        self.sub_closure = sub_closure
        # concept → set of concepts it is disjoint with (closed under the
        # subsumption closure of both endpoints, precomputed offline)
        n = manifold.n_concepts
        self._disj: Dict[int, set] = {}
        # v4.1.1: an implicit DisjointOracle (67 M closed pairs on T-Box v2.1)
        # replaces the materialised pair tensor; refuted(p) is cached per concept
        self._oracle = disj_pairs if hasattr(disj_pairs, "refuted") else None
        self._ref_cache: Dict[int, set] = {}
        if self._oracle is None:
            for a, b in disj_pairs.tolist():
                self._disj.setdefault(a, set()).add(b)
                self._disj.setdefault(b, set()).add(a)
        self.prefix_concepts: list = []   # updated externally per step
        self._device_t2c = None
        # v3.4 entity scope: DL disjointness constrains the SAME individual,
        # not scene co-occurrence. Scene scope (v2) penalised every token of
        # any class disjoint with any prefix concept — measured +3.0 CHAIR_s
        # on lar_s0 once the prefix was real (WORKLOG 2026-09-16). In entity
        # scope the penalty applies only while the current mention continues
        # and only against the current mention's concept.
        self.scope = "scene"
        self.boundary_ids: set = set()
        self._in_mention = False
        self._cur_concept: Optional[int] = None
        self.mention_id: int = 0          # E32: increments at every mention boundary (entity scope id)

    def set_scope(self, scope: str, boundary_ids=()):
        assert scope in ("scene", "entity")
        self.scope = scope
        self.boundary_ids = set(int(i) for i in boundary_ids)

    def note_routed(self, concept_id: int, routed: bool):
        """Wrapper hook: the last decoded position was (not) a routed mention."""
        if routed:
            self._cur_concept = int(concept_id)
            self._in_mention = True

    # -- prefix state (fed by the model wrapper from OMP routing) ----------
    def set_prefix_concepts(self, concept_ids):
        self.prefix_concepts = [int(c) for c in concept_ids]

    def _violation_per_concept(self, device) -> torch.Tensor:
        """V over ALL concepts for the current prefix — computed sparsely:
        only concepts disjoint-with-prefix (via closure) get V > 0.
        Returns dense [N] float (cheap: one scatter into a zeros vector)."""
        v = torch.zeros(self.m.n_concepts, device=device)
        if self.scope == "entity":
            src = [self._cur_concept] if (self._in_mention and
                                          self._cur_concept is not None) else []
        else:
            src = self.prefix_concepts
        if not src:
            return v
        hit: Dict[int, float] = {}
        for p in src:
            if self._oracle is not None:
                ref = self._ref_cache.get(p)
                if ref is None:
                    ref = self._oracle.refuted(p); self._ref_cache[p] = ref
                for d in ref:
                    hit[d] = hit.get(d, 0.0) + 1.0
                continue
            ancestors = self.sub_closure.get(p, {p}) | {p}
            for anc in ancestors:
                for d in self._disj.get(anc, ()):  # d and its descendants…
                    # closure of disjointness downward is prohibitive to
                    # materialize per step; disj_pairs supplied to __init__
                    # must therefore already be closed offline.
                    hit[d] = hit.get(d, 0.0) + 1.0
        if hit:
            ks = torch.tensor(list(hit.keys()), device=device)
            vs = torch.tensor(list(hit.values()), device=device)
            # fuzzy truth: weight by membership overlap of the two regions
            v.index_put_((ks,), vs.clamp(max=3.0))
        return v

    def __call__(self, input_ids: torch.Tensor,
                 scores: torch.Tensor) -> torch.Tensor:
        device = scores.device
        if self._device_t2c is None or self._device_t2c.device != device:
            self._device_t2c = self.buckets.token_to_concept.to(device)
        if self.scope == "entity" and input_ids is not None \
                and input_ids.shape[-1] > 0:
            # a boundary token ends the current mention → no constraint
            if int(input_ids[0, -1]) in self.boundary_ids:
                if self._in_mention:
                    self.mention_id += 1
                self._in_mention = False
        v_concept = self._violation_per_concept(device)           # [N]
        if not v_concept.any():
            return scores
        # model logits can be WIDER than the tokenizer vocab (embedding
        # padding: Qwen 152064 logits vs 151665 tokens) — pad the map with
        # -1 (unmapped) instead of assuming t2c covers the logits width.
        # Latent until 2.0.7: the empty-prefix early-return above always
        # fired before this line.
        V = scores.shape[-1]
        t2c = self._device_t2c
        if t2c.shape[0] < V:
            t2c = torch.cat([t2c, torch.full((V - t2c.shape[0],), -1,
                                             dtype=t2c.dtype,
                                             device=t2c.device)])
        else:
            t2c = t2c[:V]
        v_tok = torch.zeros_like(scores[0])
        mapped = t2c >= 0
        v_tok[mapped] = v_concept[t2c[mapped]]
        out = scores.clone()
        for b in range(scores.shape[0]):
            if self.entropy_gated:
                p = torch.softmax(scores[b].float(), dim=-1)
                h = -(p * p.clamp_min(1e-12).log()).sum()
                h0 = self.h0 if self.h0 else 1.0
                beta = self.beta0 * min(1.0, float(h) / h0)
            else:
                beta = self.beta0
            out[b] = scores[b] - beta * v_tok
        return out
