"""Soft Concept Mapping (Component C).

Replaces hard token→concept string matching with a dense SBERT-based retriever
that produces a soft probability distribution over concepts for any text span.

Key improvements over the hard map (build_token_concept_map):
  - Handles synonyms, paraphrases, and unseen entities via embedding similarity
  - Soft distribution (not a single hard ID) → compatible with differentiable routing
  - ConceptRouter can use these embeddings as query keys → gradient flows properly
  - Top-k soft assignment replaces 0/1 hard lookup

Usage:
    store = SoftConceptStore.load("data/ontology/concept_embeddings_v2.pt")
    dist = store.query("the golden retriever dog", top_k=8)  # shape [num_concepts]
    ids, weights = store.top_k("running quickly on grass", top_k=8)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class SoftConceptStore:
    """Dense concept index backed by SBERT embeddings + FAISS (or torch cosine search)."""

    def __init__(
        self,
        concepts: List[str],
        embeddings: torch.Tensor,    # [N, D] float32, L2-normalized
        use_faiss: bool = True,
    ) -> None:
        self.concepts = concepts
        self.n = len(concepts)
        self.dim = embeddings.shape[-1]
        # Keep CPU copy for FAISS; keep GPU-friendly tensor for torch cosine
        self._emb_cpu = embeddings.float().cpu()
        self._emb_norm = F.normalize(self._emb_cpu, dim=-1)
        self._faiss_index = None
        if use_faiss:
            try:
                import faiss
                index = faiss.IndexFlatIP(self.dim)
                index.add(self._emb_norm.numpy())
                self._faiss_index = index
            except Exception:
                pass   # fallback to torch

    # ------------------------------------------------------------------ #
    # Factory                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def load(cls, path: str | Path, use_faiss: bool = True) -> "SoftConceptStore":
        data = torch.load(path, map_location="cpu")
        return cls(
            concepts=list(data["concepts"]),
            embeddings=data["embeddings"].float(),
            use_faiss=use_faiss,
        )

    @classmethod
    def build_and_save(
        cls,
        concepts: List[str],
        save_path: str | Path,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> "SoftConceptStore":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        emb = model.encode(
            concepts,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_tensor=True,
        ).float().cpu()
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"concepts": concepts, "embeddings": emb}, save_path)
        return cls(concepts, emb)

    # ------------------------------------------------------------------ #
    # Query                                                                #
    # ------------------------------------------------------------------ #

    @lru_cache(maxsize=8192)
    def _encode(self, text: str) -> torch.Tensor:
        """Encode a text query → [D] float32 normalized vector."""
        try:
            from sentence_transformers import SentenceTransformer
            if not hasattr(self, "_sbert"):
                self._sbert = SentenceTransformer("all-MiniLM-L6-v2")
            v = self._sbert.encode([text], normalize_embeddings=True, convert_to_tensor=True)
            return v[0].float().cpu()
        except Exception:
            return torch.zeros(self.dim)

    def query_scores(self, text: str) -> torch.Tensor:
        """Return cosine similarity scores [N] against all concepts."""
        q = self._encode(text)
        q = F.normalize(q.unsqueeze(0), dim=-1)
        scores = (self._emb_norm @ q.t()).squeeze(-1)  # [N]
        return scores

    def top_k(self, text: str, top_k: int = 8) -> Tuple[List[int], List[float]]:
        """Return (ids, weights) for the top-k most similar concepts."""
        scores = self.query_scores(text)
        k = min(top_k, self.n)
        vals, ids = torch.topk(scores, k)
        weights = torch.softmax(vals * 10.0, dim=-1)  # temperature-scaled
        return ids.tolist(), weights.tolist()

    def soft_distribution(self, text: str, temp: float = 0.1) -> torch.Tensor:
        """Return full soft concept distribution [N] (softmax over cosine sims)."""
        scores = self.query_scores(text)
        return torch.softmax(scores / temp, dim=-1)

    def concept_name(self, idx: int) -> str:
        return self.concepts[idx] if 0 <= idx < self.n else "<unk>"

    def batch_top_k(
        self,
        texts: List[str],
        top_k: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batch encode texts → return ids [B, k] and weights [B, k] tensors."""
        all_ids, all_weights = [], []
        for t in texts:
            ids, weights = self.top_k(t, top_k=top_k)
            # Pad if necessary
            while len(ids) < top_k:
                ids.append(0)
                weights.append(0.0)
            all_ids.append(ids[:top_k])
            all_weights.append(weights[:top_k])
        return torch.tensor(all_ids, dtype=torch.long), torch.tensor(all_weights, dtype=torch.float)


class SoftConceptRouter(torch.nn.Module):
    """Differentiable concept router using stored SBERT embeddings.

    Given a hidden state, projects it to concept embedding space and computes
    a soft distribution over concepts via cosine similarity — fully differentiable.

    Replaces the ConceptRouter (hard linear → top-k) with a soft, embedding-aware
    alternative that generalises to unseen concepts.
    """

    def __init__(
        self,
        hidden_size: int,
        concept_embeddings: torch.Tensor,  # [N, D]
        top_k: int = 8,
        temp: float = 0.1,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.temp = temp
        N, D = concept_embeddings.shape
        self.proj = torch.nn.Linear(hidden_size, D, bias=False)
        # Concept embedding matrix (frozen — these are SBERT outputs)
        self.register_buffer("concept_emb", F.normalize(concept_embeddings.float(), dim=-1))

    def forward(
        self, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden: [B, L, H]
        Returns:
            ids:     [B, L, k] long
            weights: [B, L, k] float (softmax)
            logits:  [B, L, N] float (full cosine scores)
        """
        q = self.proj(hidden)                                    # [B, L, D]
        q = F.normalize(q, dim=-1)
        logits = torch.matmul(q, self.concept_emb.t())          # [B, L, N]
        k = min(self.top_k, logits.shape[-1])
        vals, ids = torch.topk(logits, k=k, dim=-1)
        weights = torch.softmax(vals / self.temp, dim=-1)
        return ids, weights, logits
