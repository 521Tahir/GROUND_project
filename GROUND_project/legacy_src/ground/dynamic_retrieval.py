"""Dynamic Ontology Retrieval (Component B).

Given an (image, question) pair, retrieves the most relevant concept subgraph
from the ontology instead of using the full static T-Box.

Design:
  - Multimodal query: CLIP image embedding + SBERT question embedding
  - Concept scoring: cosine similarity against concept SBERT embeddings
  - Subgraph construction: take top-K concepts + their 1-hop ontology neighbours
  - Edge index built as a sparse adjacency for the GNN (Component A)

Why this helps:
  - The full 5K-concept ontology is too large for per-token routing — most concepts
    are irrelevant to any given image/question.
  - Restricting to a 64–128 concept subgraph reduces noise, speeds up GNN, and
    makes the manifold projection meaningful.

Usage:
    retriever = DynamicOntologyRetriever.load(
        "data/ontology/ground_ontology_v2.json",
        "data/ontology/concept_embeddings_v2.pt",
    )
    subgraph = retriever.retrieve(image_emb, question_text, top_k=64)
    # subgraph.concept_ids: [M] long
    # subgraph.edge_index:  [2, E] long  (within-subgraph indices)
    # subgraph.edge_type:   [E] long  (0=subsumption, 1=disjoint, 2=role)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F


@dataclass
class OntologySubgraph:
    concept_ids: torch.Tensor     # [M] global concept indices
    concept_names: List[str]
    edge_index: torch.Tensor      # [2, E] local indices within subgraph
    edge_type: torch.Tensor       # [E] 0=subsumption, 1=disjoint, 2=role
    local_embeddings: torch.Tensor  # [M, D] SBERT embeddings for subgraph nodes


class DynamicOntologyRetriever:
    """Retrieves a relevant concept subgraph per (image, question) query."""

    EDGE_SUBSUMPTION = 0
    EDGE_DISJOINT = 1
    EDGE_ROLE = 2

    def __init__(
        self,
        concepts: List[str],
        axioms: List[Dict],
        concept_embeddings: torch.Tensor,  # [N, D] normalized
        faiss_index=None,
    ) -> None:
        self.concepts = concepts
        self.n = len(concepts)
        self.c2i = {c: i for i, c in enumerate(concepts)}
        self._emb = F.normalize(concept_embeddings.float().cpu(), dim=-1)  # [N, D]
        self._faiss = faiss_index

        # Pre-build adjacency lists from axioms
        # adj[i] = list of (j, edge_type)
        self._adj: List[List[Tuple[int, int]]] = [[] for _ in range(self.n)]
        for ax in axioms:
            h = self.c2i.get(ax.get("head", ""))
            t = self.c2i.get(ax.get("tail", ""))
            if h is None or t is None:
                continue
            kind = ax.get("kind", "")
            if kind == "subsumption":
                self._adj[h].append((t, self.EDGE_SUBSUMPTION))
                self._adj[t].append((h, self.EDGE_SUBSUMPTION))
            elif kind == "disjoint":
                self._adj[h].append((t, self.EDGE_DISJOINT))
                self._adj[t].append((h, self.EDGE_DISJOINT))
            elif kind == "role":
                self._adj[h].append((t, self.EDGE_ROLE))

    # ------------------------------------------------------------------ #
    # Factory                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def load(
        cls,
        ontology_path: str | Path,
        embeddings_path: str | Path,
    ) -> "DynamicOntologyRetriever":
        with Path(ontology_path).open() as f:
            data = json.load(f)
        concepts = list(data["concepts"])
        axioms = list(data.get("axioms", []))

        emb_data = torch.load(embeddings_path, map_location="cpu")
        embeddings = emb_data["embeddings"].float()
        if embeddings.shape[0] != len(concepts):
            # Align: trim or pad
            m = min(embeddings.shape[0], len(concepts))
            concepts = concepts[:m]
            embeddings = embeddings[:m]

        faiss_index = None
        try:
            import faiss
            idx = faiss.IndexFlatIP(embeddings.shape[-1])
            idx.add(F.normalize(embeddings, dim=-1).numpy())
            faiss_index = idx
        except Exception:
            pass

        return cls(concepts, axioms, embeddings, faiss_index=faiss_index)

    # ------------------------------------------------------------------ #
    # Query encoding                                                       #
    # ------------------------------------------------------------------ #

    def _encode_text(self, text: str) -> torch.Tensor:
        """Encode text query → [D] L2-normalized vector via SBERT."""
        try:
            from sentence_transformers import SentenceTransformer
            if not hasattr(self, "_sbert"):
                self._sbert = SentenceTransformer("all-MiniLM-L6-v2")
            v = self._sbert.encode([text], normalize_embeddings=True, convert_to_tensor=True)
            return v[0].float().cpu()
        except Exception:
            return torch.zeros(self._emb.shape[-1])

    # ------------------------------------------------------------------ #
    # Core retrieval                                                        #
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        question: str,
        image_emb: Optional[torch.Tensor] = None,
        top_k: int = 64,
        hop: int = 1,
    ) -> OntologySubgraph:
        """
        Args:
            question:  natural language question string
            image_emb: optional CLIP image embedding [D'] (projected to concept space)
            top_k:     number of seed concepts to retrieve
            hop:       number of hops to expand the subgraph
        Returns:
            OntologySubgraph with local edge_index
        """
        q_emb = self._encode_text(question)                     # [D]
        scores = self._emb @ q_emb                              # [N] cosine scores

        if image_emb is not None:
            # Fuse image and text scores (equal weight)
            img = F.normalize(image_emb.float().cpu(), dim=-1)
            if img.shape[-1] == self._emb.shape[-1]:
                img_scores = self._emb @ img
                scores = 0.5 * scores + 0.5 * img_scores

        k_seed = min(top_k, self.n)
        _, seed_ids = torch.topk(scores, k=k_seed)
        seed_set: Set[int] = set(seed_ids.tolist())

        # 1-hop expansion
        if hop > 0:
            expansion: Set[int] = set()
            for sid in list(seed_set):
                for (nbr, _) in self._adj[sid]:
                    expansion.add(nbr)
            # Keep top expansion nodes by score
            exp_list = sorted(expansion - seed_set, key=lambda x: scores[x].item(), reverse=True)
            seed_set.update(exp_list[:top_k // 2])

        subgraph_ids = sorted(seed_set)[:top_k * 2]   # cap at 2×top_k
        local = {gid: li for li, gid in enumerate(subgraph_ids)}
        M = len(subgraph_ids)

        # Build edge_index within subgraph
        src_list, dst_list, etype_list = [], [], []
        for gid in subgraph_ids:
            li = local[gid]
            for (nbr, etype) in self._adj[gid]:
                if nbr in local:
                    src_list.append(li)
                    dst_list.append(local[nbr])
                    etype_list.append(etype)

        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            edge_type = torch.tensor(etype_list, dtype=torch.long)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_type = torch.zeros(0, dtype=torch.long)

        concept_ids_tensor = torch.tensor(subgraph_ids, dtype=torch.long)
        local_emb = self._emb[concept_ids_tensor]  # [M, D]
        names = [self.concepts[i] for i in subgraph_ids]

        return OntologySubgraph(
            concept_ids=concept_ids_tensor,
            concept_names=names,
            edge_index=edge_index,
            edge_type=edge_type,
            local_embeddings=local_emb,
        )

    def retrieve_facts(self, question: str, top_k: int = 5) -> List[str]:
        """Return top-k concept names most relevant to the question (for RAG prefix)."""
        q_emb = self._encode_text(question)
        scores = self._emb @ q_emb
        k = min(top_k, self.n)
        _, ids = torch.topk(scores, k)
        return [self.concepts[i.item()] for i in ids]
