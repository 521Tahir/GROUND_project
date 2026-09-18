"""Ontology-Guided Reasoning Graph + GNN (Component A).

Builds a dynamic concept graph per (image, question) from the retrieved subgraph
(Component B) and runs multi-hop message passing to produce graph-aware concept
representations. These are injected into the decoder via a cross-attention bridge.

Architecture:
    OntologySubgraph  →  GNNReasoner (2-layer MPNN)  →  [M, H] node features
    [M, H] node features  →  GraphAttentionBridge     →  decoder hidden residual

Mathematical formulation:
    h_i^(0) = W_emb * z_i  (project SBERT [D] → hidden [H])
    h_i^(l+1) = LayerNorm( h_i^(l) + σ( Σ_{j∈N(i)} W_e^{type} * h_j^(l) / |N(i)| ) )
    output = CrossAttention(decoder_hidden, h^(L))

Edge-type aware message passing:
    - Subsumption (type 0): upward/downward abstraction messages
    - Disjointness (type 1): contrastive messages (negate neighbour repr)
    - Role (type 2): relational messages

Complexity: O(M² * H) where M ≤ 128 (subgraph size) → negligible vs. backbone.

Efficiency: runs ONCE per sample at the start of decoding (cached for all tokens).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_retrieval import OntologySubgraph


class TypedMessagePassing(nn.Module):
    """Single message-passing layer with edge-type-specific weight matrices."""

    N_EDGE_TYPES = 3  # subsumption, disjoint, role

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        # Separate transform per edge type
        self.W_msg = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size, bias=False)
            for _ in range(self.N_EDGE_TYPES)
        ])
        # Disjointness messages are negated (contrastive)
        self._negate_type = 1   # EDGE_DISJOINT
        self.norm = nn.LayerNorm(hidden_size)
        self.act = nn.GELU()

    def forward(
        self,
        h: torch.Tensor,        # [M, H]
        edge_index: torch.Tensor,  # [2, E]
        edge_type: torch.Tensor,   # [E]
    ) -> torch.Tensor:
        M, H = h.shape
        if edge_index.shape[1] == 0:
            return h

        src, dst = edge_index[0], edge_index[1]
        agg = torch.zeros_like(h)   # [M, H]
        count = torch.zeros(M, 1, device=h.device)

        for et in range(self.N_EDGE_TYPES):
            mask = (edge_type == et)
            if not mask.any():
                continue
            s = src[mask]
            d = dst[mask]
            msg = self.W_msg[et](h[s])          # [E_t, H]
            if et == self._negate_type:
                msg = -msg                       # contrastive: disjoint negates
            agg.index_add_(0, d, msg)
            count.index_add_(0, d, torch.ones(mask.sum(), 1, device=h.device))

        count = count.clamp(min=1.0)
        agg = agg / count                        # mean aggregation
        return self.norm(h + self.act(agg))


class GNNReasoner(nn.Module):
    """2-layer typed GNN for ontology-guided reasoning.

    Input:  OntologySubgraph (local_embeddings [M, D], edge_index, edge_type)
    Output: node representations [M, H] after 2 rounds of message passing
    """

    def __init__(
        self,
        emb_dim: int,        # SBERT embedding dim (e.g., 384)
        hidden_size: int,    # decoder hidden size (e.g., 3584 for Qwen-7B)
        gnn_hidden: int = 256,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        # Project SBERT [D] → GNN hidden [H_gnn]
        self.input_proj = nn.Sequential(
            nn.Linear(emb_dim, gnn_hidden),
            nn.LayerNorm(gnn_hidden),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([
            TypedMessagePassing(gnn_hidden) for _ in range(n_layers)
        ])
        # Project GNN output [H_gnn] → decoder hidden [H_dec]
        self.output_proj = nn.Linear(gnn_hidden, hidden_size)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        subgraph: OntologySubgraph,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Returns:
            node_repr: [M, H_dec] — concept representations in decoder space
        """
        emb = subgraph.local_embeddings.to(device)        # [M, D]
        edge_index = subgraph.edge_index.to(device)       # [2, E]
        edge_type = subgraph.edge_type.to(device)         # [E]

        h = self.input_proj(emb)                          # [M, H_gnn]
        for layer in self.layers:
            h = layer(h, edge_index, edge_type)           # [M, H_gnn]
        return self.output_proj(h)                        # [M, H_dec]


class GraphAttentionBridge(nn.Module):
    """Cross-attention bridge: decoder hidden states attend to GNN node representations.

    Injects graph-aware concept knowledge into the frozen decoder at the final
    hidden layer. This is a RESIDUAL addition — zero-initialized so it starts as
    a no-op and grows only where it reduces task loss.

    At inference: node_repr is computed ONCE per sample and cached → zero extra
    backbone forward passes (efficiency constraint met).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

        # Zero-init output so the bridge starts as a no-op
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        decoder_hidden: torch.Tensor,   # [B, L, H]
        node_repr: torch.Tensor,        # [M, H]  (broadcast over batch)
        gate: float = 1.0,
    ) -> torch.Tensor:
        """Returns residual delta [B, L, H] to add to decoder_hidden."""
        B, L, H = decoder_hidden.shape
        M = node_repr.shape[0]

        # Expand node_repr to batch
        nodes = node_repr.unsqueeze(0).expand(B, M, H)   # [B, M, H]

        Q = self.q_proj(decoder_hidden)                   # [B, L, H]
        K = self.k_proj(nodes)                            # [B, M, H]
        V = self.v_proj(nodes)                            # [B, M, H]

        # Reshape for multi-head
        def _split(t, s):
            # t: [B, s, H] → [B, num_heads, s, head_dim]
            return t.view(B, s, self.num_heads, self.head_dim).transpose(1, 2)

        Q = _split(Q, L)
        K = _split(K, M)
        V = _split(V, M)

        attn = torch.matmul(Q, K.transpose(-1, -2)) * self.scale  # [B, h, L, M]
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)                               # [B, h, L, d]
        out = out.transpose(1, 2).contiguous().view(B, L, H)      # [B, L, H]
        delta = self.out_proj(out)
        delta = self.norm(delta)
        return gate * delta


class OntologyReasoningModule(nn.Module):
    """Full Component A: GNN + bridge, ready to plug into GroundedVLM_v2.

    Forward:
        1. Run GNNReasoner on the per-sample OntologySubgraph
        2. Use GraphAttentionBridge to compute residual on decoder_hidden
        3. Return the modified hidden states

    The subgraph is computed ONCE per sample by DynamicOntologyRetriever (Component B)
    and passed in — this module only does GNN + attention (no retrieval overhead).
    """

    def __init__(
        self,
        emb_dim: int,
        hidden_size: int,
        gnn_hidden: int = 256,
        n_gnn_layers: int = 2,
        n_attn_heads: int = 8,
        gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.gnn = GNNReasoner(emb_dim, hidden_size, gnn_hidden, n_gnn_layers)
        self.bridge = GraphAttentionBridge(hidden_size, n_attn_heads)
        self.gate = nn.Parameter(torch.tensor(gate_init))

    def forward(
        self,
        decoder_hidden: torch.Tensor,   # [B, L, H]
        subgraph: Optional[OntologySubgraph],
    ) -> torch.Tensor:
        """Returns updated decoder hidden [B, L, H]."""
        if subgraph is None or subgraph.local_embeddings.shape[0] == 0:
            return decoder_hidden
        try:
            device = decoder_hidden.device
            node_repr = self.gnn(subgraph, device)          # [M, H]
            gate_val = float(torch.sigmoid(self.gate).detach())
            delta = self.bridge(decoder_hidden, node_repr, gate=gate_val)
            return decoder_hidden + delta.to(decoder_hidden.dtype)
        except Exception as e:
            import warnings
            warnings.warn(f"[OntologyReasoningModule] skipped: {e}")
            return decoder_hidden
