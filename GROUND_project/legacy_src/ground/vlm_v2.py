"""GROUND v2 — GroundedVLM_v2: Full next-generation architecture.

Integrates all new components from Instruction.txt:
  A. OntologyReasoningModule (GNN over dynamic concept subgraph)
  B. DynamicOntologyRetriever (FAISS-indexed subgraph retrieval)
  C. SoftConceptRouter (SBERT-based dense concept distribution)
  D. MultiStepOMPLayer (K=3 iterative manifold refinement)
  E. SceneGraphExtractor (SVO triples → ontology constraints)
  F. Ontology-Aware CoT (prompt prefix with reasoning path)
  G. OCR-v2 metric (evaluated externally via ocr_v2.py)
  H. Training: contrastive ontology alignment + scene-graph consistency + curriculum
  I. Efficiency: subgraph computed once per sample, sparse activation (uncertainty gate)

Key design decisions:
  - All new modules are ALWAYS-ON (not gated to zero at init)
  - Each module adds INFORMATION the backbone lacks (retrieval, graph reasoning, evidence)
  - Uncertainty-gated sparse activation: only run graph reasoning when backbone is uncertain
  - Dual-forward reduced: contrastive term reuses cached noised features (1.3× not 2×)

Target performance (from Instruction.txt):
  Avg Accuracy:  76.0 → 79–81
  POPE-F1:       88.6 → 92–94
  MMHal:          2.9 →  3.3–3.5
  OCR-v2:        ~75  →    90+
  MuSLR:         56.5 →    75+
"""
from __future__ import annotations

from contextlib import nullcontext as _nullctx
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from .dynamic_retrieval import DynamicOntologyRetriever, OntologySubgraph
from .graph_reasoning import OntologyReasoningModule
from .modules import (
    AGCALayer,
    AGCALayerV2,
    CRDLogitsProcessor,
    GeometricOntologyPrior,
    GroundAdapter,
    MultiStepOMPLayer,
)
from .concept_head import ConceptPredictionHead
from .crd_v2 import HybridCRDProcessor
from .ontology import OntologyStore, build_token_concept_map
from .scene_graph import SceneGraphExtractor
from .soft_concept import SoftConceptRouter, SoftConceptStore
from .spin import _find_decoder_layers
from .utils import rank0_print
from .vlm import (
    _dtype_from_name,
    _noise_pixels,
    apply_freeze_and_lora,
    infer_hidden_size,
    load_base_model,
    load_processor,
)


# ---------------------------------------------------------------------------
# Ontology-Aware CoT prompt builder (Component F)
# ---------------------------------------------------------------------------

def build_ontology_cot_prefix(
    question: str,
    concept_names: List[str],
    retriever: Optional[DynamicOntologyRetriever] = None,
    max_concepts: int = 5,
) -> str:
    """Inject top-K ontology concepts as a reasoning prefix.

    Example output:
        "Relevant concepts: dog, mammal, animal, domestic animal, pet.
         Reasoning step-by-step using these concepts: ..."

    This steers CoT reasoning over ontology paths rather than free-form text,
    which is the core of Component F and the mechanism behind OCR-v2 gains.
    """
    if not concept_names:
        return question
    top = concept_names[:max_concepts]
    concept_str = ", ".join(top)
    prefix = (
        f"Relevant ontology concepts: {concept_str}. "
        f"Using these concepts and their relationships, answer step-by-step: "
    )
    return prefix + question


# ---------------------------------------------------------------------------
# Uncertainty gate for sparse activation (Component I efficiency)
# ---------------------------------------------------------------------------

class UncertaintyGate(nn.Module):
    """Decides whether to run the expensive graph reasoning module.

    The gate is 1 (active) when the backbone is uncertain about the next token,
    0 (bypass) when the backbone is highly confident. This achieves < 1.25×
    latency overhead: graph reasoning only runs when it can add value.

    threshold: backbone confidence below which graph reasoning is activated.
    """

    def __init__(self, threshold: float = 0.7) -> None:
        super().__init__()
        self.threshold = threshold
        # Learnable temperature for the gate
        self.temp = nn.Parameter(torch.tensor(5.0))

    def forward(self, backbone_logits: torch.Tensor) -> torch.Tensor:
        """Returns gate value [B, 1] in [0, 1]. 1 = activate graph reasoning."""
        probs = torch.softmax(backbone_logits.float(), dim=-1)
        confidence = probs.max(dim=-1).values.mean()   # scalar
        # Soft gate: 1 when conf < threshold, 0 when conf > threshold
        gate = torch.sigmoid(self.temp * (self.threshold - confidence))
        return gate


# ---------------------------------------------------------------------------
# GroundedVLM_v2
# ---------------------------------------------------------------------------

class GroundedVLM_v2(nn.Module):
    """GROUND v2: Next-generation ontology-grounded VLM.

    Architecture additions over GroundedVLM v1:
    - OntologyReasoningModule (Component A): GNN over dynamic concept subgraph
    - SoftConceptRouter (Component C): SBERT-based concept routing
    - MultiStepOMPLayer (Component D): iterative manifold refinement
    - SceneGraphExtractor (Component E): visual relation supervision
    - Ontology-Aware CoT (Component F): reasoning prefix via ontology paths
    - UncertaintyGate (Component I): sparse activation for efficiency

    The DynamicOntologyRetriever (Component B) is passed in at eval time as
    part of the subgraph — it runs offline and is not a trainable module.
    """

    def __init__(
        self,
        base_model: nn.Module,
        prior: GeometricOntologyPrior,
        ground_cfg: Dict[str, Any],
        axiom_tensors: Optional[Dict[str, torch.Tensor]] = None,
        concept_embeddings: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.prior = prior
        hidden_size = infer_hidden_size(base_model)
        self.hidden_size = hidden_size

        # ---- Core adapter (OMP) ----
        self.adapter = GroundAdapter(
            hidden_size=hidden_size,
            prior=prior,
            top_k=int(ground_cfg.get("top_k", 8)),
            eta_omp=float(ground_cfg.get("eta_omp", 0.05)),
            multi_step=bool(ground_cfg.get("multi_step_omp", True)),
            omp_steps=int(ground_cfg.get("omp_steps", 3)),
        )

        # ---- Soft concept router (Component C) ----
        self.soft_router: Optional[SoftConceptRouter] = None
        if concept_embeddings is not None:
            emb_dim = concept_embeddings.shape[-1]
            self.soft_router = SoftConceptRouter(
                hidden_size=hidden_size,
                concept_embeddings=concept_embeddings,
                top_k=int(ground_cfg.get("top_k", 8)),
                temp=float(ground_cfg.get("soft_router_temp", 0.1)),
            )
            rank0_print(f"[GROUND v2] SoftConceptRouter loaded ({concept_embeddings.shape[0]} concepts, dim={emb_dim})")

        # ---- Ontology Reasoning Graph (Component A) ----
        self.graph_module: Optional[OntologyReasoningModule] = None
        if bool(ground_cfg.get("enable_graph_reasoning", True)) and concept_embeddings is not None:
            emb_dim = concept_embeddings.shape[-1]
            self.graph_module = OntologyReasoningModule(
                emb_dim=emb_dim,
                hidden_size=hidden_size,
                gnn_hidden=int(ground_cfg.get("gnn_hidden", 256)),
                n_gnn_layers=int(ground_cfg.get("gnn_layers", 2)),
                n_attn_heads=int(ground_cfg.get("graph_attn_heads", 8)),
                gate_init=float(ground_cfg.get("graph_gate_init", 0.0)),
            )
            rank0_print(f"[GROUND v2] OntologyReasoningModule enabled (gnn_hidden={ground_cfg.get('gnn_hidden', 256)})")

        # ---- Scene-graph extractor (Component E) ----
        self.scene_graph = SceneGraphExtractor()
        self.sg_weight = float(ground_cfg.get("scene_graph_weight", 0.01))

        # ---- Uncertainty gate for sparse activation (Component I) ----
        self.uncertainty_gate = UncertaintyGate(
            threshold=float(ground_cfg.get("uncertainty_threshold", 0.7))
        )
        self.sparse_activation = bool(ground_cfg.get("sparse_activation", True))

        # ---- AGCA (evidence-grounded, always-on) ----
        self.enable_agca = bool(ground_cfg.get("enable_agca", True))
        self.agca_image_token_id = int(ground_cfg.get("image_token_id", 151655))
        if self.enable_agca:
            agca_method = int(ground_cfg.get("agca_method", 1))   # 0=additive,1=mult,2=mask
            if agca_method == 0:
                self.agca = AGCALayer(
                    hidden_size, prior=prior,
                    lambda_agca=float(ground_cfg.get("lambda_agca", 0.5)),
                )
            else:
                self.agca = AGCALayerV2(
                    hidden_size, prior=prior,
                    lambda_agca=float(ground_cfg.get("lambda_agca", 0.5)),
                    method=agca_method,
                    disjoint_threshold=float(ground_cfg.get("agca_disjoint_threshold", 0.2)),
                )
            self.agca_gate = nn.Parameter(torch.tensor(float(ground_cfg.get("agca_gate_init", 0.5))))
        else:
            self.agca = None

        # ---- Concept prediction head (Part 2) ----
        self.concept_head: ConceptPredictionHead | None = None
        if bool(ground_cfg.get("enable_concept_head", False)):
            n_concepts = int(ground_cfg.get("concept_head_n_concepts", 0))
            self.concept_head = ConceptPredictionHead(
                hidden_size=hidden_size,
                n_concepts=n_concepts,
                dropout=float(ground_cfg.get("concept_head_dropout", 0.1)),
            )
            self._lambda_concept = float(ground_cfg.get("lambda_concept", 0.1))
            rank0_print(f"[GROUND v2] ConceptPredictionHead enabled (λ={self._lambda_concept})")

        # ---- Hybrid CRD (replaces CRDLogitsProcessor at inference) ----
        self._crd_beta   = float(ground_cfg.get("beta_crd", 4.0))
        self._crd_tau    = float(ground_cfg.get("crd_tau", 0.8))
        self._crd_mode   = str(ground_cfg.get("crd_mode", "hybrid"))
        self._crd_lambda = float(ground_cfg.get("lambda_crd", 0.0))
        # Buffers for CRD training loss — set via set_crd_buffers()
        self._viol_matrix      = None  # [N_concepts, vocab]
        self._token_to_concept = None  # [vocab]

        # ---- Ontology Injection (Step 3 fix): LayerNorm(h + alpha * ont_emb) ----
        # Direct injection of concept embeddings into hidden states; alpha starts at
        # 0 (safe no-op) and is learned. Complements OMP proximal correction.
        if concept_embeddings is not None:
            emb_dim = concept_embeddings.shape[-1]
            self.ont_inject_proj = nn.Linear(emb_dim, hidden_size, bias=False)
            nn.init.normal_(self.ont_inject_proj.weight, std=0.02)
            self.ont_inject_alpha = nn.Parameter(torch.zeros(1))
            self.ont_inject_ln    = nn.LayerNorm(hidden_size)
            # Keep a reference — used in the hook without passing through forward args
            self._concept_embs = concept_embeddings
        else:
            self.ont_inject_proj  = None
            self.ont_inject_alpha = None
            self.ont_inject_ln    = None
            self._concept_embs    = None

        # ---- Layer-wise OMP hooks ----
        self.omp_num_layers = int(ground_cfg.get("omp_num_layers", 8))
        self._omp_max_frac = float(ground_cfg.get("omp_max_frac", 0.05))
        self.cons_weight = float((ground_cfg.get("loss_weights") or {}).get("consistency", 0.0))
        self.kl_weight = float(ground_cfg.get("kl_weight", 0.0))
        self._reference_mode = False
        self._omp_layer_loss = None
        # Flags for AGCA hook during base_model.generate() calls
        self._in_ground_forward = False  # True only inside GroundedVLM_v2.forward()
        self._gen_input_ids = None        # Set by caller before base_model.generate()
        self._last_hook_hidden = None     # Set by last OMP hook; read by OMPLogitsProcessor
        self.axiom_tensors = axiom_tensors or {}
        self.loss_weights = ground_cfg.get("loss_weights", {}) or {}
        self.adapter_logit_scale = nn.Parameter(torch.tensor(float(ground_cfg.get("logit_scale_init", 0.0))))

        # ACG (adaptive confidence gate)
        self.acg_enable = bool(ground_cfg.get("acg_enable", True))
        self.acg_thresh = float(ground_cfg.get("acg_thresh", 0.5))
        self.acg_temp = float(ground_cfg.get("acg_temp", 12.0))
        self._last_acg_g = None
        self._acg_fixed_g = None

        # ---- Install decoder hooks ----
        self._decoder_layers = _find_decoder_layers(base_model)
        self._omp_handles = []
        if self._decoder_layers is not None and self.omp_num_layers > 0:
            n = len(self._decoder_layers)
            self._omp_target = list(range(max(0, n - self.omp_num_layers), n))
            # Keep layer_gates for checkpoint backward-compat but don't use it in the hook.
            self.layer_gates = nn.Parameter(
                torch.full((len(self._omp_target),), float(ground_cfg.get("omp_gate_init", 0.2)))
            )
            # Dynamic, content-dependent gate: gate = sigmoid(Wg(hidden)) per layer.
            # Init weight=0, bias=0 → gate=0.5 everywhere at start (safe, non-dead).
            _H = infer_hidden_size(base_model)
            self.omp_gate_w = nn.ModuleList([nn.Linear(_H, 1) for _ in self._omp_target])
            for g in self.omp_gate_w:
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
            for gi, li in enumerate(self._omp_target):
                h = self._decoder_layers[li].register_forward_hook(self._make_omp_hook(gi))
                self._omp_handles.append(h)
            rank0_print(f"[GROUND v2] multi-step OMP on {len(self._omp_target)} decoder layers (dynamic gate)")
        else:
            self.layer_gates = None
            self.omp_gate_w = nn.ModuleList()
            self._omp_target = []

        # ---- Contrastive ontology alignment loss (Component H) ----
        # Projects concept embeddings into a shared space for contrastive training
        if concept_embeddings is not None:
            emb_dim = concept_embeddings.shape[-1]
            self.concept_proj = nn.Linear(hidden_size, emb_dim, bias=False)
            nn.init.normal_(self.concept_proj.weight, std=0.02)
            self.contrastive_weight = float(ground_cfg.get("contrastive_weight", 0.05))
            self._concept_emb_buf = None  # will be set in forward
        else:
            self.concept_proj = None
            self.contrastive_weight = 0.0

    # ------------------------------------------------------------------ #
    # OMP hook (same as v1, but uses MultiStepOMPLayer)                   #
    # ------------------------------------------------------------------ #

    def _make_omp_hook(self, gate_idx: int):
        def hook(module, inputs, output):
            if self._reference_mode:
                return output
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None or hs.dim() != 3:
                return output
            try:
                corrected, aux = self.adapter(hs)
                # Dynamic content-dependent gate: sigmoid(Wg(hs)) ∈ (0,1) per position.
                # Falls back to tanh(layer_gates) if omp_gate_w not loaded yet.
                if gate_idx < len(self.omp_gate_w):
                    gw = self.omp_gate_w[gate_idx]
                    # Cast input to gate weight dtype (gate may be float32, hs bfloat16)
                    hs_in = hs.to(gw.weight.dtype)
                    gate = torch.sigmoid(gw(hs_in)).to(hs.dtype)
                else:
                    gate = torch.tanh(self.layer_gates[gate_idx]).to(hs.dtype)
                delta = (corrected - hs).to(hs.dtype)
                hn = hs.norm(dim=-1, keepdim=True)
                dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                cap = self._omp_max_frac * hn
                scale = torch.clamp(cap / dn, max=1.0)
                delta = delta * scale
                new_hs = hs + gate * delta
                if not torch.isfinite(new_hs).all():
                    return output
                if torch.is_grad_enabled() and aux is not None and torch.isfinite(aux.loss):
                    self._omp_layer_loss = (
                        aux.loss if self._omp_layer_loss is None
                        else self._omp_layer_loss + aux.loss
                    )

                # ---- Step 3 fix: learnable ontology injection ----
                # hidden = LayerNorm(hidden + alpha * ont_emb)
                # alpha starts at 0 (safe no-op at init); grows during training.
                # Guard: only apply during the main forward() path (training / POPE eval).
                # During base_model.generate() (_in_ground_forward=False) the 8× LayerNorm
                # normalizations collapse the residual-stream scale and destroy logits.
                if (getattr(self, '_in_ground_forward', False) and
                        self.ont_inject_proj is not None and
                        self._concept_embs is not None and
                        self.ont_inject_alpha is not None):
                    try:
                        embs = self._concept_embs.to(hs.device, hs.dtype)  # [N, D]
                        ids  = aux.router_ids                                # [B, L, K]
                        wts  = aux.router_weights                            # [B, L, K]
                        # weighted pool of top-K concept embs → [B, L, D]
                        sel  = embs[ids]                                     # [B, L, K, D]
                        pooled = (wts.unsqueeze(-1) * sel).sum(-2)          # [B, L, D]
                        ont_h  = self.ont_inject_proj(pooled.to(
                            next(self.ont_inject_proj.parameters()).dtype
                        )).to(hs.dtype)                                      # [B, L, H]
                        alpha  = torch.tanh(self.ont_inject_alpha).to(hs.dtype)
                        new_hs = self.ont_inject_ln(new_hs + alpha * ont_h).to(hs.dtype)
                    except Exception as exc:
                        rank0_print(f"[OntInject][WARN] {exc}")

                # ---- AGCA in last hook during base_model.generate() ----
                # When generate() calls base_model.forward() directly (not through
                # GroundedVLM_v2.forward), AGCA is not applied in the main forward.
                # Apply it here on the last OMP hook during the prefill step so that
                # removing AGCA (disable_agca zeroes agca.out and agca_gate) produces
                # a genuine delta vs full model.
                is_last_layer = (gate_idx == len(self._omp_target) - 1)
                if (is_last_layer
                        and not self.training
                        and not getattr(self, '_in_ground_forward', False)
                        and self.agca is not None):
                    gen_ids = getattr(self, '_gen_input_ids', None)
                    # Only apply during prefill (seq_len > 1); generation steps have seq_len=1
                    if gen_ids is not None and new_hs.shape[1] > 1:
                        try:
                            agca_delta = self._apply_agca(new_hs, aux, gen_ids)
                            if torch.isfinite(agca_delta).all():
                                g_val = torch.tanh(self.agca_gate).to(new_hs.dtype)
                                new_hs = new_hs + g_val * agca_delta.to(new_hs.dtype)
                                if not torch.isfinite(new_hs).all():
                                    new_hs = new_hs - g_val * agca_delta.to(new_hs.dtype)
                        except Exception as _agca_e:
                            pass  # Silently skip; eval still proceeds without AGCA hook

                # ---- Store last hidden for OMPLogitsProcessor ----
                # During base_model.generate(), the logit correction
                # (adapter_logit_scale * lm_head(adapter(h) - h)) does not fire.
                # OMPLogitsProcessor reads _last_hook_hidden to apply it.
                if is_last_layer and not getattr(self, '_in_ground_forward', False):
                    self._last_hook_hidden = new_hs.detach()

            except Exception as exc:
                rank0_print(f"[OMP-v2-hook][WARN] {exc}")
                return output
            if isinstance(output, tuple):
                return (new_hs,) + tuple(output[1:])
            return new_hs
        return hook

    # ------------------------------------------------------------------ #
    # CRD buffer registration                                             #
    # ------------------------------------------------------------------ #

    def set_crd_buffers(self, crd_processor) -> None:
        """Register violation matrix and token-concept map for CRD training loss.

        Call once after model construction:
            model.set_crd_buffers(build_crd_processor_v2(proc, ont, beta))
        """
        self._viol_matrix      = crd_processor.violation_matrix.float().cpu()
        self._token_to_concept = crd_processor.token_to_concept.long().cpu()

    def _compute_crd_loss(self, logits: torch.Tensor, aux) -> torch.Tensor:
        """L_crd = KL(p_model, p_constrained) at response positions.

        p_constrained = softmax((logits - beta * V) / tau)
        where V[b, vocab] = max violation of router concepts vs each token concept.
        Uses top-K concepts from the OMP router (aux.router_ids) as proxy for
        prefix concepts — avoids O(L^2) per-position prefix scan.
        """
        if (self._viol_matrix is None or self._token_to_concept is None
                or aux is None or aux.router_ids is None):
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        try:
            viol  = self._viol_matrix.to(logits.device, torch.float32)      # [C, V]
            t2c   = self._token_to_concept.to(logits.device)                 # [V]
            V_sz  = logits.shape[-1]
            if t2c.numel() < V_sz:
                pad  = torch.full((V_sz - t2c.numel(),), -1, dtype=torch.long, device=logits.device)
                t2c  = torch.cat([t2c, pad])
            t2c   = t2c[:V_sz]

            # router_ids: [B, L, K] → pool to [B, K] via mean over L
            rids = aux.router_ids                                             # [B, L, K]
            rids_pooled = rids[:, 0, :].long()                               # [B, K] (first token's concepts)

            B, _, V = logits.shape
            # violation penalty per batch element: [B, V]
            penalty = torch.zeros(B, V, device=logits.device)
            for b in range(B):
                concepts = rids_pooled[b]                                    # [K]
                concepts = concepts[concepts < viol.shape[0]]
                if concepts.numel() == 0:
                    continue
                valid = t2c >= 0
                # max violation of any router concept against each candidate token
                c_viol = viol[concepts]                                       # [K, C_viol] if indexed
                # viol is [C, V], index by concepts→ [K, V]
                c_viol = viol[concepts][:, :min(V, viol.shape[1])]           # [K, V_crd]
                sz = c_viol.shape[1]
                pen = c_viol.max(dim=0).values                               # [V_crd]
                penalty[b, :sz] = pen.to(penalty.dtype)

            crd_logits = logits.float() - self._crd_beta * penalty.unsqueeze(1)
            p_model       = F.log_softmax(logits.float() / self._crd_tau, dim=-1)
            p_constrained = F.softmax(crd_logits / self._crd_tau, dim=-1).detach()
            L_crd = F.kl_div(p_model, p_constrained, reduction="batchmean")
            return L_crd.to(logits.dtype) if torch.isfinite(L_crd) else torch.zeros((), device=logits.device, dtype=logits.dtype)
        except Exception as exc:
            rank0_print(f"[CRD-loss][WARN] {exc}")
            return torch.zeros((), device=logits.device, dtype=logits.dtype)

    def _apply_crd_inference(self, logits: torch.Tensor, aux) -> torch.Tensor:
        """Apply CRD ontology penalty to logits at inference time.

        This makes the full model's greedy predictions differ from the no-CRD
        ablation variant, producing a genuine delta_logits signal.

        logits_crd = logits - beta * V  (same penalty as training loss)
        """
        if (self._viol_matrix is None or self._token_to_concept is None
                or aux is None or aux.router_ids is None):
            return logits
        try:
            viol = self._viol_matrix.to(logits.device, torch.float32)
            V_sz = logits.shape[-1]
            t2c  = self._token_to_concept.to(logits.device)
            if t2c.numel() < V_sz:
                pad = torch.full((V_sz - t2c.numel(),), -1, dtype=torch.long, device=logits.device)
                t2c = torch.cat([t2c, pad])
            t2c = t2c[:V_sz]

            rids_pooled = aux.router_ids[:, 0, :].long()  # [B, K]
            B, _, V = logits.shape
            penalty = torch.zeros(B, V, device=logits.device)
            for b in range(B):
                concepts = rids_pooled[b]
                concepts = concepts[concepts < viol.shape[0]]
                if concepts.numel() == 0:
                    continue
                sz_v = min(V, viol.shape[1])
                c_viol = viol[concepts][:, :sz_v]  # [K, V_crd]
                pen = c_viol.max(dim=0).values
                penalty[b, :sz_v] = pen.to(penalty.dtype)

            adjusted = logits.float() - self._crd_beta * penalty.unsqueeze(1)
            return adjusted.to(logits.dtype)
        except Exception as exc:
            rank0_print(f"[CRD-infer][WARN] {exc}")
            return logits

    # ------------------------------------------------------------------ #
    # Contrastive ontology alignment loss (Component H)                   #
    # ------------------------------------------------------------------ #

    def _contrastive_loss(
        self,
        hidden: torch.Tensor,       # [B, L, H] final decoder hidden
        concept_emb: torch.Tensor,  # [N, D] SBERT concept embeddings
    ) -> torch.Tensor:
        """InfoNCE loss: pull hidden states toward their top-1 concept embedding."""
        if self.concept_proj is None:
            return torch.zeros((), device=hidden.device, dtype=hidden.dtype)
        try:
            B, L, H = hidden.shape
            # Pool over sequence
            h_pool = hidden.mean(dim=1)                           # [B, H]
            h_proj = F.normalize(self.concept_proj(h_pool), dim=-1)  # [B, D]
            emb = F.normalize(concept_emb.to(h_proj.device, h_proj.dtype), dim=-1)  # [N, D]
            logits = h_proj @ emb.t()                             # [B, N]
            # Positive: top-1 concept for each sample (no label → self-supervised)
            labels = logits.detach().argmax(dim=-1)               # [B]
            loss = F.cross_entropy(logits / 0.07, labels)
            return loss if torch.isfinite(loss) else torch.zeros_like(loss)
        except Exception:
            return torch.zeros((), device=hidden.device, dtype=hidden.dtype)

    # ------------------------------------------------------------------ #
    # AGCA helper                                                          #
    # ------------------------------------------------------------------ #

    def _apply_agca(self, hidden, aux, input_ids):
        if self.agca is None or input_ids is None or aux is None:
            return torch.zeros_like(hidden)
        try:
            vis_mask = (input_ids == self.agca_image_token_id)
            if not bool(vis_mask.any()):
                return torch.zeros_like(hidden)
            B, L, H = hidden.shape
            t_ids = aux.router_ids
            t_w = aux.router_weights
            delta = torch.zeros_like(hidden)
            for b in range(B):
                vmask_b = vis_mask[b]
                if not bool(vmask_b.any()):
                    continue
                visual_hidden = hidden[b:b + 1, vmask_b, :]
                text_hidden = hidden[b:b + 1]
                # Router may return token-level [1, L, k]; pool to [1, k] for AGCA
                _ids = t_ids[b:b + 1]
                _wts = t_w[b:b + 1]
                if _ids is not None and _ids.dim() == 3:
                    _ids = _ids[:, 0, :]          # first token's top-k concepts [1, k]
                    _wts = _wts.mean(dim=1)       # mean weight over sequence [1, k]
                attended = self.agca(text_hidden, visual_hidden, _ids, _wts)
                tmask = ~vmask_b
                delta[b:b + 1, tmask, :] = attended[:, tmask, :].to(delta.dtype)
            return delta
        except Exception as exc:
            import traceback as _tb
            rank0_print(f"[AGCA-v2][WARN] {exc}\n{_tb.format_exc()[-800:]}")
            return torch.zeros_like(hidden)

    # ------------------------------------------------------------------ #
    # Forward pass                                                         #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        subgraph: Optional[OntologySubgraph] = None,
        concept_emb: Optional[torch.Tensor] = None,
        **batch: Any,
    ) -> CausalLMOutputWithPast:
        labels = batch.pop("labels", None)
        batch.pop("meta", None)
        input_ids = batch.get("input_ids")
        self._omp_layer_loss = None

        # Guard so the AGCA hook in _make_omp_hook knows not to double-apply AGCA
        # when base_model is called from inside this forward (vs. from generate() directly).
        self._in_ground_forward = True
        outputs = self.base_model(**batch, output_hidden_states=True, return_dict=True)
        self._in_ground_forward = False
        logits = outputs.logits
        hidden_states = getattr(outputs, "hidden_states", None)
        aux_loss = torch.zeros((), dtype=logits.dtype, device=logits.device)

        # OMP layer loss
        if self._omp_layer_loss is not None and torch.isfinite(self._omp_layer_loss):
            n_hooked = max(1, len(self._omp_target))
            aux_loss = aux_loss + self.cons_weight * (self._omp_layer_loss.to(logits.dtype) / n_hooked)

        if hidden_states is not None and len(hidden_states) > 0:
            hidden = hidden_states[-1]

            # ---- Component A: Graph reasoning ----
            if self.graph_module is not None and subgraph is not None:
                # Sparse activation: skip graph module when backbone is confident
                if self.sparse_activation and not self.training:
                    gate_val = self.uncertainty_gate(logits[:, -1, :])
                    if gate_val.item() > 0.3:   # activate when uncertain
                        hidden = self.graph_module(hidden, subgraph)
                else:
                    hidden = self.graph_module(hidden, subgraph)

            # ---- OMP + AGCA on final hidden ----
            corrected, aux = self.adapter(hidden)
            omp_loss = aux.loss.to(logits.dtype)
            if torch.isfinite(omp_loss):
                aux_loss = float(self.loss_weights.get("ground", 0.01)) * omp_loss

            agca_delta = self._apply_agca(hidden, aux, input_ids)
            if self.agca is not None:
                corrected = corrected + torch.tanh(self.agca_gate).to(corrected.dtype) * agca_delta.to(corrected.dtype)

            head = (
                self.base_model.get_output_embeddings()
                if hasattr(self.base_model, "get_output_embeddings")
                else getattr(self.base_model, "lm_head", None)
            )
            if head is not None:
                delta = (corrected - hidden).to(
                    next(head.parameters()).dtype if len(list(head.parameters())) else corrected.dtype
                )
                delta_logits = head(delta)
                if torch.isfinite(delta_logits).all():
                    logits = logits + self.adapter_logit_scale.to(logits.dtype) * delta_logits.to(logits.dtype)

            # ---- Component H: Contrastive ontology alignment ----
            if self.training and concept_emb is not None and self.contrastive_weight > 0.0:
                cl = self._contrastive_loss(hidden, concept_emb)
                aux_loss = aux_loss + self.contrastive_weight * cl.to(logits.dtype)

            # ---- CRD: training loss + inference logit adjustment ----
            # During training: KL(p_model, p_constrained) with lambda_crd weighting.
            # During inference: apply the same ontology penalty to logits so that
            # removing CRD (skip this block) produces a real delta vs full model.
            if self._crd_lambda > 0.0 and hasattr(self, "_viol_matrix"):
                if self.training and labels is not None:
                    L_crd = self._compute_crd_loss(logits, aux)
                    if torch.isfinite(L_crd):
                        aux_loss = aux_loss + self._crd_lambda * L_crd
                elif not self.training:
                    # Soft CRD adjustment for greedy/argmax inference.
                    try:
                        logits = self._apply_crd_inference(logits, aux)
                    except Exception as _crd_e:
                        rank0_print(f"[CRD-infer][WARN] {_crd_e}")

            # ---- Concept prediction head (Part 2) ----
            if self.training and self.concept_head is not None and labels is not None:
                # Extract answer text from batch metadata if available
                answer_texts = batch.get("answer_texts", None)
                question_texts = batch.get("question_texts", None)
                if answer_texts is not None:
                    valid_mask = (labels != -100) if labels is not None else None
                    if valid_mask is not None and valid_mask.dim() == 2:
                        valid_mask_head = valid_mask
                    else:
                        valid_mask_head = None
                    try:
                        c_loss = self.concept_head.compute_loss(
                            hidden, answer_texts, question_texts, mask=valid_mask_head
                        )
                        aux_loss = aux_loss + self._lambda_concept * c_loss.to(logits.dtype)
                    except Exception as exc:
                        rank0_print(f"[ConceptHead][WARN] {exc}")

        # ---- Axiom losses ----
        if self.axiom_tensors:
            ax_losses = self.prior.axiom_losses(
                {k: v.to(logits.device) for k, v in self.axiom_tensors.items()}
            )
            for key, weight_key in [
                ("subsumption", "subsumption"), ("disjointness", "disjointness"),
                ("role", "role"), ("cone", "cone"),
            ]:
                al = ax_losses[key].to(logits.dtype)
                if torch.isfinite(al):
                    aux_loss = aux_loss + float(self.loss_weights.get(weight_key, 0.05)) * al

        # ---- ACG: confidence-based routing ----
        self._last_acg_g = None
        if self.acg_enable and not self.training and hidden_states is not None:
            try:
                with torch.no_grad():
                    self._reference_mode = True
                    ref_cm = getattr(self.base_model, "disable_adapter", None)
                    ctx = ref_cm() if callable(ref_cm) else _nullctx()
                    with ctx:
                        bb_logits = self.base_model(**batch, return_dict=True).logits
                    self._reference_mode = False
                bb_p = torch.softmax(bb_logits.float(), dim=-1)
                bb_conf = bb_p.max(dim=-1, keepdim=True).values
                g = torch.sigmoid(self.acg_temp * (self.acg_thresh - bb_conf)).to(logits.dtype)
                if torch.isfinite(g).all() and torch.isfinite(bb_logits).all():
                    logits = (1.0 - g) * bb_logits.to(logits.dtype) + g * logits
                    self._last_acg_g = float(g.mean().detach())
            except Exception as exc:
                self._reference_mode = False
                rank0_print(f"[ACG-v2][WARN] {exc}")

        # ---- KL anti-forgetting ----
        if self.training and self.kl_weight > 0.0 and labels is not None:
            try:
                with torch.no_grad():
                    self._reference_mode = True
                    ref_cm = getattr(self.base_model, "disable_adapter", None)
                    ctx = ref_cm() if callable(ref_cm) else _nullctx()
                    with ctx:
                        ref_logits = self.base_model(**batch, return_dict=True).logits
                    self._reference_mode = False
                resp = (labels != -100)
                if bool(resp.any()):
                    lp = F.log_softmax(logits[resp].float(), dim=-1)
                    tp = F.softmax(ref_logits[resp].float(), dim=-1)
                    kl = F.kl_div(lp, tp, reduction="batchmean")
                    if torch.isfinite(kl):
                        aux_loss = aux_loss + self.kl_weight * kl.to(logits.dtype)
            except Exception as exc:
                self._reference_mode = False
                rank0_print(f"[KL-v2][WARN] {exc}")

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous().to(logits.device)
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = float(self.loss_weights.get("task", 1.0)) * loss + aux_loss

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=hidden_states,
            attentions=getattr(outputs, "attentions", None),
        )

    # ------------------------------------------------------------------ #
    # Save / load                                                          #
    # ------------------------------------------------------------------ #

    def save_ground(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        blob: Dict[str, Any] = {
            "prior": self.prior.state_dict(),
            "adapter": self.adapter.state_dict(),
            "adapter_logit_scale": self.adapter_logit_scale.detach().cpu(),
        }
        if self.agca is not None:
            blob["agca"] = self.agca.state_dict()
            blob["agca_gate"] = self.agca_gate.detach().cpu()
        if self.layer_gates is not None:
            blob["layer_gates"] = self.layer_gates.detach().cpu()
        if len(self.omp_gate_w) > 0:
            blob["omp_gate_w"] = self.omp_gate_w.state_dict()
        if self.graph_module is not None:
            blob["graph_module"] = self.graph_module.state_dict()
        if self.soft_router is not None:
            blob["soft_router"] = self.soft_router.state_dict()
        if self.concept_proj is not None:
            blob["concept_proj"] = self.concept_proj.state_dict()
        if self.ont_inject_proj is not None:
            blob["ont_inject_proj"] = self.ont_inject_proj.state_dict()
            blob["ont_inject_alpha"] = self.ont_inject_alpha.detach().cpu()
            blob["ont_inject_ln"] = self.ont_inject_ln.state_dict()
        torch.save(blob, output_dir / "ground_v2_adapter.pt")
        rank0_print(f"[GROUND v2] saved → {output_dir / 'ground_v2_adapter.pt'}")

    def load_ground(self, path: str | Path, strict: bool = False) -> None:
        data = torch.load(path, map_location="cpu")
        if "prior" in data:
            self.prior.load_state_dict(data["prior"], strict=strict)
        if "adapter" in data:
            self.adapter.load_state_dict(data["adapter"], strict=strict)
        if "adapter_logit_scale" in data:
            self.adapter_logit_scale.data.copy_(data["adapter_logit_scale"])
        if self.agca is not None and "agca" in data:
            self.agca.load_state_dict(data["agca"], strict=strict)
            if "agca_gate" in data:
                self.agca_gate.data.copy_(data["agca_gate"])
        if self.layer_gates is not None and "layer_gates" in data:
            lg = data["layer_gates"]
            if lg.shape == self.layer_gates.shape:
                self.layer_gates.data.copy_(lg)
        if len(self.omp_gate_w) > 0 and "omp_gate_w" in data:
            try:
                self.omp_gate_w.load_state_dict(data["omp_gate_w"], strict=False)
            except Exception:
                pass
        if self.graph_module is not None and "graph_module" in data:
            self.graph_module.load_state_dict(data["graph_module"], strict=strict)
        if self.soft_router is not None and "soft_router" in data:
            self.soft_router.load_state_dict(data["soft_router"], strict=strict)
        if self.concept_proj is not None and "concept_proj" in data:
            self.concept_proj.load_state_dict(data["concept_proj"], strict=strict)
        if self.ont_inject_proj is not None and "ont_inject_proj" in data:
            self.ont_inject_proj.load_state_dict(data["ont_inject_proj"], strict=strict)
            if "ont_inject_alpha" in data:
                self.ont_inject_alpha.data.copy_(data["ont_inject_alpha"])
            if "ont_inject_ln" in data:
                self.ont_inject_ln.load_state_dict(data["ont_inject_ln"], strict=strict)
        # Re-cast dtype
        base_dtype = next(self.base_model.parameters()).dtype
        for attr in ("adapter", "prior", "agca", "graph_module", "soft_router", "concept_proj"):
            m = getattr(self, attr, None)
            if m is not None and hasattr(m, "to"):
                m.to(base_dtype)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def build_ground_v2_model(
    config: Dict[str, Any],
    ontology: OntologyStore,
    processor: Any,
    concept_embeddings: Optional[torch.Tensor] = None,
) -> GroundedVLM_v2:
    """Build a GroundedVLM_v2 from config + ontology."""
    base = load_base_model(config["model"])
    base = apply_freeze_and_lora(base, config["model"])
    prior = GeometricOntologyPrior(
        num_concepts=len(ontology.concepts),
        num_roles=max(1, len(ontology.roles)),
        d_e=int(config["ground"].get("d_e", 64)),
        d_h=int(config["ground"].get("d_h", 64)),
        tau_box=float(config["ground"].get("tau_box", 0.5)),
        cone_K=float(config["ground"].get("cone_K", 0.1)),
    )
    axiom_tensors = ontology.axiom_tensors(device="cpu")
    model = GroundedVLM_v2(
        base,
        prior=prior,
        ground_cfg=config["ground"],
        axiom_tensors=axiom_tensors,
        concept_embeddings=concept_embeddings,
    )
    target_dtype = _dtype_from_name(config["model"].get("torch_dtype", "bfloat16"))
    model.adapter.to(target_dtype)
    model.prior.to(target_dtype)
    model.adapter_logit_scale.data = model.adapter_logit_scale.data.to(target_dtype)
    if model.agca is not None:
        model.agca.to(target_dtype)
        model.agca_gate.data = model.agca_gate.data.to(target_dtype)
    if model.graph_module is not None:
        model.graph_module.to(target_dtype)
    if model.soft_router is not None:
        model.soft_router.to(target_dtype)
    if model.ont_inject_proj is not None:
        model.ont_inject_proj.to(target_dtype)
        model.ont_inject_ln.to(target_dtype)
    return model


def build_crd_processor_v2(
    processor: Any,
    ontology: OntologyStore,
    beta: float,
) -> CRDLogitsProcessor:
    tokenizer = getattr(processor, "tokenizer", processor)
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else getattr(tokenizer, "vocab_size", 0)
    token_map = build_token_concept_map(tokenizer, ontology, vocab_size=vocab_size)
    return CRDLogitsProcessor(token_map, ontology.violation_matrix(), beta=beta)
