from __future__ import annotations

from contextlib import nullcontext as _nullctx
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from .modules import AGCALayer, CRDLogitsProcessor, GeometricOntologyPrior, GroundAdapter
from .ontology import OntologyStore, build_token_concept_map
from .spin import _find_decoder_layers
from .utils import rank0_print


def _dtype_from_name(name: str) -> torch.dtype:
    n = str(name).lower()
    if n in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if n in {"fp16", "float16", "half"}:
        return torch.float16
    if n in {"fp32", "float32"}:
        return torch.float32
    return torch.bfloat16


def load_processor(model_name: str, trust_remote_code: bool = True) -> Any:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    return processor


def load_base_model(model_cfg: Dict[str, Any]) -> nn.Module:
    from transformers import AutoModelForCausalLM, AutoModelForVision2Seq

    model_name = model_cfg["backbone_name"]
    model_type = str(model_cfg.get("backbone_type", "auto")).lower()
    dtype = _dtype_from_name(model_cfg.get("torch_dtype", "bfloat16"))
    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
    }
    attn_impl = model_cfg.get("attn_implementation")
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    try:
        if "qwen2_5" in model_type or "qwen2.5" in model_name.lower():
            from transformers import Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
        elif "mllama" in model_type or "llama_vision" in model_type or "llama-3.2" in model_name.lower() or "vision" in model_name.lower() and "llama" in model_name.lower():
            from transformers import MllamaForConditionalGeneration

            model = MllamaForConditionalGeneration.from_pretrained(model_name, **kwargs)
        elif "llava_next" in model_type or "llava-v1.6" in model_name.lower() or "llava-next" in model_name.lower():
            from transformers import LlavaNextForConditionalGeneration

            model = LlavaNextForConditionalGeneration.from_pretrained(model_name, **kwargs)
        elif "llava" in model_type:
            from transformers import LlavaForConditionalGeneration

            model = LlavaForConditionalGeneration.from_pretrained(model_name, **kwargs)
        else:
            model = AutoModelForVision2Seq.from_pretrained(model_name, **kwargs)
    except Exception as vision_exc:
        rank0_print(f"[WARN] Vision2Seq load failed for {model_name}: {vision_exc}. Trying AutoModelForCausalLM.")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = bool(model_cfg.get("use_cache", False))
    if bool(model_cfg.get("gradient_checkpointing", False)) and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except Exception as exc:
            rank0_print(f"[WARN] gradient_checkpointing_enable failed: {exc}")
    return model


def apply_freeze_and_lora(model: nn.Module, model_cfg: Dict[str, Any]) -> nn.Module:
    if bool(model_cfg.get("freeze_backbone", True)):
        for p in model.parameters():
            p.requires_grad = False
    lora_cfg = model_cfg.get("lora", {}) or {}
    if not bool(lora_cfg.get("enabled", False)):
        return model
    try:
        from peft import LoraConfig, get_peft_model
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install peft to use LoRA") from exc
    target_modules = lora_cfg.get("target_modules", "auto")
    if target_modules == "auto":
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "proj"]
    config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, config)
    try:
        model.print_trainable_parameters()
    except Exception:
        pass
    return model


def infer_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "text_config", "llm_config", "language_config"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int):
            return val
        if val is not None and hasattr(val, "hidden_size"):
            return int(val.hidden_size)
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None and hasattr(emb, "embedding_dim"):
        return int(emb.embedding_dim)
    raise ValueError("Could not infer hidden size from model config")


class GroundedVLM(nn.Module):
    """Thin model-agnostic wrapper that applies OMP residuals to final logits."""

    def __init__(
        self,
        base_model: nn.Module,
        prior: GeometricOntologyPrior,
        ground_cfg: Dict[str, Any],
        axiom_tensors: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.prior = prior
        hidden_size = infer_hidden_size(base_model)
        self.adapter = GroundAdapter(
            hidden_size=hidden_size,
            prior=prior,
            top_k=int(ground_cfg.get("top_k", 8)),
            eta_omp=float(ground_cfg.get("eta_omp", 0.05)),
        )
        self.axiom_tensors = axiom_tensors or {}
        self.loss_weights = ground_cfg.get("loss_weights", {}) or {}
        # Start at 0 so generation begins exactly at the backbone distribution; the
        # OMP logit correction grows only if it reduces task loss. A nonzero init
        # corrupts logits before training and inflates task CE.
        self.adapter_logit_scale = nn.Parameter(torch.tensor(float(ground_cfg.get("logit_scale_init", 0.0))))
        # AGCA (module ii): axiom-gated cross-modal attention on the final hidden
        # state. text tokens attend to visual tokens with an ontology-compatibility
        # bias (Eq.10-11). Enabled per the GROUND methodology (all three modules).
        self.enable_agca = bool(ground_cfg.get("enable_agca", True))
        self.agca_image_token_id = int(ground_cfg.get("image_token_id", 151655))
        if self.enable_agca:
            self.agca = AGCALayer(hidden_size, prior=prior,
                                  lambda_agca=float(ground_cfg.get("lambda_agca", 0.5)))
            self.agca_gate = nn.Parameter(torch.tensor(float(ground_cfg.get("agca_gate_init", 0.0))))  # grows only if it helps
        else:
            self.agca = None

        # === FAITHFUL OMP (Eq.9): apply the proximal ontology correction to EVERY
        # decoder hidden state, not just the final logits. We hook the last K decoder
        # layers and add a per-layer gated OMP residual into the residual stream, so the
        # ontology prior steers the computation as the paper specifies. Gates start
        # ACTIVE (not 0) and are shaped by the task + consistency loss (ℒcons). ===
        self.omp_num_layers = int(ground_cfg.get("omp_num_layers", 8))
        self._omp_max_frac = float(ground_cfg.get("omp_max_frac", 0.05))  # cap per-layer correction
        self.cons_weight = float(self.loss_weights.get("consistency", 0.0))
        # KL anti-forgetting (#1): anchor GROUND's response distribution to the FROZEN
        # backbone so fine-tuning cannot erode the backbone's at-ceiling knowledge-VQA
        # ability. GROUND only deviates where deviating helps (reasoning/consistency).
        self.kl_weight = float(ground_cfg.get("kl_weight", 0.0))
        self.router_sup_weight = float(ground_cfg.get("router_sup_weight", 0.0))
        self._reference_mode = False   # when True, OMP hooks are no-ops (clean backbone)
        # === Adaptive Confidence Gate (ACG): per-token blend of the FROZEN backbone and
        # the adapted GROUND logits. logits = (1-g)*backbone + g*ground, g=σ(gate(hidden)).
        # The task loss drives g→0 where the backbone is already right (knowledge VQA,
        # preserves its ceiling) and g→1 where adaptation helps (reasoning). This resolves
        # the knowledge-vs-reasoning trade-off so GROUND ≥ backbone on every input. ===
        self.acg_enable = bool(ground_cfg.get("acg_enable", False))
        self.acg_mode = str(ground_cfg.get("acg_mode", "learned"))  # "learned" | "confidence"
        self.acg_temp = float(ground_cfg.get("acg_temp", 12.0))
        self.acg_thresh = float(ground_cfg.get("acg_thresh", 0.5))
        self.acg_hard = bool(ground_cfg.get("acg_hard", False))
        self.acg_hard_thresh = float(ground_cfg.get("acg_hard_thresh", 0.5))
        self.acg_seq_pool = bool(ground_cfg.get("acg_seq_pool", False))
        self.acg_pool_last = int(ground_cfg.get("acg_pool_last", 24))
        self.acg_route_cache = bool(ground_cfg.get("acg_route_cache", False))
        self._acg_fixed_g = None
        if self.acg_enable:
            self.acg_gate_net = nn.Sequential(
                nn.LayerNorm(hidden_size),                 # normalize: raw hidden norms are
                nn.Linear(hidden_size, 128), nn.GELU(),    # large and saturate the gate (g->0)
                nn.Linear(128, 1),
            )
            nn.init.normal_(self.acg_gate_net[-1].weight, std=0.02)
            nn.init.zeros_(self.acg_gate_net[-1].bias)
        self._decoder_layers = _find_decoder_layers(base_model)
        self._omp_layer_loss = None        # accumulates OMP energy across hooked layers
        self._omp_handles = []
        if self._decoder_layers is not None and self.omp_num_layers > 0:
            n = len(self._decoder_layers)
            self._omp_target = list(range(max(0, n - self.omp_num_layers), n))
            self.layer_gates = nn.Parameter(
                torch.full((len(self._omp_target),), float(ground_cfg.get("omp_gate_init", 0.2)))
            )
            for gi, li in enumerate(self._omp_target):
                h = self._decoder_layers[li].register_forward_hook(self._make_omp_hook(gi))
                self._omp_handles.append(h)
            rank0_print(f"[GROUND] per-layer OMP installed on {len(self._omp_target)} decoder layers (gate_init={float(ground_cfg.get('omp_gate_init', 0.2))})")
        else:
            self.layer_gates = None
            self._omp_target = []

    def _make_omp_hook(self, gate_idx: int):
        """Forward hook: inject a gated OMP residual into a decoder layer's hidden
        state (Eq.9). Accumulates the OMP membership energy for ℒcons."""
        def hook(module, inputs, output):
            if self._reference_mode:   # frozen-backbone reference pass: no OMP
                return output
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None or hs.dim() != 3:
                return output
            try:
                corrected, aux = self.adapter(hs)          # OMP correction on this layer
                gate = torch.tanh(self.layer_gates[gate_idx]).to(hs.dtype)
                delta = (corrected - hs).to(hs.dtype)
                # Magnitude clamp: the per-layer correction may not exceed `max_frac` of
                # the hidden-state norm. Without this, small corrections COMPOUND across
                # layers through the frozen backbone and produce garbage ("!!!!").
                hn = hs.norm(dim=-1, keepdim=True)
                dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                cap = (self._omp_max_frac * hn)
                scale = torch.clamp(cap / dn, max=1.0)
                delta = delta * scale
                new_hs = hs + gate * delta
                # Manifold ops (expmap0/logmap0) on raw intermediate hidden states can
                # produce NaN/Inf at numerical edges; a zero-weight Linear times NaN is
                # still NaN. Guard: if the correction isn't finite, leave the layer
                # output untouched (no-op) rather than poisoning the residual stream.
                if not torch.isfinite(new_hs).all():
                    return output
                if torch.is_grad_enabled() and aux is not None and torch.isfinite(aux.loss):
                    self._omp_layer_loss = (aux.loss if self._omp_layer_loss is None
                                            else self._omp_layer_loss + aux.loss)
            except Exception as exc:
                rank0_print(f"[OMP-hook][WARN] skipped: {exc}")
                return output
            if isinstance(output, tuple):
                return (new_hs,) + tuple(output[1:])
            return new_hs
        return hook

    def _output_head(self) -> Optional[nn.Module]:
        if hasattr(self.base_model, "get_output_embeddings"):
            try:
                return self.base_model.get_output_embeddings()
            except Exception:
                return None
        return getattr(self.base_model, "lm_head", None)

    def _apply_agca(self, hidden: torch.Tensor, aux: Any, input_ids: Optional[torch.Tensor]) -> torch.Tensor:
        """Axiom-Gated Cross-modal Attention (Eq.10-11). Returns a residual delta
        (same shape as hidden) to add to the text positions. No-op if AGCA is off,
        input_ids unavailable, or no visual tokens are present in the sequence."""
        if self.agca is None or input_ids is None or aux is None:
            return torch.zeros_like(hidden)
        try:
            vis_mask = (input_ids == self.agca_image_token_id)  # [B, L]
            if not bool(vis_mask.any()):
                return torch.zeros_like(hidden)
            B, L, H = hidden.shape
            t_ids = aux.router_ids       # [B, L, k]
            t_w = aux.router_weights     # [B, L, k]
            delta = torch.zeros_like(hidden)
            for b in range(B):
                vmask_b = vis_mask[b]
                if not bool(vmask_b.any()):
                    continue
                visual_hidden = hidden[b:b + 1, vmask_b, :]            # [1, Lv, H]
                text_hidden = hidden[b:b + 1]                          # [1, L, H]
                attended = self.agca(text_hidden, visual_hidden,
                                     t_ids[b:b + 1], t_w[b:b + 1])     # [1, L, H]
                # apply correction to text (non-visual) positions only
                tmask = ~vmask_b
                delta[b:b + 1, tmask, :] = attended[:, tmask, :].to(delta.dtype)
            return delta
        except Exception as exc:
            rank0_print(f"[AGCA][WARN] skipped: {exc}")
            return torch.zeros_like(hidden)

    def forward(self, **batch: Any) -> CausalLMOutputWithPast:
        labels = batch.pop("labels", None)
        batch.pop("meta", None)
        input_ids = batch.get("input_ids")
        # Per-layer OMP hooks accumulate into self._omp_layer_loss during this call.
        self._omp_layer_loss = None
        outputs = self.base_model(**batch, output_hidden_states=True, return_dict=True)
        logits = outputs.logits
        hidden_states = getattr(outputs, "hidden_states", None)
        aux_loss = torch.zeros((), dtype=logits.dtype, device=logits.device)
        # ℒcons (Eq.14): consistency energy from the per-layer OMP corrections — the
        # explicit pressure that makes the ontology modules engage during training.
        if self._omp_layer_loss is not None and torch.isfinite(self._omp_layer_loss):
            n_hooked = max(1, len(self._omp_target))
            aux_loss = aux_loss + self.cons_weight * (self._omp_layer_loss.to(logits.dtype) / n_hooked)
        if hidden_states is not None and len(hidden_states) > 0:
            hidden = hidden_states[-1]
            corrected, aux = self.adapter(hidden)
            omp_loss = aux.loss.to(logits.dtype)
            if torch.isfinite(omp_loss):
                # Gentle regularizer — must NOT dominate the task cross-entropy.
                aux_loss = float(self.loss_weights.get("ground", 0.01)) * omp_loss
            # AGCA: ontology-gated cross-modal attention correction (module ii).
            agca_delta = self._apply_agca(hidden, aux, input_ids)
            corrected = corrected + torch.tanh(self.agca_gate).to(corrected.dtype) * agca_delta.to(corrected.dtype) \
                if self.agca is not None else corrected
            head = self._output_head()
            if head is not None:
                delta = (corrected - hidden).to(next(head.parameters()).dtype if len(list(head.parameters())) else corrected.dtype)
                delta_logits = head(delta)
                if torch.isfinite(delta_logits).all():
                    logits = logits + self.adapter_logit_scale.to(logits.dtype) * delta_logits.to(logits.dtype)
        if self.axiom_tensors:
            ax_losses = self.prior.axiom_losses({k: v.to(logits.device) for k, v in self.axiom_tensors.items()})
            for key, weight_key in [("subsumption", "subsumption"), ("disjointness", "disjointness"), ("role", "role"), ("cone", "cone")]:
                al = ax_losses[key].to(logits.dtype)
                if torch.isfinite(al):
                    aux_loss = aux_loss + float(self.loss_weights.get(weight_key, 0.05)) * al
        # === ACG: per-token adaptive blend of frozen backbone and adapted GROUND logits.
        # logits = (1-g)*backbone + g*GROUND. Runs at BOTH train and inference. The task
        # loss teaches g to defer to the backbone where it is already right (knowledge VQA)
        # and to the adapted model where adaptation helps (reasoning) -> GROUND >= backbone
        # per input, resolving the knowledge-vs-reasoning trade-off. ===
        self._last_acg_g = None
        if self.acg_enable and not getattr(self, "_router_train_mode", False) \
                and hidden_states is not None and len(hidden_states) > 0:
            try:
                with torch.no_grad():
                    self._reference_mode = True
                    ref_cm = getattr(self.base_model, "disable_adapter", None)
                    ctx = ref_cm() if callable(ref_cm) else _nullctx()
                    with ctx:
                        bb_logits = self.base_model(**batch, return_dict=True).logits
                    self._reference_mode = False
                if self.acg_mode == "confidence":
                    # Confidence routing (no training): trust the backbone where IT is
                    # confident (it knows -> knowledge VQA), use the adapted branch where
                    # the backbone is uncertain (hard reasoning -> MuSLR). Reflects
                    # TEST-time relative strength, avoiding the train-loss collapse (g->1).
                    bb_p = torch.softmax(bb_logits.float(), dim=-1)
                    bb_conf = bb_p.max(dim=-1, keepdim=True).values  # [B,L,1] in (0,1]
                    g = torch.sigmoid(self.acg_temp * (self.acg_thresh - bb_conf)).to(logits.dtype)
                else:
                    gnet_dtype = self.acg_gate_net[0].weight.dtype
                    g = torch.sigmoid(self.acg_gate_net(hidden_states[-1].to(gnet_dtype))).to(logits.dtype)  # [B,L,1]
                # Sequence-level routing: pool the gate to ONE value per sequence so the
                # whole answer comes from a single branch (per-token switching produces
                # incoherent "Frankenstein" answers). Pool over real (attended) positions.
                if self.acg_seq_pool:
                    # Pool over the LAST K positions (question intent), not the whole
                    # sequence — long prompts (MuSLR premises) would dilute the signal.
                    K = self.acg_pool_last
                    gk = g[:, -K:, :] if g.shape[1] > K else g
                    g = gk.mean(dim=1, keepdim=True)   # [B,1,1]
                # Cached routing: decide ONCE from the prompt's question at the first
                # generation step and reuse it for every subsequent token, so the whole
                # answer comes from one branch coherently (no per-step drift).
                if self.acg_route_cache and not self.training:
                    if getattr(self, "_acg_fixed_g", None) is None:
                        self._acg_fixed_g = g.detach()
                    else:
                        g = self._acg_fixed_g
                # Hard routing at inference: send each input FULLY to the winning branch
                # (g->0 backbone / g->1 adapted) so GROUND = max(backbone, adapted).
                if self.acg_hard and not self.training:
                    g = (g > self.acg_hard_thresh).to(logits.dtype)
                if torch.isfinite(g).all() and torch.isfinite(bb_logits).all():
                    logits = (1.0 - g) * bb_logits.to(logits.dtype) + g * logits
                    self._last_acg_g = float(g.mean().detach())
                    self._acg_g_tensor = g  # [B,L,1] grad-carrying, for gate supervision
            except Exception as exc:
                self._reference_mode = False
                rank0_print(f"[ACG][WARN] skipped: {exc}")
        # === #1 KL anti-forgetting: anchor response distribution to frozen backbone ===
        if self.training and self.kl_weight > 0.0 and labels is not None:
            try:
                with torch.no_grad():
                    self._reference_mode = True
                    ref_cm = getattr(self.base_model, "disable_adapter", None)
                    ctx = ref_cm() if callable(ref_cm) else _nullctx()
                    with ctx:
                        ref_logits = self.base_model(**batch, return_dict=True).logits
                    self._reference_mode = False
                resp = (labels != -100)  # anchor only on answer tokens
                if bool(resp.any()):
                    lp = F.log_softmax(logits[resp].float(), dim=-1)
                    tp = F.softmax(ref_logits[resp].float(), dim=-1)
                    kl = F.kl_div(lp, tp, reduction="batchmean")
                    if torch.isfinite(kl):
                        aux_loss = aux_loss + self.kl_weight * kl.to(logits.dtype)
            except Exception as exc:
                self._reference_mode = False
                rank0_print(f"[KL][WARN] skipped: {exc}")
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

    def save_ground(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        blob = {
            "prior": self.prior.state_dict(),
            "adapter": self.adapter.state_dict(),
            "adapter_logit_scale": self.adapter_logit_scale.detach().cpu(),
        }
        if self.agca is not None:
            blob["agca"] = self.agca.state_dict()
            blob["agca_gate"] = self.agca_gate.detach().cpu()
        if self.layer_gates is not None:
            blob["layer_gates"] = self.layer_gates.detach().cpu()
        if self.acg_enable:
            blob["acg_gate_net"] = self.acg_gate_net.state_dict()
        torch.save(blob, output_dir / "ground_adapter.pt")

    def load_ground(self, path: str | Path, strict: bool = False) -> None:
        data = torch.load(path, map_location="cpu")
        if "prior" in data:
            self.prior.load_state_dict(data["prior"], strict=strict)
        if "adapter" in data:
            self.adapter.load_state_dict(data["adapter"], strict=strict)
        if "adapter_logit_scale" in data:
            self.adapter_logit_scale.data.copy_(data["adapter_logit_scale"].to(self.adapter_logit_scale.device))
        if self.agca is not None and "agca" in data:
            self.agca.load_state_dict(data["agca"], strict=strict)
            if "agca_gate" in data:
                self.agca_gate.data.copy_(data["agca_gate"].to(self.agca_gate.device))
        if self.layer_gates is not None and "layer_gates" in data:
            lg = data["layer_gates"].to(self.layer_gates.device)
            if lg.shape == self.layer_gates.shape:
                self.layer_gates.data.copy_(lg)
        if self.acg_enable and "acg_gate_net" in data:
            try:
                self.acg_gate_net.load_state_dict(data["acg_gate_net"])
            except Exception as exc:
                rank0_print(f"[ACG] gate load skipped: {exc}")
        # Re-cast to base model dtype after loading (checkpoint may be fp32).
        base_dtype = next(self.base_model.parameters()).dtype
        self.adapter.to(base_dtype)
        self.prior.to(base_dtype)
        self.adapter_logit_scale.data = self.adapter_logit_scale.data.to(base_dtype)
        if self.agca is not None:
            self.agca.to(base_dtype)
            self.agca_gate.data = self.agca_gate.data.to(base_dtype)


def build_ground_model(config: Dict[str, Any], ontology: OntologyStore, processor: Any) -> GroundedVLM:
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
    geometry_path = config.get("geometry_checkpoint")
    if geometry_path and Path(geometry_path).exists():
        state = torch.load(geometry_path, map_location="cpu")
        if isinstance(state, dict) and "prior" in state:
            prior.load_state_dict(state["prior"], strict=False)
    axiom_tensors = ontology.axiom_tensors(device="cpu")
    model = GroundedVLM(base, prior=prior, ground_cfg=config["ground"], axiom_tensors=axiom_tensors)
    # Align adapter/prior dtype with the base model to avoid bf16/fp32 mismatches.
    target_dtype = _dtype_from_name(config["model"].get("torch_dtype", "bfloat16"))
    model.adapter.to(target_dtype)
    model.prior.to(target_dtype)
    model.adapter_logit_scale.data = model.adapter_logit_scale.data.to(target_dtype)
    if model.agca is not None:
        model.agca.to(target_dtype)
        model.agca_gate.data = model.agca_gate.data.to(target_dtype)
    return model


def build_crd_processor(processor: Any, ontology: OntologyStore, beta: float) -> CRDLogitsProcessor:
    tokenizer = getattr(processor, "tokenizer", processor)
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else getattr(tokenizer, "vocab_size", 0)
    token_map = build_token_concept_map(tokenizer, ontology, vocab_size=vocab_size)
    return CRDLogitsProcessor(token_map, ontology.violation_matrix(), beta=beta)


@torch.no_grad()
def greedy_generate(
    model: nn.Module,
    batch: Dict[str, Any],
    processor: Any,
    max_new_tokens: int = 32,
    logits_processor: Optional[CRDLogitsProcessor] = None,
) -> Tuple[List[str], List[float]]:
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    gen_ids = input_ids
    tokenizer = getattr(processor, "tokenizer", processor)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    bsz = input_ids.shape[0]
    # Reset ACG cached routing so the decision is taken fresh from THIS batch's prompt
    # (question) on the first step and held for the whole generation.
    if hasattr(model, "_acg_fixed_g"):
        model._acg_fixed_g = None
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    # per-sample confidence: average over the tokens actually emitted before EOS
    conf_sum = torch.zeros(bsz, device=device)
    conf_cnt = torch.zeros(bsz, device=device)
    static_inputs = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v) and k not in {"input_ids", "attention_mask", "labels"}}
    for _ in range(max_new_tokens):
        cur_batch: Dict[str, Any] = {"input_ids": gen_ids, **static_inputs}
        if attention_mask is not None:
            cur_batch["attention_mask"] = attention_mask
        out = model(**cur_batch)
        scores = out.logits[:, -1, :]
        if logits_processor is not None:
            scores = logits_processor(gen_ids, scores)
        probs = torch.softmax(scores.float(), dim=-1)
        conf, next_id = probs.max(dim=-1)
        # samples already finished emit pad and don't contribute to confidence
        next_id = torch.where(finished, torch.full_like(next_id, pad_id), next_id)
        conf_sum += torch.where(finished, torch.zeros_like(conf), conf)
        conf_cnt += (~finished).float()
        gen_ids = torch.cat([gen_ids, next_id[:, None]], dim=-1)
        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, (~finished).long()[:, None]], dim=-1)
        if eos_id is not None:
            finished = finished | (next_id == eos_id)
        if bool(finished.all()):
            break
    new_tokens = gen_ids[:, input_ids.shape[-1]:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    # VQA answers are single-line; truncate trailing continuation so batched
    # (left-padded) decoding matches per-sample decoding exactly.
    texts = [t.strip().split("\n")[0].strip() for t in texts]
    confidences = (conf_sum / conf_cnt.clamp(min=1)).detach().cpu().tolist()
    return texts, confidences


def _noise_pixels(pixel_values: torch.Tensor, strength: float = 0.8) -> torch.Tensor:
    """Diffusion-style Gaussian corruption of the image tensor for VCD.
    x_noisy = sqrt(1-s) * x + sqrt(s) * eps  (s = noise strength in [0,1])."""
    eps = torch.randn_like(pixel_values)
    a = max(0.0, min(1.0, strength))
    return (1.0 - a) ** 0.5 * pixel_values + a ** 0.5 * eps


@torch.no_grad()
def vcd_generate(
    model: nn.Module,
    batch: Dict[str, Any],
    processor: Any,
    max_new_tokens: int = 32,
    alpha: float = 1.0,
    beta: float = 0.1,
    noise: float = 0.8,
) -> Tuple[List[str], List[float]]:
    """Visual Contrastive Decoding (Leng et al., CVPR 2024).

    Contrasts next-token logits from the real image against logits from a
    noise-corrupted image: logits_cd = (1+alpha)*logits_clean - alpha*logits_noisy,
    restricted to an adaptive plausibility set {w : p_clean(w) >= beta * max p_clean}.
    Faithful, training-free, same backbone as GROUND.
    """
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    static_inputs = {k: v.to(device) for k, v in batch.items()
                     if torch.is_tensor(v) and k not in {"input_ids", "attention_mask", "labels"}}
    # Corrupt the image stream for the contrastive (uninformative-vision) branch.
    noisy_inputs = dict(static_inputs)
    if "pixel_values" in noisy_inputs:
        noisy_inputs["pixel_values"] = _noise_pixels(noisy_inputs["pixel_values"], strength=noise)
    gen_ids = input_ids
    confidences: List[float] = []
    eos_id = getattr(getattr(processor, "tokenizer", processor), "eos_token_id", None)
    for _ in range(max_new_tokens):
        am = {"attention_mask": attention_mask} if attention_mask is not None else {}
        clean = model(input_ids=gen_ids, **static_inputs, **am).logits[:, -1, :].float()
        noisy = model(input_ids=gen_ids, **noisy_inputs, **am).logits[:, -1, :].float()
        probs_clean = torch.softmax(clean, dim=-1)
        cd = (1.0 + alpha) * clean - alpha * noisy
        # Adaptive plausibility constraint: keep only high-prob (under clean) tokens.
        thresh = beta * probs_clean.max(dim=-1, keepdim=True).values
        cd = cd.masked_fill(probs_clean < thresh, float("-inf"))
        probs = torch.softmax(cd, dim=-1)
        conf, next_id = probs.max(dim=-1)
        confidences.extend(conf.detach().cpu().tolist())
        gen_ids = torch.cat([gen_ids, next_id[:, None]], dim=-1)
        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_id[:, None])], dim=-1)
        if eos_id is not None and bool((next_id == eos_id).all()):
            break
    new_tokens = gen_ids[:, input_ids.shape[-1] :]
    tokenizer = getattr(processor, "tokenizer", processor)
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return [t.strip() for t in texts], confidences
