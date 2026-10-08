"""GROUND-v2 model assembly on a frozen backbone (Qwen2.5-VL first).

Wiring (METHODOLOGY v2.0.2):
  - OMP: forward hooks on the last `n_omp_layers` decoder layers (Eq. 9-12).
  - AGCA: additive bias on attention scores of `agca_layers`, injected through
    the layer's additive attention mask (text-query → visual-key entries only)
    — no attention-internals surgery, works with SDPA.
  - CRD: BucketedCRD logits processor at decode; prefix concepts fed from the
    OMP router (top-1 per step). No extra forward pass.
  - LoRA r=64 on q,k,v,o,gate,up,down (CLAUDE.md §3).

The assembly keeps handles to everything for ablation switches:
  cfg.use_omp / cfg.use_agca / cfg.use_crd / cfg.use_lora,
  shuffled/random-ontology controls swap the manifold's concept indexing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import os

import torch
import torch.nn as nn

from transformers import LogitsProcessor

from ..geometry.manifold import ProductManifoldOntology
from ..modules.agca import AGCA, ConceptSignatures


class AssertConfirm(LogitsProcessor):
    """v3.5.1 (METHODOLOGY 3.5.1): one-step-deferred assertion confirmation.

    At decode step t the deepest OMP layer leaves (cid, routed, x̃) in
    gm._ctx["pending_assert"]. This processor runs at step t+1, when
    input_ids[0, -1] is the token the model emitted at t. The concept is
    asserted — pushed to the CRD prefix (Eq. 16), opened as the entity-scope
    mention, and paired for the certificate (Eq. 19) — only if that token
    begins the concept's name. Scores are returned unchanged.
    """

    def __init__(self, gm):
        self.gm = gm
        self.pending: list = []      # [cid, remaining name tokens, x]

    def __call__(self, input_ids, scores):
        gm = self.gm
        if input_ids.shape[-1] > 0 and self.pending:
            # v3.5.3: advance every open assertion by the token just emitted;
            # a concept is asserted only when its ENTIRE name has been
            # emitted (first-token matching let " and"→"andes", " in"→"in
            # time" assert on every conjunction/preposition).
            tok = int(input_ids[0, -1])
            keep = []
            for cid, rem, x in self.pending:
                if rem and rem[0] == tok:
                    rem = rem[1:]
                    if rem:
                        keep.append((cid, rem, x))
                        continue
                    if gm.crd is not None:
                        gm._push_prefix_concept(cid)
                        gm.crd.note_routed(cid, True)
                    if x is not None:
                        # v4.0: carry the entity-level visual evidence of the
                        # assertion (None without an ABox) — the certificate's
                        # second condition (METHODOLOGY §7, ADR-005 §3)
                        ab = gm._ctx.get("abox"); ev = None
                        if ab is not None and ab.evidence is not None:
                            ev = ab.e_hat(cid, 0.0)
                            crd = gm.crd; cur = getattr(crd, "_cur_concept", None)
                            if cur is not None and cur >= 0 and ab.entities:
                                k = max(ab.entities, key=lambda e: ab.entity_evidence(cur, e.id)).id
                                ev = max(ev, ab.entity_evidence(cid, k))
                                # v4.2.6 (Eq. 7, S_t): a completed, entity-linked positive assertion C(e_k)
                                # enters the entity's assertion history, read by later conflict queries
                                ab.asserted.setdefault(k, set()).add(int(cid))
                        # E32: the entity scope (CRD mention id) the assertion belongs to, so the
                        # certificate evaluator can check ACCUMULATED assertions per entity symbolically
                        mid = getattr(gm.crd, "mention_id", None) if gm.crd is not None else None
                        gm._ctx.setdefault("cert_pairs", []).append((x, cid, ev, mid))
                # mismatch (or completed) → drop
            self.pending = keep
        pa = gm._ctx.pop("pending_assert", None)
        if pa is not None:
            cid, routed, x = pa
            if routed and gm._name_toks is not None \
                    and 0 <= cid < len(gm._name_toks) \
                    and gm.tbox.concepts[cid] not in MENTION_STOPLIST:   # 3.5.2
                self.pending.append((cid, list(gm._name_toks[cid]), x))
        return scores
from ..modules.crd import BucketedCRD, TokenConceptBuckets
from ..modules.omp import OMP, AxiomIndex
from ..modules.router import MENTION_STOPLIST
from ..ontology.store import TBox

QWEN_IMAGE_TOKEN_ID = 151655


def infer_visual_grid(thw, n_vis: int):
    """(gh, gw) of the visual-token grid: Qwen2.5-VL from image_grid_thw
    (2×2 spatial merge); otherwise a square grid from the token count
    (LLaVA-1.5: 576 → 24×24). None if the count is not a square ≥ 16."""
    if thw is not None:
        return int(thw[1]) // 2, int(thw[2]) // 2
    r = int(round(n_vis ** 0.5))
    if r * r != n_vis or r < 4:
        return None
    return r, r


def image_token_id_of(backbone) -> int:
    """The id marking visual positions in input_ids, read from the model's
    own config (Qwen: image_token_id; LLaVA-family: image_token_index)."""
    for attr in ("image_token_id", "image_token_index"):
        v = getattr(backbone.config, attr, None)
        if v is not None:
            return int(v)
    return QWEN_IMAGE_TOKEN_ID


@dataclass
class GroundConfig:
    use_omp: bool = True
    use_agca: bool = True
    use_crd: bool = True
    use_lora: bool = True
    n_omp_layers: int = 8
    agca_layers: tuple = (10, 14, 18)
    top_k: int = 8
    top_m: int = 4
    sig_rank: int = 64
    lam: float = 0.5
    beta0: float = 4.0
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    ontology_mode: str = "real"      # real | shuffled | random (E07 controls)
    shuffle_seed: int = 0
    geometry_baked: bool = False     # loader: the geometry permutation is already in the saved manifold
    caoc: bool = False               # v3.0/v3.1 selective ontological correction
    caoc_mode: str = "conf"          # conf (v3.0) | margin | entropy (v3.1 SOC)
    soc_kappa_init: float = 1.0      # v3.1 initial decisiveness sharpness
    anchor_router: bool = False      # v3.3 LAR: LM-head-anchored abstaining router
    router_rank: int = 64            # v3.3 low-rank delta on the anchor
    crd_scope: str = "scene"         # v3.4: scene (legacy) | entity (same-individual)
    # v3.6: visual-evidence assertion brake (Eq. 20–21); inference-only
    use_evidence: bool = False
    evidence_layers: tuple = (24, 27)
    evidence_tau: float = 0.0        # z-units of Eq. (20); set from the dev sweep
    evidence_gamma: float = 0.0      # logit penalty per unit evidence deficit
    evidence_topk: int = 20
    steer: str = "writeback"         # v4.0 POES: writeback (v2/v3) | pullback
    poes_train_off: bool = False     # E4 (2026-10-07): train P without the POES step (pullback steer only)
    # v4.0 image ABox + S-CRD (ADR-005 §1, §3); region_router = path to
    # region_router.pt (dev-selected layer inside); all thresholds from DEV
    use_abox: bool = False
    region_router: str = ""
    abox_tau_e: float = 0.5
    scrd_tau: float = 0.5            # Eq. 24 visual deficit threshold (entity posterior)
    scrd_gamma_v: float = 0.0        # Eq. 24 visual penalty weight
    scrd_gamma_o: float = 0.0        # Eq. 24 ontology (disjointness) penalty weight
    claim_alpha: float = 0.0         # Eq. 23 yes/no shift strength (0 = off)
    claim_lambda: float = 1.0        # Eq. 22
    claim_s0: float = 0.5            # Eq. 23 decision point
    claim_dead: float = 0.0          # v4.1.5 dead zone |s − s₀| < δ → LM answers alone
    claim_fusion: tuple = ()         # v4.1.7 (a, b, c): P(yes)=σ(a·m + b·ê + c); empty = off
    claim_fusion_abn: tuple = ()     # v4.2.4 abnormality claims (a, b, c); empty = off
    claim_mode: str = "image"        # E33: "image" (Eq. 47, deployed) | "entity" (entity-coherent score)


class GroundQwen(nn.Module):
    """Wraps a loaded Qwen2.5-VL model with GROUND modules."""

    def __init__(self, backbone, tokenizer, tbox: TBox,
                 manifold: ProductManifoldOntology, cfg: GroundConfig):
        super().__init__()
        self.backbone = backbone
        self.tok = tokenizer
        self.cfg = cfg
        self.tbox = tbox
        self.manifold = manifold
        self.image_token_id = image_token_id_of(backbone)
        self._apply_ontology_mode()

        hidden = getattr(backbone.config, "hidden_size", None) or \
            backbone.config.text_config.hidden_size
        tbox = self.tbox                      # (possibly relabelled by the control)
        ax = tbox.tensors()
        self.axiom_index = AxiomIndex(ax, manifold.n_concepts)
        dev = next(backbone.parameters()).device
        self.axiom_index.to(dev)

        # v3.3 LAR: one LM-head lexical anchor shared by both routers.
        # Recomputed here (deterministic in backbone+tokenizer+T-Box), never
        # stored in the checkpoint.
        anchor = None
        if cfg.anchor_router:
            from ..modules.router import lexical_anchor
            anchor = lexical_anchor(backbone.get_output_embeddings().weight,
                                    tokenizer, tbox.concepts).to(dev)
        if cfg.use_omp:
            self.omp = OMP(hidden, manifold, self.axiom_index,
                           top_k=cfg.top_k, caoc=cfg.caoc,
                           caoc_mode=cfg.caoc_mode,
                           soc_kappa_init=cfg.soc_kappa_init,
                           router_anchor=anchor,
                           router_rank=cfg.router_rank,
                           steer=cfg.steer).to(dev)
            self.omp.train_poes_off = bool(cfg.poes_train_off)
        else:
            self.omp = None
        if cfg.use_agca:
            self.signatures = ConceptSignatures(manifold.n_concepts,
                                                cfg.sig_rank).to(dev)
            self.agca = AGCA(manifold, self.signatures, lam=cfg.lam).to(dev)
            # v3.7: closed declared-disjointness index for κ (Suggestion §1);
            # the shuffled/random controls permute the T-Box before this
            # point, so their index is permuted with them
            from ..ontology.disjoint import DisjointOracle
            self._disj_oracle = DisjointOracle(tbox, dev)
            self.agca.disj = self._disj_oracle
            # visual concept posterior head (top-m): routes visual tokens
            from ..modules.router import ConceptRouter
            self.vis_router = ConceptRouter(hidden, manifold.n_concepts,
                                            cfg.top_m, anchor=anchor,
                                            rank=cfg.router_rank).to(dev)
        else:
            self.agca = None
        self.crd: Optional[BucketedCRD] = None   # built via build_crd()
        # v3.5.1: first token of each concept name (" " + name) — used by
        # AssertConfirm to accept a routed concept as an assertion only when
        # the model actually starts emitting that name.
        self._first_tok: Optional[List[int]] = None
        self._name_toks: Optional[List[List[int]]] = None   # v3.5.3 full names
        if cfg.anchor_router:
            ft, nt = [], []
            _legacy_ft = os.environ.get("GROUND_LEGACY_FIRSTTOK", "0") == "1"
            for nm in tbox.concepts:
                ids = tokenizer(" " + nm, add_special_tokens=False)["input_ids"] \
                    or tokenizer(nm, add_special_tokens=False)["input_ids"] or [-1]
                # V2 recovery (2026-10-08): SentencePiece tokenizers (LLaVA-1.5 / Llama) tokenise " dog" as ['▁', '▁dog'],
                # so EVERY concept's first token was the bare '▁' (id 29871): the first-token evidence index collapsed to a
                # single key and the assertion confirmer never matched a name -> S-CRD, certificate and claim evidence were
                # inert on LLaVA. Use the no-space tokenisation ('▁dog') when the first token decodes to whitespace only.
                # Qwen's byte-level BPE is unaffected (2,999/3,000 concepts unchanged). GROUND_LEGACY_FIRSTTOK=1 restores the
                # released behaviour for reproduction of the historical LLaVA rows.
                if not _legacy_ft and ids and ids[0] >= 0 and tokenizer.decode([ids[0]]).strip() == "":
                    ids = tokenizer(nm, add_special_tokens=False)["input_ids"] or [-1]
                ft.append(int(ids[0]))
                nt.append([int(i) for i in ids])
            self._first_tok = ft
            self._name_toks = nt

        # v3.6 evidence brake: physical-concept first-token index + final norm
        self._evidence_index = None
        self._final_norm = None
        self._ev_cap: Dict[int, torch.Tensor] = {}
        if cfg.use_evidence and cfg.anchor_router:
            from ..modules.evidence import physical_mask, first_token_index
            m = physical_mask(tbox, stoplist=MENTION_STOPLIST)
            self._evidence_index = first_token_index(self._first_tok, m)
            self._final_norm = self._locate_final_norm()

        # v4.0 image ABox: region-concept router head (E18) applied at prefill
        self._region_head = None
        self._region_layer = None
        self._anc = self._disj_d = None
        self._claims = None
        if cfg.use_abox and cfg.anchor_router and cfg.region_router:
            self._load_region_router(cfg.region_router, hidden, dev)
            self._anc = tbox.sub_closure()
            if getattr(self, "_disj_oracle", None) is None:
                from ..ontology.disjoint import DisjointOracle
                self._disj_oracle = DisjointOracle(tbox, dev)
            self._disj_d = self._disj_oracle          # v4.1.1 implicit Disj*
            from ..modules.scrd import ClaimParser
            from ..eval.extractor import PhraseMatcher
            from ..modules.evidence import physical_mask
            self._claims = ClaimParser(PhraseMatcher(tbox.concepts), tbox.concepts,
                                       MENTION_STOPLIST,
                                       physical=physical_mask(tbox, stoplist=MENTION_STOPLIST,
                                                              claimable_roots=True))
            if self._evidence_index is None:
                from ..modules.evidence import physical_mask as _pm, first_token_index
                self._evidence_index = first_token_index(
                    self._first_tok, _pm(tbox, stoplist=MENTION_STOPLIST))
            if self._final_norm is None:
                self._final_norm = self._locate_final_norm()
            self._yes_ids, self._no_ids = self._yesno_ids(tokenizer)
            # v4.2.4 abnormality claims: concepts ⊑* "abnormality" and their located_in targets
            self._abn = {"desc": set(), "loc": {}, "anc": self._anc}
            ai = tbox.c2i.get("abnormality")
            if ai is not None:
                self._abn["desc"] = {c for c, a in self._anc.items() if ai in a}
                if "located_in" in tbox.roles:
                    ri = tbox.roles.index("located_in")
                    for c, r, d in tbox.role_ax:
                        if r == ri and c in self._abn["desc"]:
                            self._abn["loc"].setdefault(c, set()).add(d)

        self._hooks = []
        self._install()
        self._ctx: Dict = {"vis_mask": None, "prefix_concepts": []}

    # ------------------------------------------------------------------
    def _apply_ontology_mode(self):
        """E07 controls. 'shuffled' (v4.2.0): concept i takes the geometry row
        AND the axioms of concept perm[i] — the ontology graph is intact but
        decoupled from the concept names, for the geometry (POES/AGCA) and
        for every logic-bearing structure (ABox lift, conflicts, S-CRD,
        claim fusion, certificate closures) alike. Before v4.2.0 only the
        geometry was permuted and the logic stayed real, so the control
        could not test the logic layer at all. 'random' re-initializes the
        geometry (structure destroyed, params kept)."""
        if self.cfg.ontology_mode == "shuffled":
            g = torch.Generator().manual_seed(self.cfg.shuffle_seed)
            perm = torch.randperm(self.manifold.n_concepts, generator=g)
            if not self.cfg.geometry_baked:
                with torch.no_grad():
                    for p in (self.manifold.cen, self.manifold.off_raw,
                              self.manifold.u):
                        p.copy_(p[perm])
                    self.manifold.subtree_of.copy_(self.manifold.subtree_of[perm])
            inv = torch.empty_like(perm); inv[perm] = torch.arange(perm.numel())
            self.tbox = self.tbox.relabel(inv.tolist())      # old id a → new id inv[a]
            self._shuffle_perm = perm
        elif self.cfg.ontology_mode == "random":
            self._randomize_geometry()

    def _randomize_geometry(self):
        """E07 random control: destroy the geometry, keep parameters. The loader
        calls this again AFTER module state loads, because the OMP/AGCA state
        dicts embed the manifold and would restore the trained centres
        (observed 2026-09-21: random == real bit-for-bit)."""
        with torch.no_grad():
            self.manifold.cen.normal_(0, 0.5)
            self.manifold.u.normal_(0, 0.01)

    def _decoder_layers(self):
        m = self.backbone
        for path in ("model.language_model.layers", "model.layers",
                     "language_model.model.layers"):
            obj = m
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return list(obj)
            except AttributeError:
                continue
        raise RuntimeError("cannot locate decoder layers")

    def _install(self):
        layers = self._decoder_layers()
        n = len(layers)
        if self.omp is not None:
            import functools
            for li in range(n - self.cfg.n_omp_layers, n):
                self._hooks.append(layers[li].register_forward_hook(
                    functools.partial(self._omp_hook, is_last=(li == n - 1))))
        if self.agca is not None:
            for li in self.cfg.agca_layers:
                self._hooks.append(layers[li].register_forward_pre_hook(
                    self._agca_pre_hook, with_kwargs=True))
        if self._evidence_index is not None:
            # registered AFTER the OMP hooks so the lens sees the corrected
            # states, exactly as scripts/diag/diag_lens_evidence.py measured
            import functools
            last = max(self.cfg.evidence_layers)
            for li in self.cfg.evidence_layers:
                self._hooks.append(layers[li].register_forward_hook(
                    functools.partial(self._evidence_hook, li=li, is_last=(li == last))))
        self._install_abox_hook(layers)

    def _load_region_router(self, path, hidden, dev):
        from ..train.region_router import RegionHead
        blob = torch.load(path, map_location="cpu")
        L = int(blob["best_layer"])
        head = RegionHead(hidden, self.manifold.n_concepts, int(blob["rank"]))
        sd = {k.split(".", 1)[1]: v for k, v in blob["heads"].items() if k.startswith(f"{L}.")}
        head.load_state_dict(sd)
        self._region_head = head.to(dev).eval()
        self._region_layer = L
        # a DEV-calibrated router carries its own entity threshold (τ_e);
        # GROUND_ABOX_TAU still overrides it for sweeps
        cal = blob.get("calibration")
        if cal and "tau_e" in cal and not os.environ.get("GROUND_ABOX_TAU"):
            self.cfg.abox_tau_e = float(cal["tau_e"])
            print(f"[abox] tau_e={self.cfg.abox_tau_e:.2f} from router calibration "
                  f"(layer {L}, DEV F1 {cal.get('dev_presence_f1_at_tau', float('nan')):.3f})", flush=True)
        for p_ in self._region_head.parameters():
            p_.requires_grad_(False)

    @staticmethod
    def _yesno_ids(tok):
        yes, no = set(), set()
        for w in ("Yes", " Yes", "yes", " yes", "YES"):
            t = tok.encode(w, add_special_tokens=False)
            if len(t) == 1: yes.add(t[0])
        for w in ("No", " No", "no", " no", "NO"):
            t = tok.encode(w, add_special_tokens=False)
            if len(t) == 1: no.add(t[0])
        return sorted(yes), sorted(no)

    def _abox_hook(self, module, inputs, output):
        """v4.0: at prefill, region posteriors on the visual cells → ABox."""
        if self.training:
            return None
        vm = self._ctx.get("vis_mask")
        hs = output[0] if isinstance(output, tuple) else output
        if vm is None or hs is None or hs.dim() != 3 \
                or vm.shape[1] != hs.shape[1] or not bool(vm[0].any()):
            return None
        g = infer_visual_grid(self._ctx.get("grid_thw"), int(vm[0].sum()))
        if g is None:
            return None
        gh, gw = g
        with torch.no_grad():
            hv = self._final_norm(hs[0][vm[0]]).float()
            if hv.shape[0] != gh * gw:
                return None
            lg, nl = self._region_head(hv, self.omp.router.anchor)
            from ..modules.abox import build_abox
            ob = self._ctx.get("oracle_boxes")
            if ob is not None:
                # E37 oracle ABox (diagnostic, exp E37 only): gold instance boxes replace the lens.
                # Cells inside a gold box get q=0.95 for the gold concept and null 0.05; other
                # cells null 0.95. Everything downstream (lift, conflicts, claims) is unchanged.
                probs = torch.full((gh * gw, self.manifold.n_concepts), 0.02, device=hv.device)
                null = torch.full((gh * gw,), 0.95, device=hv.device)
                ys = (torch.arange(gh * gw, device=hv.device) // gw).float() / gh
                xs = (torch.arange(gh * gw, device=hv.device) % gw).float() / gw
                for cid, x0, y0, x1, y1 in ob:
                    inside = (xs + 0.5 / gw >= x0) & (xs + 0.5 / gw <= x1) & (ys + 0.5 / gh >= y0) & (ys + 0.5 / gh <= y1)
                    probs[inside, int(cid)] = 0.95; null[inside] = 0.05
                self._ctx["abox"] = build_abox(probs, null, gh, gw, self._anc, self._disj_d, tau_e=0.5, min_cells=1)
                return None
            # E29 ablation switch (GROUND_ABOX_NOLIFT=1): no hierarchy lift — the ABox keeps
            # the lens posteriors of the entities' own concepts only (T_I = asserted concepts),
            # i.e. evidence without T-Box subsumption reasoning. Default off; never deployed.
            anc = {} if os.environ.get("GROUND_ABOX_NOLIFT") == "1" else self._anc
            self._ctx["abox"] = build_abox(torch.sigmoid(lg), torch.sigmoid(nl), gh, gw,
                                           anc, self._disj_d, tau_e=self.cfg.abox_tau_e)
        return None

    def _install_abox_hook(self, layers):
        if self._region_head is not None:
            self._hooks.append(layers[self._region_layer].register_forward_hook(self._abox_hook))

    def _locate_final_norm(self):
        for path in ("model.language_model.norm", "model.norm",
                     "language_model.model.norm"):
            obj = self.backbone
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return obj
            except AttributeError:
                continue
        raise RuntimeError("cannot locate final norm for the evidence lens")

    def _evidence_hook(self, module, inputs, output, li=0, is_last=False):
        """v3.6 Eq. (20): capture visual-token states at prefill only (the
        pass that contains image tokens); compute e[c] at the last evidence
        layer and cache it for the whole generation."""
        if self.training:
            return None
        vm = self._ctx.get("vis_mask")
        hs = output[0] if isinstance(output, tuple) else output
        if vm is None or hs is None or hs.dim() != 3 \
                or vm.shape[1] != hs.shape[1] or not bool(vm[0].any()):
            return None
        self._ev_cap[li] = hs[0]
        if is_last and all(l in self._ev_cap for l in self.cfg.evidence_layers):
            from ..modules.evidence import lens_evidence
            self._ctx["vis_evidence"] = lens_evidence(
                [self._ev_cap[l] for l in self.cfg.evidence_layers], vm[0],
                self._final_norm, self.omp.router.anchor)
            self._ev_cap = {}
        return None

    # -- VGC (v3.2): text↔vision ontological disagreement ---------------
    def _vg_disagreement(self, hs):
        """Per-token disagreement d∈[0,1] between the concept a text token
        names and the concepts the image supports, via the fitted κ-signatures
        (METHODOLOGY §4.4 v3.2). One inner product per token:
            support = tanh(⟨Φ_t, Φ_img⟩ + b_t + b_img + b0),  d = (1−support)/2
        Φ_img is the vis_router concept mixture averaged over image patches;
        during generation the prompt has the image tokens, so Φ_img is cached
        at prefill and reused at every decode step."""
        if getattr(self, "signatures", None) is None \
                or getattr(self, "vis_router", None) is None or self.omp is None:
            return None
        sig = self.signatures
        vm = self._ctx.get("vis_mask")
        # 1) image concept signature Φ_img,b_img — from visual positions if
        #    present in this pass (prefill / training), else the prefill cache
        if vm is not None and vm.shape[1] == hs.shape[1] and bool(vm.any()):
            ids_v, w_v = self.vis_router(hs.float())
            fv = (sig.phi[ids_v] * w_v.unsqueeze(-1)).sum(-2)        # [B,T,r]
            gv = (sig.psi[ids_v] * w_v.unsqueeze(-1)).sum(-2)
            bv = (sig.bias[ids_v] * w_v).sum(-1)                     # [B,T]
            vmf = vm.float().unsqueeze(-1)
            denom = vmf.sum(1).clamp_min(1.0)                        # [B,1]
            phi_img = (fv * vmf).sum(1) / denom                      # [B,r]
            psi_img = (gv * vmf).sum(1) / denom                      # [B,r] (Eq. 15′)
            bias_img = (bv * vm.float()).sum(1) / denom.squeeze(-1)  # [B]
            self._ctx["vg_img"] = (phi_img.detach(), psi_img.detach(), bias_img.detach())
        else:
            cached = self._ctx.get("vg_img")
            if cached is None:
                return None
            phi_img, psi_img, bias_img = cached
            if phi_img.shape[0] != hs.shape[0]:
                return None
        # 2) text token concept signature Φ_t,b_t (reuse OMP's text router)
        ids_t, w_t = self.omp.router(hs.float())
        ft = (sig.phi[ids_t] * w_t.unsqueeze(-1)).sum(-2)            # [B,T,r]
        gt = (sig.psi[ids_t] * w_t.unsqueeze(-1)).sum(-2)
        bt = (sig.bias[ids_t] * w_t).sum(-1)                         # [B,T]
        inner = torch.einsum("btr,br->bt", ft.float(), phi_img.float()) \
            - torch.einsum("btr,br->bt", gt.float(), psi_img.float())
        support = torch.tanh(inner + bt + bias_img.unsqueeze(1) + sig.bias0)
        d = (1.0 - support) * 0.5                                    # [B,T]∈[0,1]
        if vm is not None and vm.shape[1] == hs.shape[1]:
            d = d.masked_fill(vm, 0.0)          # image tokens: no correction
        return d

    # -- hooks ---------------------------------------------------------
    def _omp_hook(self, module, inputs, output, is_last=False):
        hs = output[0] if isinstance(output, tuple) else output
        if hs is None or hs.dim() != 3:
            return output
        if getattr(self, "_omp_hook_disabled", False):
            # diagnostic switch (GROUND_EVAL_DISABLE=omp): no routing, no
            # proximal step, no assertion confirmation at this layer
            return output
        try:
            if getattr(self, "_omp_fastpath", 0) and not self.training:
                # η = 0 identity fast path (METHODOLOGY 4.2.3): no pullback
                # gradient, no visual gate (both multiply a zero step); routing,
                # projection and assertion confirmation below are unchanged.
                # Level 2: the seven upstream hooks only write last_top1/last_x/
                # last_gate, which the final layer overwrites before anything
                # reads them (pending_assert is final-layer only) — skip them.
                if self._omp_fastpath >= 2 and not is_last:
                    return output
                h_out, aux = self.omp.forward_identity(hs)
                self._ctx["last_top1"] = aux["ids"][..., -1, 0]
                if self.cfg.anchor_router and is_last:
                    rp = aux.get("route_p")
                    routed = rp is None or float(rp[0, -1]) > 0.5
                    self._ctx["pending_assert"] = (
                        int(aux["ids"][0, -1, 0]), routed,
                        aux["x_corr"][0, -1].detach().float().cpu()
                        if self._ctx.get("capture_cert") else None)
                elif not self.cfg.anchor_router:
                    if self.crd is not None:
                        self._push_prefix_concept(int(aux["ids"][0, -1, 0]))
                    if is_last and self._ctx.get("capture_cert"):
                        self._ctx.setdefault("cert_pairs", []).append(
                            (aux["x_corr"][0, -1].detach().float().cpu(),
                             int(aux["ids"][0, -1, 0])))
                self._ctx["last_gate"] = 0.0
                self._ctx["last_x"] = aux["x_corr"][..., -1, :]
                self._ctx["omp_ok"] = self._ctx.get("omp_ok", 0) + 1
                return output
            vg = self._vg_disagreement(hs) \
                if getattr(self.omp, "caoc_mode", "conf") == "vgdis" else None
            # v4.0 POES visual gate g_vis (Eq. 12′): tokens whose routed concept
            # the image ABox evidences are steered more; without an ABox the
            # gate is identity. Computed from the router's top-1 of THIS pass.
            self.omp._ctx_gate = None
            self.omp._ctx_vis_mask = self._ctx.get("vis_mask")   # v4.1.4 text-only steering
            ab = self._ctx.get("abox") if not self.training else None
            if ab is not None and ab.evidence is not None and ab.entities \
                    and getattr(self.omp, "steer", "writeback") == "pullback":
                with torch.no_grad():
                    ids1, _ = self.omp.router(hs.float())
                    c1 = ids1[..., 0]                                  # [B,T]
                    g = torch.full(c1.shape, 0.5, device=hs.device)
                    for b in range(c1.shape[0]):
                        for t in range(c1.shape[1]):
                            g[b, t] = 0.5 + 0.5 * ab.e_hat(int(c1[b, t]), 0.0)
                    self.omp._ctx_gate = g
            h_out, aux = self.omp(hs, vg_disagree=vg)
            # prefix concepts for CRD: top-1 routed concept of the last pos
            self._ctx["last_top1"] = aux["ids"][..., -1, 0]
            if not self.training and self.cfg.anchor_router:
                # v3.5.1 assertion confirmation: a routed concept at the
                # deepest layer becomes an ASSERTION (CRD prefix, entity
                # scope, certificate pair) only once the token the model
                # emits next begins that concept's name. Decided one step
                # later by AssertConfirm (generate()). Anchor hubs such as
                # "a"/"image" are routed with many-σ margins that no bias or
                # gate can overrule (WORKLOG 2026-09-16 20:15); they are never
                # emitted as names, so they never assert.
                if is_last:
                    rp = aux.get("route_p")
                    routed = rp is None or float(rp[0, -1]) > 0.5
                    self._ctx["pending_assert"] = (
                        int(aux["ids"][0, -1, 0]), routed,
                        aux["x_corr"][0, -1].detach().float().cpu()
                        if self._ctx.get("capture_cert") else None)
            elif not self.training:
                # legacy (non-anchored) checkpoints: unchanged v2 behaviour
                if self.crd is not None:
                    self._push_prefix_concept(int(aux["ids"][0, -1, 0]))
                if is_last and self._ctx.get("capture_cert"):
                    self._ctx.setdefault("cert_pairs", []).append(
                        (aux["x_corr"][0, -1].detach().float().cpu(),
                         int(aux["ids"][0, -1, 0])))
            self._ctx["last_gate"] = float(aux["gate_mean"])
            self._ctx["last_x"] = aux["x_corr"][..., -1, :]
            if is_last and self.training and \
                    self._ctx.get("capture_align"):
                # Round-2 semantic alignment (METHODOLOGY 2.0.9): keep the
                # deepest layer's hidden states + full-sequence corrected
                # points WITH grad, so the trainer can supervise the router
                # (CE on lexicon-matched concepts) and pull every answer
                # position into its gold box. Cleared per sample.
                self._ctx["align_hs"] = hs
                self._ctx["align_x"] = aux["x_corr"]
            if not torch.isfinite(h_out).all():
                self._ctx["omp_nonfinite"] = self._ctx.get(
                    "omp_nonfinite", 0) + 1
                return output
            self._ctx["omp_ok"] = self._ctx.get("omp_ok", 0) + 1
            return ((h_out,) + tuple(output[1:])
                    if isinstance(output, tuple) else h_out)
        except Exception as e:
            # torch checkpointing uses exceptions as control flow — those
            # must propagate or recomputation breaks
            if type(e).__name__ == "_StopRecomputationError":
                raise
            # never crash generation, but NEVER fail silently either (R6):
            # count and keep the first traceback for the trainer to surface
            self._ctx["omp_err_count"] = self._ctx.get("omp_err_count", 0) + 1
            if "omp_err" not in self._ctx:
                import traceback
                self._ctx["omp_err"] = traceback.format_exc()
            return output

    def _agca_pre_hook(self, module, args, kwargs):
        """Add B_tj to the additive attention mask at text-query rows ×
        visual-key columns for this layer."""
        vm = self._ctx.get("vis_mask")
        hs = kwargs.get("hidden_states", args[0] if args else None)
        am = kwargs.get("attention_mask")
        if vm is None or hs is None or hs.dim() != 3 \
                or vm.shape[1] != hs.shape[1]:
            return None
        try:
            ids_t, w_t = self.omp.router(hs) if self.omp is not None \
                else self.vis_router(hs)
            rp = (self.omp.router if self.omp is not None
                  else self.vis_router).last_route_p
            if rp is not None:          # v3.3 LAR: abstained text tokens
                w_t = w_t * rp.unsqueeze(-1).to(w_t.dtype)   # inject no bias
            ids_v, w_v = self.vis_router(hs)
            # v4.0 entity-aware AGCA (ADR-005 §3): when the image ABox exists
            # at this layer (AGCA layers placed after the region layer), the
            # visual keys carry their ENTITY's lifted posterior over T_I
            # instead of the unsupervised vis_router top-m; background cells
            # carry no concept (weight 0 → no bias).
            ab = self._ctx.get("abox") if not self.training else None
            if ab is not None and ab.entities and hs.shape[0] == 1:
                m_ = ids_v.shape[-1]
                ids_e = torch.zeros_like(ids_v); w_e = torch.zeros_like(w_v)
                vpos = vm[0].nonzero().squeeze(-1)
                loc = torch.tensor(ab.local, device=hs.device)
                for e in ab.entities:
                    if e.q is None:
                        continue
                    top = e.q.topk(min(m_, e.q.numel()))
                    cid = loc[top.indices]; wt = top.values.to(w_v.dtype)
                    for c in e.cells:
                        if c < vpos.numel():
                            ids_e[0, vpos[c], :cid.numel()] = cid
                            w_e[0, vpos[c], :wt.numel()] = wt
                ids_v, w_v = ids_e, w_e
            bias_full = torch.zeros(hs.shape[0], hs.shape[1], hs.shape[1],
                                    device=hs.device, dtype=hs.dtype)
            for b in range(hs.shape[0]):
                vb = vm[b]
                if not vb.any() or vb.all():
                    continue
                tmask = ~vb
                bias = self.agca(ids_t[b:b+1][:, tmask], w_t[b:b+1][:, tmask],
                                 ids_v[b:b+1][:, vb], w_v[b:b+1][:, vb])
                # 2.0.14 adaptive scaling: raw κ-compatibility bias is
                # orders of magnitude below attention logits (E10: GQA-dev
                # identical for λ=0..2 → AGCA was a near-no-op; the w/o-AGCA
                # ablation matched or beat full). Standardize per text row
                # over visual keys so λ is "logit units of ontology
                # preference": b' = λ·(b − mean_j b)/std_j b.
                if bias.numel() and os.environ.get(
                        "GROUND_AGCA_RAW", "0") != "1":
                    mu = bias.mean(-1, keepdim=True)
                    sd = bias.std(-1, keepdim=True).clamp_min(1e-6)
                    bias = self.cfg.lam * (bias - mu) / sd
                out = torch.zeros(hs.shape[1], hs.shape[1],
                                  device=hs.device, dtype=hs.dtype)
                out[tmask.nonzero().squeeze(-1).unsqueeze(-1),
                    vb.nonzero().squeeze(-1).unsqueeze(0)] = \
                    bias[0].to(hs.dtype)
                bias_full[b] = out
            if os.environ.get("GROUND_AGCA_CAPTURE") == "1":          # E48 (diagnostic): keep the bias map for visualisation
                self._ctx.setdefault("agca_bias", []).append(bias_full[0].detach().float().cpu())
            new_mask = bias_full.unsqueeze(1)
            if am is not None:
                new_mask = am + new_mask.to(am.dtype)
            else:
                # SDPA no-padding fast path passes mask=None and relies on
                # is_causal — injecting a bias-only mask would drop
                # causality, so synthesize the causal part explicitly
                T = hs.shape[1]
                causal = torch.full((T, T), torch.finfo(hs.dtype).min,
                                    device=hs.device, dtype=hs.dtype)
                causal = torch.triu(causal, diagonal=1)
                new_mask = new_mask + causal
            kwargs["attention_mask"] = new_mask
            self._ctx["agca_ok"] = self._ctx.get("agca_ok", 0) + 1
            return (args, kwargs)
        except Exception as e:
            if type(e).__name__ == "_StopRecomputationError":
                raise
            self._ctx["agca_err_count"] = self._ctx.get(
                "agca_err_count", 0) + 1
            if "agca_err" not in self._ctx:
                import traceback
                self._ctx["agca_err"] = traceback.format_exc()
            return None

    # -- crd -----------------------------------------------------------
    def build_crd(self, cache_path: Optional[Path] = None):
        if not self.cfg.use_crd:
            return None
        if cache_path and Path(cache_path).exists():
            buckets = TokenConceptBuckets.load(cache_path)
        else:
            buckets = TokenConceptBuckets.build(self.tok, self.tbox.concepts)
            if cache_path:
                buckets.save(cache_path)
        if getattr(self, "_disj_oracle", None) is None:
            from ..ontology.disjoint import DisjointOracle
            self._disj_oracle = DisjointOracle(self.tbox)
        self.crd = BucketedCRD(self.manifold, buckets, self._disj_oracle,
                               self.tbox.sub_closure(), beta0=self.cfg.beta0)
        # v3.4: entity-scoped CRD (METHODOLOGY 3.4.0). Boundary tokens end a
        # mention: punctuation, determiners, conjunctions, prepositions.
        scope = os.environ.get("GROUND_CRD_SCOPE", self.cfg.crd_scope)
        if scope == "entity":
            words = [",", ".", ";", ":", "!", "?", "\n", " and", " or", " with",
                     " a", " an", " the", " of", " on", " in", " at", " to",
                     " next", " near", " is", " are", " while", " that",
                     " which", " there", " some", " two", " three", " several"]
            ids = set()
            for w in words:
                for v in (w, w.strip(), w.capitalize()):
                    t = self.tok.encode(v, add_special_tokens=False)
                    if len(t) == 1:
                        ids.add(t[0])
            self.crd.set_scope("entity", ids)
        return self.crd

    # -- lora ----------------------------------------------------------
    def attach_lora(self):
        if not self.cfg.use_lora:
            # no-LoRA ablation: backbone fully frozen, only GROUND modules
            # train. Without this, from_pretrained leaves requires_grad=True
            # on all 8B params → full-backbone grads (~32 GB) OOM at step 0,
            # and checkpointing (normally enabled below) never engages.
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.enable_input_require_grads()
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            return
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(r=self.cfg.lora_r, lora_alpha=self.cfg.lora_alpha,
                          lora_dropout=self.cfg.lora_dropout,
                          target_modules=["q_proj", "k_proj", "v_proj",
                                          "o_proj", "gate_proj", "up_proj",
                                          "down_proj"],
                          task_type="CAUSAL_LM", bias="none")
        self.backbone = get_peft_model(self.backbone, lcfg)
        self.backbone.enable_input_require_grads()
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    # -- forward / generate --------------------------------------------
    def _push_prefix_concept(self, cid: int, cap: int = 64):
        """Feed CRD the routed prefix concept C_{<t} (Eq. 16). Was never
        called before 2.0.7 — CRD saw an empty prefix and was a verified
        no-op at decode (diag: no-crd ≡ full to 4 decimals)."""
        pc = self._ctx.setdefault("prefix_concepts", [])
        if cid not in pc:
            pc.append(cid)
            if len(pc) > cap:
                del pc[0]
            self.crd.set_prefix_concepts(pc)

    def clear_context(self):
        """Drop every tensor the hooks stashed. After a mid-forward OOM,
        _ctx['last_x'] still references the create_graph autograd graph of
        the crashed forward — pinning its saved activations so empty_cache()
        can never release them; one oversized sample then poisons every
        subsequent step (observed: OOM at sample 155, then 100% OOM)."""
        counters = {k: v for k, v in self._ctx.items()
                    if isinstance(v, (int, str))}
        self._ctx = {"vis_mask": None, "prefix_concepts": [], **counters}

    def set_batch_context(self, input_ids: torch.Tensor):
        self._ctx["vis_mask"] = input_ids == self.image_token_id
        self._ctx.pop("vg_img", None)   # VGC: drop any prior image summary
        self._ctx.pop("vis_evidence", None)   # v3.6: per-image cache
        self._ctx.pop("abox", None)           # v4.0: per-image ABox
        self._ev_cap = {}

    def forward(self, **batch):
        self.set_batch_context(batch["input_ids"])
        return self.backbone(**batch)

    @property
    def claim_stats(self):
        """G08 — claim-branch activation counters (diagnostic): generations, yesno_prompts, existence_claims_parsed,
        fusion_attached (processor installed), fusion_fired (fused probability computed at the answer position)."""
        st = getattr(self, "_claim_stats", None)
        if st is None:
            st = {"generations": 0, "yesno_prompts": 0, "existence_claims_parsed": 0, "fusion_attached": 0, "fusion_fired": 0}
            self._claim_stats = st
        return st

    def reset_claim_stats(self):
        self._claim_stats = None

    @torch.no_grad()
    def generate(self, max_new_tokens: int = 32, **inputs):
        self.set_batch_context(inputs["input_ids"])
        lp = None
        if self.crd is not None:
            self._ctx["prefix_concepts"] = []
            self.crd.set_prefix_concepts([])
            if os.environ.get("GROUND_CRD_RESET", "0") == "1":
                # V2 recovery (2026-10-08, diagnostic flag; default off = deployed behaviour): the entity-scope
                # mention state (_in_mention/_cur_concept/mention_id) was never reset between generations, so the
                # last mention of the PREVIOUS image stayed "in scope" at the start of the next caption and the
                # S-CRD entity lookup / CRD penalty depended on image order. Reset per generate().
                self.crd._in_mention = False; self.crd._cur_concept = None; self.crd.mention_id = 0
            lp = [self.crd]
        if self.cfg.anchor_router:
            # v3.5.1: assertions are confirmed one step later by the emitted
            # token; runs before CRD so the prefix is current for Eq. (17)
            self._ctx.pop("pending_assert", None)
            lp = [AssertConfirm(self)] + (lp or [])
        if self._region_head is not None:
            thw = inputs.get("image_grid_thw")
            self._ctx["grid_thw"] = thw[0].tolist() if thw is not None else None
            from ..modules.scrd import SpanCRD, YesNoShift, claim_score
            procs = []
            if self.cfg.scrd_gamma_v > 0 or self.cfg.scrd_gamma_o > 0:
                _v2 = os.environ.get("GROUND_SCRD_V2")
                if _v2:                                   # V2 recovery variants (A/B/A+B); deployed path untouched when unset
                    from ..modules.scrd import SpanCRDv2
                    self._scrd = SpanCRDv2(self, self._disj_d, self._anc, self.cfg.scrd_tau,
                                           self.cfg.scrd_gamma_v, self.cfg.scrd_gamma_o,
                                           self.cfg.evidence_topk,
                                           skip_ids=list(self._yes_ids) + list(self._no_ids), spec=_v2)
                else:
                    self._scrd = SpanCRD(self, self._disj_d, self._anc, self.cfg.scrd_tau,
                                         self.cfg.scrd_gamma_v, self.cfg.scrd_gamma_o,
                                         self.cfg.evidence_topk,
                                         skip_ids=list(self._yes_ids) + list(self._no_ids))
                procs.append(self._scrd)
            prompt = self._ctx.get("prompt")
            _abn_first = bool(self.cfg.claim_fusion_abn and prompt and self._claims.abn_claim(prompt))
            # G08: claim-branch activation accounting (diagnostic; never changes scores). One record per generate().
            _cs = self.claim_stats; _cs["generations"] += 1
            _is_yn = bool(prompt and self._claims.is_yesno(prompt)); _cs["yesno_prompts"] += _is_yn
            _cids_dbg = self._claims.concepts(prompt) if _is_yn else []
            _cs["existence_claims_parsed"] += bool(_cids_dbg)
            if self.cfg.claim_fusion and prompt and self._claims.is_yesno(prompt) and not _abn_first:
                cids = self._claims.concepts(prompt)
                if cids:
                    _cs["fusion_attached"] += 1
                    gm = self; a_, b_, c_ = self.cfg.claim_fusion
                    class _LazyFused(LogitsProcessor):
                        def __init__(s_): s_.inner = None
                        def __call__(s_, ids, scores):
                            if s_.inner is None:
                                ab = gm._ctx.get("abox")
                                from ..modules.scrd import claim_score_detail
                                _cd = claim_score_detail(ab, cids[-1], gm._disj_d, gm.cfg.claim_lambda,
                                                         mode=getattr(gm.cfg, "claim_mode", "image"))
                                e = None if _cd is None else _cd["score"]
                                gm._ctx["claim_detail"] = _cd                  # v4.2.6: raw conflict, λ_c, weighted term, entity, concept
                                if e is None:
                                    s_.inner = lambda i, sc: sc         # no ABox → LM alone
                                else:
                                    from ..modules.scrd import FusedYesNo
                                    s_.inner = FusedYesNo(gm._yes_ids, gm._no_ids, e, a_, b_, c_)
                                gm._ctx["claim_evidence"] = e
                            out = s_.inner(ids, scores)
                            p_ = getattr(s_.inner, "p", None)
                            if p_ is not None:
                                if not getattr(s_, "_fired", False):
                                    s_._fired = True; gm.claim_stats["fusion_fired"] += 1   # G08: once per generation
                                gm._ctx["claim_p"] = p_; gm._ctx["claim_m"] = s_.inner.m
                            return out
                    procs.insert(0, _LazyFused())        # reads the raw LM margin (fit-time semantics)
            elif _abn_first:
                pol, regs = self._claims.abn_claim(prompt)
                gm = self; a_, b_, c_ = self.cfg.claim_fusion_abn
                class _LazyFusedAbn(LogitsProcessor):
                    def __init__(s_): s_.inner = None
                    def __call__(s_, ids, scores):
                        if s_.inner is None:
                            from ..modules.scrd import abn_score, FusedYesNo
                            sc = abn_score(gm._ctx.get("abox"), gm._abn, regs)
                            if sc is None:
                                s_.inner = lambda i, x: x              # no candidate → LM alone
                            else:
                                e = sc if pol > 0 else 1.0 - sc        # evidence for "yes"
                                s_.inner = FusedYesNo(gm._yes_ids, gm._no_ids, e, a_, b_, c_)
                            gm._ctx["claim_evidence"] = sc; gm._ctx["claim_kind"] = ("abn", pol)
                        out = s_.inner(ids, scores)
                        if getattr(s_.inner, "p", None) is not None:        # recorded for analysis only
                            gm._ctx["claim_p"] = s_.inner.p; gm._ctx["claim_m"] = s_.inner.m
                        return out
                _LazyFusedAbn.__name__ = "_LazyFused"          # ordered first, like the existence rule
                procs.insert(0, _LazyFusedAbn())
            elif self.cfg.claim_alpha > 0 and prompt and self._claims.is_yesno(prompt):
                cids = self._claims.concepts(prompt)
                if cids:
                    # the ABox is built during the prefill forward, which happens
                    # inside backbone.generate — so the shift is resolved lazily
                    gm = self
                    class _LazyYesNo(LogitsProcessor):
                        def __init__(s_): s_.inner = None
                        def __call__(s_, ids, scores):
                            if s_.inner is None:
                                sc = claim_score(gm._ctx.get("abox"), cids[-1], gm._disj_d,
                                                 gm.cfg.claim_lambda)
                                s_.inner = YesNoShift(gm._yes_ids, gm._no_ids,
                                                      sc if sc is not None else gm.cfg.claim_s0,
                                                      gm.cfg.claim_alpha, gm.cfg.claim_s0,
                                                      gm.cfg.claim_dead)
                                gm._ctx["claim_score"] = sc
                            return s_.inner(ids, scores)
                    procs.append(_LazyYesNo())
            fused = [p_ for p_ in procs if p_.__class__.__name__ == "_LazyFused"]
            rest = [p_ for p_ in procs if p_.__class__.__name__ != "_LazyFused"]
            lp = fused + (lp or []) + rest
        elif self._evidence_index is not None and self.cfg.evidence_gamma > 0:
            from ..modules.evidence import EvidenceBrake
            self._brake = EvidenceBrake(self, self.cfg.evidence_tau,
                                        self.cfg.evidence_gamma,
                                        self.cfg.evidence_topk)
            lp = (lp or []) + [self._brake]
        return self.backbone.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            use_cache=True, logits_processor=lp)

    def trainable_parameters(self):
        params = []
        for mod in (self.omp, self.agca,
                    getattr(self, "vis_router", None)):
            if mod is not None:
                params += list(mod.parameters())
        params += [p for p in self.backbone.parameters() if p.requires_grad]
        return params


def _abox_cfg(env: dict, train_cfg: dict) -> dict:
    out = {}
    rr = env.get("GROUND_ABOX") or train_cfg.get("region_router")
    if rr:
        out.update(use_abox=True, region_router=str(rr))
    if env.get("GROUND_SCRD"):
        t, gv, go = (float(x) for x in env["GROUND_SCRD"].split(","))
        out.update(scrd_tau=t, scrd_gamma_v=gv, scrd_gamma_o=go)
    else:
        for k in ("scrd_tau", "scrd_gamma_v", "scrd_gamma_o"):
            if k in train_cfg: out[k] = float(train_cfg[k])
    if env.get("GROUND_CLAIM"):
        parts = [float(x) for x in env["GROUND_CLAIM"].split(",")]
        a, l, s0 = parts[:3]
        out.update(claim_alpha=a, claim_lambda=l, claim_s0=s0)
        if len(parts) > 3:
            out["claim_dead"] = parts[3]
    else:
        for k in ("claim_alpha", "claim_lambda", "claim_s0", "claim_dead"):
            if k in train_cfg: out[k] = float(train_cfg[k])
    if env.get("GROUND_ABOX_TAU"):
        out["abox_tau_e"] = float(env["GROUND_ABOX_TAU"])
    if env.get("GROUND_FUSION"):
        out["claim_fusion"] = tuple(float(x) for x in env["GROUND_FUSION"].split(","))
    if env.get("GROUND_FUSION_ABN"):
        out["claim_fusion_abn"] = tuple(float(x) for x in env["GROUND_FUSION_ABN"].split(","))
    elif train_cfg.get("claim_fusion"):
        out["claim_fusion"] = tuple(float(x) for x in train_cfg["claim_fusion"])
    out["claim_mode"] = env.get("GROUND_CLAIM_MODE", train_cfg.get("claim_mode", "image"))
    return out


def _evidence_cfg(env: Optional[str], train_cfg: dict) -> dict:
    """v3.6: evidence-brake fields from GROUND_EVIDENCE='tau,gamma[,topk]'
    (dev sweeps on existing anchored checkpoints) or the trained config."""
    if env:
        parts = [float(x) for x in env.split(",")]
        out = {"use_evidence": True, "evidence_tau": parts[0],
               "evidence_gamma": parts[1]}
        if len(parts) > 2:
            out["evidence_topk"] = int(parts[2])
        return out
    if train_cfg.get("use_evidence"):
        return {"use_evidence": True,
                "evidence_tau": float(train_cfg.get("evidence_tau", 0.0)),
                "evidence_gamma": float(train_cfg.get("evidence_gamma", 0.0)),
                "evidence_topk": int(train_cfg.get("evidence_topk", 20))}
    return {}


class GroundEval:
    """Harness-compatible wrapper for a TRAINED GROUND checkpoint dir
    (ground_modules.pt + lora/). Exposes the same generate(image, prompt,
    max_new_tokens) interface as models.wrapper.VLM."""

    def __init__(self, ckpt_dir: str, device: str = "cuda:0"):
        from .wrapper import VLM
        ckpt = Path(ckpt_dir)
        blob = torch.load(ckpt / "ground_modules.pt", map_location="cpu")
        train_cfg = blob["cfg"]

        geo = torch.load(Path(train_cfg["geometry"]) / "geometry.pt",
                         map_location="cpu")
        manifold = ProductManifoldOntology(
            geo["n_concepts"], geo["n_roles"], d_e=geo["d"], d_h=geo["d"],
            n_subtrees=32,
            subtree_of=torch.tensor(geo["subtree_of"], dtype=torch.long))
        manifold.load_state_dict(blob["manifold"])   # trained state
        _abl = os.environ.get("GROUND_GEOM_ABLATE")
        if _abl:
            # V2 recovery (2026-10-08, diagnostic only; exp P4): inference-time ablation of the hyperbolic factor on
            # FIXED weights, to measure whether any deployed output depends on it. hyp_zero: all Poincaré points at the
            # origin (cone angles degenerate); hyp_shuffle: concept->point assignment permuted (seed 0); curv_const:
            # every subtree curvature parameter set to its mean. Boxes (Euclidean factor) are untouched.
            with torch.no_grad():
                if _abl == "hyp_zero":
                    manifold.u.zero_()
                elif _abl == "hyp_shuffle":
                    g = torch.Generator().manual_seed(0); manifold.u.copy_(manifold.u[torch.randperm(manifold.u.shape[0], generator=g)])
                elif _abl == "curv_const":
                    manifold.gamma.fill_(float(manifold.gamma.mean()))
                else:
                    raise ValueError(f"unknown GROUND_GEOM_ABLATE={_abl}")
            print(f"[P4] geometry ablation applied: {_abl}", flush=True)
        manifold = manifold.to(device)
        tbox = TBox.load(train_cfg["tbox"])

        # GROUND_EVAL_DISABLE="crd,omp,agca,lora": diagnostic switch to
        # isolate inference-time modules on an already-trained checkpoint.
        # Runs using it are diagnostics, never table rows (exp=DIAG).
        disable = {t.strip() for t in
                   os.environ.get("GROUND_EVAL_DISABLE", "").split(",")
                   if t.strip()}
        if disable:
            print(f"[GroundEval] modules disabled for diagnosis: "
                  f"{sorted(disable)}", flush=True)
        _env = os.environ
        cfg = GroundConfig(
            # "omp" in disable keeps the module (its router anchor feeds the
            # evidence lens / ABox) and skips the per-layer OMP hook instead —
            # see _omp_hook (2026-09-21: dropping the module crashed the lens)
            use_omp=not train_cfg.get("no_omp", False),
            use_agca=not train_cfg.get("no_agca", False)
                     and "agca" not in disable,
            use_crd=not train_cfg.get("no_crd", False) and "crd" not in disable,
            use_lora=not train_cfg.get("no_lora", False)
                     and "lora" not in disable,
            # E07: GROUND_ONTOLOGY_MODE=random destroys the geometry at load
            # (structure gone, parameters kept) on a real-trained checkpoint
            ontology_mode=_env.get("GROUND_ONTOLOGY_MODE", train_cfg.get("ontology_mode", "real")),
            shuffle_seed=train_cfg.get("seed", 0),
            # E10 inference-time sweep overrides (dev-set selection only)
            lam=float(_env.get("GROUND_EVAL_LAMBDA", GroundConfig.lam)),
            beta0=float(_env.get("GROUND_EVAL_BETA0", GroundConfig.beta0)),
            top_k=int(_env.get("GROUND_EVAL_TOPK", GroundConfig.top_k)),
            caoc=bool(train_cfg.get("caoc", False)),
            caoc_mode=str(train_cfg.get("caoc_mode", "conf")),
            soc_kappa_init=float(train_cfg.get("soc_kappa", 1.0)),
            anchor_router=bool(train_cfg.get("anchor_router", False)),
            router_rank=int(train_cfg.get("router_rank", 64)),
            sig_rank=int(train_cfg.get("sig_rank", 64)),
            steer=str(train_cfg.get("steer", "writeback")),
            poes_train_off=bool(train_cfg.get("poes_train_off", False)),
            agca_layers=tuple(int(x) for x in str(train_cfg.get(
                "agca_layers", "10,14,18")).split(",")),
            # v3.4: legacy rows keep scene scope; LAR checkpoints (real
            # prefix concepts) use entity scope unless the cfg says otherwise
            crd_scope=str(train_cfg.get(
                "crd_scope", "entity" if train_cfg.get("anchor_router")
                else "scene")),
            # v3.6 evidence brake: GROUND_EVIDENCE="tau,gamma[,topk]" enables it
            # on any anchored checkpoint (dev sweeps); else the trained cfg
            **_evidence_cfg(_env.get("GROUND_EVIDENCE"), train_cfg),
            # v4.0 ABox / S-CRD / claims: GROUND_ABOX=<region_router.pt>,
            # GROUND_SCRD="tau,gamma_v,gamma_o", GROUND_CLAIM="alpha,lambda,s0"
            **_abox_cfg(_env, train_cfg))
        self.backbone_name = train_cfg.get("backbone", "qwen2_5_vl_7b")
        # v4.0 DEV knob: GROUND_POES_ETA scales the trained η₀ at evaluation
        self._poes_eta_mult = float(_env.get("GROUND_POES_ETA", "1.0"))
        base = VLM(self.backbone_name, device=device)
        if train_cfg.get("init_lora"):
            # two-stage checkpoints: the modules were trained on a backbone
            # with this task-LoRA merged in — reproduce the same weights
            from peft import PeftModel
            base.model = PeftModel.from_pretrained(
                base.model, train_cfg["init_lora"]).merge_and_unload()
        self.processor = base.processor
        self.tok = base.tok
        # the geometry permutation of the shuffled control was applied at
        # TRAINING time and is baked into the saved manifold state — do not
        # re-apply it; the logic relabelling (v4.2.0) is re-derived at load
        # from the same seed
        load_mode = cfg.ontology_mode; cfg.geometry_baked = True
        self.gm = GroundQwen(base.model, base.tok, tbox, manifold, cfg)
        cfg.ontology_mode = load_mode
        self.gm._omp_hook_disabled = "omp" in disable
        if cfg.use_omp and "omp" in blob:
            if "x_norm.weight" not in blob["omp"]:
                # pre-2.0.11 checkpoint: reproduce its exact behavior by
                # bypassing the projection LayerNorm added later
                self.gm.omp.use_xnorm = False
                self.gm.omp.load_state_dict(blob["omp"], strict=False)
            else:
                self.gm.omp.load_state_dict(blob["omp"])
        if cfg.use_agca and "agca" in blob:
            self.gm.agca.load_state_dict(blob["agca"])
            self.gm.vis_router.load_state_dict(blob["vis_router"])
            if "signatures" in blob and getattr(self.gm, "signatures", None) is not None:
                # 2026-09-21: this load had been left inside the POES-η block
                # below, so checkpoints evaluated with GROUND_POES_ETA=1 (the
                # POES-on ablation) ran AGCA on randomly initialised signatures.
                # Every deployed v2.3 cell used η×0 and was unaffected; the
                # POES-on cells were relocated and re-run.
                self.gm.signatures.load_state_dict(blob["signatures"])
        if getattr(self, "_poes_eta_mult", 1.0) != 1.0 and self.gm.omp is not None:
            with torch.no_grad():
                self.gm.omp.log_eta.add_(torch.log(torch.tensor(self._poes_eta_mult)))
            print(f"[eval] POES eta x{self._poes_eta_mult}", flush=True)
        # η = 0 identity fast path (METHODOLOGY 4.2.3); GROUND_OMP_FASTPATH=0 restores the old path
        # default 2 since 2026-09-22 (levels 1 and 2 each verified: DEV presence
        # 600/600 and captions 200/200 predictions identical to the full path;
        # reports/stats/e11/). 1 = per-layer identity path, 0 = old path.
        _fp = int(_env.get("GROUND_OMP_FASTPATH", "2") or 0)
        self.gm._omp_fastpath = _fp if (
            _fp > 0 and self.gm.omp is not None
            and getattr(self.gm.omp, "steer", "writeback") == "pullback"
            and float(self.gm.omp.log_eta.exp()) == 0.0) else 0
        if self.gm._omp_fastpath:
            print(f"[eval] OMP eta=0 identity fast path ON (level {self.gm._omp_fastpath})",
                  flush=True)
        if load_mode == "random":
            self.gm._randomize_geometry()      # after ALL module loads (see method docstring)
        if cfg.use_lora:
            from peft import PeftModel
            self.gm.backbone = PeftModel.from_pretrained(
                self.gm.backbone, str(ckpt / "lora"))
            self.gm.backbone.eval()
        if cfg.use_crd:
            self.gm.build_crd(cache_path=ckpt / "crd_buckets.json")
        self.gm.eval()
        self.device = device
        # Fig.4 fixed-weight ontology perturbation (2026-10-08, diagnostic, additive): GROUND_TBOX_OVERRIDE=<tbox json>
        # swaps ONLY the logic the model consumes (axiom index, closures, disjointness oracle) at load time; weights,
        # geometry and signatures stay those of the checkpoint. Used for ground_*_fw_* runs, never for main rows.
        if os.environ.get("GROUND_TBOX_OVERRIDE"):
            from ..ontology.store import TBox as _TB
            from ..modules.omp import AxiomIndex as _AI
            from ..ontology.disjoint import DisjointOracle as _DO
            _tb = _TB.load(os.environ["GROUND_TBOX_OVERRIDE"]); gm_ = self.gm; dev_ = next(gm_.backbone.parameters()).device
            assert list(_tb.concepts) == list(gm_.tbox.concepts), "override T-Box must share the concept vocabulary"
            gm_.axiom_index = _AI(_tb.tensors(), gm_.manifold.n_concepts); gm_.axiom_index.to(dev_)
            if gm_.omp is not None: gm_.omp.index = gm_.axiom_index
            gm_.tbox = _tb; _or = _DO(_tb, dev_)
            if getattr(gm_, "_anc", None) is not None: gm_._anc = _tb.sub_closure(); gm_._disj_d = _or
            gm_._disj_oracle = _or
            if getattr(gm_, "agca", None) is not None: gm_.agca.disj = _or
            print(f"[eval] T-Box logic OVERRIDDEN from {os.environ['GROUND_TBOX_OVERRIDE']} (fixed weights/geometry)", flush=True)
        # E15 router-quality modes: GROUND_ROUTER_MODE=random replaces
        # routed ids with uniform-random concepts; =oracle uses the ids set
        # per example via set_oracle_concepts() (upper bound). Diagnostic
        # switches — runs use exp E15, never main-table rows.
        mode = os.environ.get("GROUND_ROUTER_MODE", "learned")
        self._oracle_ids = None
        if mode in ("random", "oracle") and self.gm.omp is not None:
            real_router = self.gm.omp.router
            outer = self

            class _Shim(torch.nn.Module):
                # 2026-09-24: the evidence lens and AGCA read router.anchor /
                # router.last_route_p — forward them from the real router
                # (the shim only rewrites the routed ids)
                @property
                def anchor(self):
                    return real_router.anchor

                @property
                def last_route_p(self):
                    return getattr(real_router, "last_route_p", None)

                def forward(self, h):
                    ids, w = real_router(h)
                    if mode == "random":
                        ids = torch.randint(0, outer.gm.manifold.n_concepts,
                                            ids.shape, device=ids.device)
                    elif outer._oracle_ids is not None:
                        o = outer._oracle_ids.to(ids.device)
                        k = ids.shape[-1]
                        rep = o[torch.arange(ids.numel()) % len(o)]
                        ids = rep.view(ids.shape) if o.numel() else ids
                        w = torch.full_like(w, 1.0 / k)
                    return ids, w
            self.gm.omp.router = _Shim()

    def set_image_key(self, key):
        """E37: harness-supplied image identity (COCO file stem / image id). With
        GROUND_ORACLE_ABOX=<json> the gold boxes of that image replace the lens ABox."""
        self._image_key = key
        if getattr(self, "_oracle_abox", None) is None and os.environ.get("GROUND_ORACLE_ABOX"):
            import json as _j
            self._oracle_abox = _j.load(open(os.environ["GROUND_ORACLE_ABOX"]))
            print(f"[eval] ORACLE ABox from {os.environ['GROUND_ORACLE_ABOX']} ({len(self._oracle_abox)} images)", flush=True)
        ob = getattr(self, "_oracle_abox", None)
        # E6 (2026-10-07, additive): normalise COCO file stems ("COCO_val2014_000000310196") to the numeric
        # id used as key in the gold-box file, and record whether the lookup found boxes (diagnostics only).
        k = str(key); import re as _re
        mm = _re.search(r"(\d+)(?:\.jpg)?$", k)
        if ob is not None and k not in ob and mm and str(int(mm.group(1))) in ob:
            k = str(int(mm.group(1)))
        boxes = (ob.get(k, []) if ob is not None else None)
        # GROUND_ORACLE_ABOX_DISABLE=1: read the gold boxes for the concept oracle only; keep the lens ABox
        self.gm._ctx["oracle_boxes"] = None if os.environ.get("GROUND_ORACLE_ABOX_DISABLE") == "1" else boxes
        if ob is not None:
            st_ = self.gm._ctx.setdefault("oracle_key_stats", {"hit": 0, "miss": 0})
            st_["hit" if k in ob else "miss"] += 1
        # E6: oracle CONCEPT SUPPORT from the gold boxes (GROUND_ROUTER_MODE=oracle + GROUND_ORACLE_CONCEPTS_FROM_ABOX=1):
        # the router's routed ids are replaced by the image's gold concept ids (uniform weights).
        if os.environ.get("GROUND_ORACLE_CONCEPTS_FROM_ABOX") == "1" and hasattr(self, "set_oracle_concepts"):
            self.set_oracle_concepts(sorted({int(b[0]) for b in (boxes or [])}))

    def set_oracle_concepts(self, cids):
        import torch as _t
        self._oracle_ids = _t.tensor(cids, dtype=_t.long) if cids else None

    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        if self.backbone_name == "qwen2_5_vl_7b":
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}]}]
            text = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            from qwen_vl_utils import process_vision_info
            imgs, _ = process_vision_info(msgs)
            inputs = self.processor(text=[text], images=imgs, padding=True,
                                    return_tensors="pt").to(self.device)
        else:   # llava-family: processor handles the image directly
            msgs = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}]}]
            text = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(images=image.convert("RGB"), text=text,
                                    return_tensors="pt").to(self.device)
        self.gm._ctx["prompt"] = prompt          # v4.0 claim parsing
        out = self.gm.generate(max_new_tokens=max_new_tokens, **inputs)
        # 2026-09-21: return reserved-but-free blocks to the driver after each
        # image (native-resolution AMBER inputs let the caching allocator grow
        # to ~41 GB, which serialised the queue to one cell per card). Memory
        # only; no effect on outputs.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip()
