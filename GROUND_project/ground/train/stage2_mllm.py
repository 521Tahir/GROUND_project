"""Stage-2 MLLM adaptation — METHODOLOGY v2.0.2 §8 (used by E03-E07 runs).

L = L_task + β_g·L_ground + γ·L_cons + ε·(L⊑ + L⊥ + Lrole + Lcone)
Geometry frozen the first E_f epoch. bf16. One GPU per run.

  CUDA_VISIBLE_DEVICES=8 python -m ground.train.stage2_mllm \
      --geometry $GROUND_CKPT/geometry_s0 --tbox .../tbox_train_pruned.json \
      --out $GROUND_CKPT/ground_qwen_s0 --seed 0 --epochs 1 \
      [--no-omp|--no-agca|--no-crd|--no-lora|--ontology-mode shuffled|random]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.train_mix import load_train_mixture
from ..geometry.manifold import ProductManifoldOntology
from ..models.ground_vlm import GroundConfig, GroundQwen
from ..models.wrapper import VLM
from ..ontology.store import TBox

# v3.5.0: concepts that must never be router TARGETS (shared with the
# inference-time assertion filter, v3.5.2) — see ground/modules/router.py.
from ..modules.router import MENTION_STOPLIST  # noqa: E402


def build_mention_trie(tokenizer, concept_names, stoplist=None):
    """first-token → [(token tuple, cid)] longest-first, for --anchor-router
    per-position router targets (METHODOLOGY 3.3.0; 3.5.0 optional stoplist)."""
    trie = {}
    for cid, nm in enumerate(concept_names):
        if stoplist is not None and (nm in stoplist or len(nm) < 3):
            continue
        ids = tuple(tokenizer(" " + nm, add_special_tokens=False)["input_ids"])
        if not ids:
            continue
        trie.setdefault(ids[0], []).append((ids, cid))
    for k in trie:
        trie[k].sort(key=lambda x: -len(x[0]))
    return trie


def router_targets(input_ids, trie, ignore_mask, null_frac, gen):
    """Per-position targets [T]: cid where the NEXT tokens spell a concept
    name (and on every continuation position of that mention), -1 for a
    sampled fraction of other text positions (null class), -100 elsewhere."""
    ids = input_ids.tolist()
    T = len(ids)
    tgt = torch.full((T,), -100, dtype=torch.long)
    i = 0
    while i < T:
        hit = None
        for seq, cid in trie.get(ids[i], ()):
            L = len(seq)
            if i + L <= T and tuple(ids[i:i + L]) == seq:
                hit = (L, cid)
                break
        if hit:
            L, cid = hit
            if i - 1 >= 0:
                tgt[i - 1] = cid                 # state that emits token 1
            tgt[i:i + L - 1] = cid               # continuation positions
            i += L
        else:
            i += 1
    cand = ((tgt == -100) & ~ignore_mask.cpu()).nonzero().squeeze(-1)
    if cand.numel() and null_frac > 0:
        n = max(1, int(cand.numel() * null_frac))
        pick = cand[torch.randperm(cand.numel(), generator=gen)[:n]]
        tgt[pick] = -1
    tgt[-1] = -100
    return tgt


LOSS_W = dict(ground=0.3, cons=0.2, geo=0.05, route=0.5,
              member=3.0)  # β_g, γ, ε, ρ, μ (membership hinge)


def build(args, device):
    tb = TBox.load(args.tbox)
    blob = torch.load(Path(args.geometry) / "geometry.pt", map_location="cpu")
    m = ProductManifoldOntology(
        blob["n_concepts"], blob["n_roles"], d_e=blob["d"], d_h=blob["d"],
        n_subtrees=32,
        subtree_of=torch.tensor(blob["subtree_of"], dtype=torch.long))
    m.load_state_dict(blob["state_dict"])
    m = m.to(device)

    base = VLM(args.backbone, device=device)
    if getattr(args, "init_lora", None):
        # two-stage recipe: merge a task-adapted LoRA into the backbone,
        # then train GROUND modules on the adapted weights (joint LoRA +
        # module training destabilizes — E07 "+LoRA" row; sequential
        # keeps the task gains AND the module mechanism)
        from peft import PeftModel
        base.model = PeftModel.from_pretrained(
            base.model, args.init_lora).merge_and_unload()
    cfg = GroundConfig(use_omp=not args.no_omp, use_agca=not args.no_agca,
                       use_crd=not args.no_crd, use_lora=not args.no_lora,
                       ontology_mode=args.ontology_mode,
                       shuffle_seed=args.seed, caoc=args.caoc,
                       caoc_mode=args.caoc_mode, soc_kappa_init=args.soc_kappa,
                       anchor_router=args.anchor_router,
                       router_rank=args.router_rank, steer=args.steer,
                       poes_train_off=bool(getattr(args, "poes_train_off", False)),
                       agca_layers=tuple(int(x) for x in args.agca_layers.split(",")),
                       use_abox=bool(args.region_router), region_router=args.region_router,
                       sig_rank=args.sig_rank)
    gm = GroundQwen(base.model, base.tok, tb, m, cfg)
    tb = gm.tbox                    # v4.2.0: relabelled under the shuffled control
    gm.attach_lora()
    if cfg.use_agca:
        from ..modules.agca import DisjointIndex
        edges = torch.tensor(tb.sub + tb.disj, device=device)
        # v3.7: κ's disjointness term reads the CLOSED declared-disjoint set
        # (578k pairs on the deployed T-Box), sampled explicitly in the fit
        disj = DisjointIndex.from_tbox(tb, device)
        gm.agca.disj = disj
        err = gm.signatures.fit(m, iters=args.sig_iters, pairs_per_iter=8192,
                                edges=edges, disj=disj)
        print(f"[signatures] rank-{cfg.sig_rank} fit heldout_rmse={err:.4f}",
              flush=True)
        if err > 0.15:
            raise SystemExit(f"signature fit rmse {err:.3f} > 0.15 — AGCA "
                             "would run on a broken approximation (R6)")
    return gm, base.processor, tb


def concept_targets(answer: str, tb: TBox, matcher):
    words = answer.lower().split()
    return [cid for _, _, cid in matcher.find(words)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--tbox", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--per-ds", type=int, default=3000)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--sig-rank", type=int, default=64,
                    help="AGCA signature rank r (E12 sweep parameter); the fit must pass the "
                         "0.15 held-out RMSE guard (R6)")
    ap.add_argument("--sig-iters", type=int, default=600)
    ap.add_argument("--region-router", default="",
                    help="v4.0 GROUND-X: path to region_router.pt (E18); recorded in the "
                         "checkpoint config so evaluation builds the image ABox")
    ap.add_argument("--agca-layers", default="10,14,18",
                    help="v4.0 GROUND-X: place after the region layer (e.g. 25,26) "
                         "so entity-aware AGCA sees the ABox at prefill")
    ap.add_argument("--poes-train-off", action="store_true",
                    help="E4 (2026-10-07): train the projection without applying the POES step (pullback only)")
    ap.add_argument("--steer", default="writeback", choices=["writeback", "pullback"],
                    help="v4.0 POES pullback steering vs v2/v3 gated write-back")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--freeze-geo-epochs", type=int, default=1)
    ap.add_argument("--no-omp", action="store_true")
    ap.add_argument("--no-agca", action="store_true")
    ap.add_argument("--no-crd", action="store_true")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--ontology-mode", default="real",
                    choices=["real", "shuffled", "random"])
    ap.add_argument("--init-lora", default=None,
                    help="path to a trained task-LoRA dir; merged into the"
                         " backbone before module training (two-stage"
                         " recipe). Use with --no-lora.")
    ap.add_argument("--caoc", action="store_true",
                    help="v3.0/v3.1 selective ontological correction")
    ap.add_argument("--caoc-mode", default="conf",
                    choices=["conf", "margin", "entropy", "vgdis"],
                    help="conf=v3.0 (down-only, top-1 weight^gamma); "
                         "margin/entropy=v3.1 SOC (non-saturating "
                         "decisiveness, mean-centred amplify+suppress); "
                         "vgdis=v3.2 VGC (text↔vision ontological "
                         "disagreement via κ-signatures)")
    ap.add_argument("--soc-kappa", type=float, default=1.0,
                    help="v3.1 initial decisiveness sharpness (softplus)")
    ap.add_argument("--anchor-router", action="store_true",
                    help="v3.3 LAR: LM-head lexical anchor + low-rank delta "
                         "+ learned abstain; per-position router CE over all "
                         "lexicon mentions in prompt+answer (needs --align)")
    ap.add_argument("--router-rank", type=int, default=64)
    ap.add_argument("--router-scalar-lr", type=float, default=1e-2,
                    help="v3.3.1 LR for the router's null_logit + per-concept bias")
    ap.add_argument("--router-delta-lr", type=float, default=2e-4,
                    help="v3.3.1 LR for the router's low-rank delta A,B")
    ap.add_argument("--route-null-frac", type=float, default=0.25,
                    help="fraction of non-mention positions sampled as "
                         "null-class router targets per sample")
    ap.add_argument("--mention-stoplist", action="store_true",
                    help="v3.5.0: exclude function-word/prompt-word concepts "
                         "from router mention targets (MENTION_STOPLIST)")
    ap.add_argument("--mention-member", action="store_true",
                    help="v3.5.0: Prop-1 membership hinge at every routed "
                         "mention position (not only answer positions)")
    ap.add_argument("--kg-prompts", action="store_true",
                    help="MR-MKG-adapted baseline: prepend retrieved,"
                         " verbalized T-Box facts to every training prompt"
                         " (use with --no-omp --no-agca --no-crd; LoRA on)")
    ap.add_argument("--backbone", default="qwen2_5_vl_7b",
                    choices=["qwen2_5_vl_7b", "llava_1_5_7b"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--align", action="store_true",
                    help="Round-2 semantic alignment: router CE supervision\n                    + all-answer-position box pull (METHODOLOGY 2.0.9)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.per_ds, args.epochs = 8, 1

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = args.device
    gm, processor, tb = build(args, device)
    kg_facts = None
    if args.kg_prompts:
        from ..baselines.kgrag import KgRagQwen, TEMPLATE as KG_TEMPLATE

        class _F:      # retrieval only — reuse KgRagQwen's index/matcher
            pass
        _f = _F()
        from ..eval.extractor import PhraseMatcher, _norm_words
        _f.tb, _f.top_k = tb, 10
        _f.matcher = PhraseMatcher(tb.concepts)
        _f._norm = staticmethod(_norm_words)
        _f._by_concept = {}
        KgRagQwen._index(_f)
        def kg_facts(prompt):
            fs = KgRagQwen._facts(_f, prompt)
            return KG_TEMPLATE.format(facts="\n".join(fs), prompt=prompt) \
                if fs else prompt
    from ..eval.extractor import PhraseMatcher
    matcher = PhraseMatcher(tb.concepts)
    ax = {k: v.to(device) for k, v in tb.tensors().items()}
    mention_trie = build_mention_trie(
        gm.tok, tb.concepts,
        MENTION_STOPLIST if args.mention_stoplist else None) \
        if args.anchor_router else None
    route_gen = torch.Generator().manual_seed(args.seed)

    # from_pretrained loads the backbone in EVAL mode; without train() the
    # backbone's gradient checkpointing never engages (HF gates it on
    # self.training) → full-activation transients of ~24 GB per sample OOM'd
    # deterministically on longer samples, and LoRA dropout was silently
    # off. GROUND modules were already training=True, which is why gate
    # telemetry looked alive while the backbone was not in train mode.
    gm.train()
    data = load_train_mixture(args.per_ds, seed=args.seed)
    print(f"[data] {len(data)} samples", flush=True)

    params = gm.trainable_parameters()
    geo_params = list(gm.manifold.parameters())
    for p in geo_params:
        p.requires_grad_(False)          # frozen for the first E_f epochs
    live = [p for p in params if p.requires_grad]
    if args.anchor_router and gm.omp is not None:
        # v3.3.1: the router's scalar/bias params (b_∅, per-concept bias) and
        # its low-rank delta need their own LR — at 2e-5 they moved ~1e-3 in
        # a full run (lar_s0: null_logit 4.001, bias std 0.002) so the abstain
        # gate never fired at inference (41 routes/img, content-free hubs).
        routers = [gm.omp.router] + ([gm.vis_router] if getattr(gm, "vis_router", None) is not None else [])
        scal = {id(p) for r in routers for p in (r.bias, r.null_logit)}
        delta = {id(p) for r in routers for p in (r.A, r.B)}
        groups = [
            {"params": [p for p in live if id(p) not in scal and id(p) not in delta],
             "lr": args.lr},
            {"params": [p for p in live if id(p) in delta], "lr": args.router_delta_lr},
            {"params": [p for p in live if id(p) in scal], "lr": args.router_scalar_lr,
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(live, lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * math.ceil(len(data) / args.grad_accum)
    warm = max(10, int(0.03 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / warm) * 0.5 *
        (1 + math.cos(math.pi * min(1.0, s / max(total_steps, 1)))))

    from qwen_vl_utils import process_vision_info
    t0, gstep = time.time(), 0
    for ep in range(args.epochs):
        if ep >= args.freeze_geo_epochs:
            for p in geo_params:
                p.requires_grad_(True)
        random.shuffle(data)
        opt.zero_grad(set_to_none=True)
        for bi, s in enumerate(data):
            try:
                # oversized text (MuSLR chains) spikes activations under
                # create_graph past 48 GB — skip rather than risk an OOM
                if kg_facts is not None:
                    s = {**s, "prompt": kg_facts(s["prompt"])}
                n_txt = len(gm.tok.encode(s["prompt"] + s["answer"],
                                          add_special_tokens=False))
                if n_txt > 1500:
                    continue
                if args.backbone == "qwen2_5_vl_7b":
                    msgs = [{"role": "user", "content": [
                        {"type": "image", "image": s["image"],
                         # training-time resolution cap (~≤320 visual
                         # tokens): native-res images OOM under OMP's
                         # create_graph on a 48GB card. Eval keeps native
                         # resolution (E02 setting).
                         "min_pixels": 256 * 28 * 28,
                         "max_pixels": 1024 * 28 * 28},
                        {"type": "text", "text": s["prompt"]}]},
                        {"role": "assistant", "content": s["answer"]}]
                    text = processor.apply_chat_template(msgs,
                                                         tokenize=False)
                    imgs, _ = process_vision_info(msgs)
                    enc = processor(text=[text], images=imgs, padding=True,
                                    return_tensors="pt").to(device)
                else:   # llava-family: fixed 336px, image via processor
                    msgs = [{"role": "user", "content": [
                        {"type": "image"},
                        {"type": "text", "text": s["prompt"]}]},
                        {"role": "assistant", "content": [
                            {"type": "text", "text": s["answer"]}]}]
                    text = processor.apply_chat_template(msgs,
                                                         tokenize=False)
                    enc = processor(images=s["image"].convert("RGB"),
                                    text=text,
                                    return_tensors="pt").to(device)
                if enc["input_ids"].shape[1] > 900:
                    # rare long samples (T≈1000+) spike peak alloc ~+4 GB
                    # and drive allocator fragmentation to the 48 GB
                    # ceiling over ~400 steps (the s0 cascade); ~2-3% of
                    # data, skipped uniformly for every seed
                    continue
                labels = enc["input_ids"].clone()
                # mask everything before the assistant answer
                ans_ids = gm.tok.encode(s["answer"],
                                        add_special_tokens=False)
                labels[:, : labels.shape[1] - len(ans_ids) - 2] = -100
                if args.align:
                    gm._ctx["capture_align"] = True
                out = gm(**enc, labels=labels)
                loss = out.loss
                # L_ground: pull the corrected point into gold-concept boxes
                cids = concept_targets(s["answer"], tb, matcher)
                # v3.7: the legacy objective below pulls EVERY answer position
                # into the FIRST matched concept's box ("A man is holding a
                # red tennis racket" → all 8 tokens → box(man)). Under the
                # anchored mention router the per-mention CE + membership
                # hinge (v3.3/v3.5) supervise true concept spans only, so the
                # legacy loss is disabled there (Suggestion.txt §6).
                if cids and gm.omp is not None and "last_x" in gm._ctx \
                        and not args.anchor_router:
                    from ..geometry import boxes as B
                    cid = torch.tensor(cids[:1], device=device)
                    if args.align and "align_x" in gm._ctx:
                        # Round-2 (2.0.9): pull EVERY answer position into
                        # the gold box, not just the final one — the
                        # one-point pull left the projection→box channel
                        # unformed (CCR 0.0, shuffled ≡ real)
                        n_ans = min(len(ans_ids), 64)
                        x = gm._ctx["align_x"][0, -n_ans:].float()
                    else:
                        x = gm._ctx["last_x"].float()
                    # per-dim mean: raw box energy sums 128 dims and lands
                    # ~O(500) vs L_task ~O(1), so β_g=0.3 made L_ground
                    # dominate ~100x on concept-bearing samples (probe:
                    # lg 278-562). METHODOLOGY 2.0.5.
                    lg = B.box_energy(x, gm.manifold.cen[cid].float(),
                                      gm.manifold.off[cid].float(),
                                      tau=gm.manifold.tau_box).mean() \
                        / gm.manifold.d_e
                    loss = loss + LOSS_W["ground"] * lg.to(loss.dtype)
                    if args.align:
                        # 2.0.12: optimize Prop-1 membership DIRECTLY — hinge
                        # on the min-dim slack vs the certification margin.
                        # After scale matching (2.0.11) step-pass moved 0 →
                        # 0.004; smooth energy alone is too gentle to drive
                        # 128-dim membership.
                        cenx = gm.manifold.cen[cid].float()
                        offx = gm.manifold.off[cid].float()
                        slack = (offx - (x - cenx).abs()).min(-1).values
                        lmem = torch.relu(0.10 - slack).mean()
                        loss = loss + LOSS_W["member"] * lmem.to(loss.dtype)
                    if args.align and "align_hs" in gm._ctx \
                            and not args.anchor_router:
                        # Round-2 router supervision: CE toward the gold
                        # concept at the answer positions — the router was
                        # previously never told what any concept MEANS
                        n_ans = min(len(ans_ids), 64)
                        h_ans = gm._ctx["align_hs"][0, -n_ans:]
                        logits = gm.omp.router.proj(h_ans.float()) \
                            / gm.omp.router.tau
                        tgt = cid.expand(logits.shape[0])
                        lr_ = torch.nn.functional.cross_entropy(logits, tgt)
                        loss = loss + LOSS_W["route"] * lr_.to(loss.dtype)
                if args.anchor_router and args.align \
                        and "align_hs" in gm._ctx and gm.omp is not None:
                    # v3.3 LAR: per-position router CE over N+1 classes
                    # (null = N) at EVERY lexicon mention in prompt+answer
                    # plus a sampled fraction of non-mention positions —
                    # hundreds of supervised positions/sample instead of ≤1.
                    rt = router_targets(enc["input_ids"][0], mention_trie,
                                        gm._ctx["vis_mask"][0],
                                        args.route_null_frac, route_gen
                                        ).to(device)
                    keep = rt != -100
                    if keep.any():
                        hs_all = gm._ctx["align_hs"][0][keep]
                        r = gm.omp.router
                        lg = r.logits(hs_all)                        # [P,N]
                        # NB: must not be named `s` — that shadowed the
                        # sample dict and crashed the OOM-skip diagnostic
                        # (LAR2 t3/t4/sh1 lost, 2026-09-17)
                        _zmarg = (lg.max(-1).values - lg.mean(-1)) \
                            / (lg.std(-1) + 1e-6)
                        # null logit lives on the same standardized scale
                        # as the abstain gate (Eq. 8′b) so CE trains b_∅
                        null_col = (r.null_logit * (lg.std(-1) + 1e-6)
                                    + lg.mean(-1)).unsqueeze(-1)
                        lg2 = torch.cat([lg, null_col], -1)          # [P,N+1]
                        tgt = rt[keep].clone()
                        tgt[tgt < 0] = lg.shape[-1]                  # null id
                        lr_ = torch.nn.functional.cross_entropy(lg2, tgt)
                        loss = loss + LOSS_W["route"] * lr_.to(loss.dtype)
                        if args.mention_member and "align_x" in gm._ctx:
                            # v3.5.0: Prop-1 membership hinge at EVERY
                            # routed mention (not only answer positions) so
                            # a generation's assertions can certify
                            # (CCR ≡ 0 while only answers were pulled).
                            mpos = (rt >= 0).nonzero().squeeze(-1)
                            if mpos.numel():
                                xm = gm._ctx["align_x"][0][mpos].float()
                                cm = rt[mpos]
                                cenm = gm.manifold.cen[cm].float()
                                offm = gm.manifold.off[cm].float()
                                slack_m = (offm - (xm - cenm).abs()
                                           ).min(-1).values
                                lmm = torch.relu(0.10 - slack_m).mean()
                                loss = loss + LOSS_W["member"] * lmm.to(loss.dtype)
                        if bi % (20 * args.grad_accum) == 0:
                            with torch.no_grad():
                                p_m = r.route_p(lg[tgt < lg.shape[-1]]
                                                ).mean().item() \
                                    if (tgt < lg.shape[-1]).any() else -1
                                p_n = r.route_p(lg[tgt == lg.shape[-1]]
                                                ).mean().item() \
                                    if (tgt == lg.shape[-1]).any() else -1
                            print(f"    [lar] mentions={int((tgt<lg.shape[-1]).sum())} "
                                  f"null={int((tgt==lg.shape[-1]).sum())} "
                                  f"p_route(mention)={p_m:.2f} "
                                  f"p_route(null)={p_n:.2f} ce={lr_.item():.3f}",
                                  flush=True)
                # ε geometry maintenance (after unfreeze)
                if ep >= args.freeze_geo_epochs and len(ax["sub"]):
                    j = torch.randint(0, len(ax["sub"]), (256,), device=device)
                    sb = ax["sub"][j]
                    lgeo = gm.manifold.subsumption(sb[:, 0], sb[:, 1]).mean()
                    if len(ax["disj"]):
                        jd = torch.randint(0, len(ax["disj"]), (256,),
                                           device=device)
                        db = ax["disj"][jd]
                        lgeo = lgeo + gm.manifold.disjointness(
                            db[:, 0], db[:, 1]).mean()
                    loss = loss + LOSS_W["geo"] * lgeo.to(loss.dtype)
                (loss / args.grad_accum).backward()
                gm.clear_context()   # don't carry graph refs across samples
                if bi < 400 and bi % 20 == 0:
                    print(f"  [mem sample {bi}] alloc="
                          f"{torch.cuda.memory_allocated()/2**30:.2f}G",
                          flush=True)
            except torch.OutOfMemoryError as oom_e:
                if getattr(main, "_n_oom", 0) < 3:
                    print(f"  [OOM detail] {str(oom_e)[:220]}", flush=True)
                    print(f"  [OOM detail] alloc="
                          f"{torch.cuda.memory_allocated()/2**30:.2f}G "
                          f"reserved={torch.cuda.memory_reserved()/2**30:.2f}G",
                          flush=True)
                opt.zero_grad(set_to_none=True)
                out = enc = labels = loss = None
                gm.clear_context()   # drop graph refs or the OOM is permanent
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                n_oom = getattr(main, "_n_oom", 0) + 1
                main._n_oom = n_oom
                detail = ""
                if n_oom <= 8:   # identify the pathological samples
                    # the skip path must never raise: a co-tenant OOM is
                    # exactly when this runs, and a crash here loses the run
                    try:
                        w, h = s["image"].size
                        detail = (f" | img={w}x{h} prompt[:90]="
                                  f"{str(s['prompt'])[:90]!r} ans[:40]="
                                  f"{str(s['answer'])[:40]!r}")
                    except Exception as de:
                        detail = f" | (sample detail unavailable: {type(de).__name__})"
                print(f"  [OOM step {bi}] skipped (total {n_oom}){detail}",
                      flush=True)
                if n_oom > 500:
                    raise SystemExit(
                        "OOM cascade: >500 skipped steps — training would "
                        "silently see almost no data; aborting (R6)")
                continue
            except Exception as e:
                opt.zero_grad(set_to_none=True)
                gm.clear_context()   # same poisoning risk as the OOM path
                print(f"  [WARN step {bi}] {type(e).__name__}: {e}",
                      flush=True)
                continue
            if not getattr(main, "_hooks_checked", False):
                main._hooks_checked = True
                # R6: a hook that fails every call silently disables the
                # module. Surface it immediately and hard-fail.
                for mod in ("omp", "agca"):
                    err = gm._ctx.get(f"{mod}_err")
                    if err:
                        print(f"[{mod} FIRST ERROR]\n{err}", flush=True)
                    ok = gm._ctx.get(f"{mod}_ok", 0)
                    enabled = getattr(gm, mod) is not None
                    if enabled and not ok:
                        raise SystemExit(
                            f"{mod} produced no successful forward on the "
                            f"first batch — refusing to train a silently "
                            f"degraded model (R6)")
                print(f"[hooks] omp_ok={gm._ctx.get('omp_ok', 0)} "
                      f"agca_ok={gm._ctx.get('agca_ok', 0)}", flush=True)
            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in params if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                gstep += 1
                # trim allocator reserve EVERY optimizer step: variable-length
                # seqs under create_graph fragment the reserve toward the
                # 48 GB ceiling over thousands of samples (probe reserved
                # 28 GB vs trainer 43-48 GB at the same point; every seed
                # eventually cascaded). ~0.4s/step; purely allocator hygiene,
                # no effect on the objective.
                torch.cuda.empty_cache()
                if gstep % 20 == 0:
                    gate = float(gm.omp.gate_running_mean) \
                        if gm.omp is not None else -1.0
                    print(f"ep{ep} step{gstep:5d} loss={float(loss):.4f} "
                          f"gate={gate:.3f} {time.time()-t0:.0f}s", flush=True)

    # R6 terminal guard: a run that skipped its way to the end must not save
    # a checkpoint and exit 0 (the s0 OOM cascade did exactly that)
    min_steps = 2 if args.smoke else int(0.5 * total_steps)
    if gstep < min_steps:
        raise SystemExit(f"only {gstep}/{total_steps} optimizer steps ran "
                         f"(min {min_steps}) — refusing to save checkpoint")
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    save = {"manifold": gm.manifold.state_dict(),
            "cfg": vars(args), "optimizer_steps": gstep}
    if gm.omp is not None:
        save["omp"] = gm.omp.state_dict()
        save["gate_running_mean"] = float(gm.omp.gate_running_mean)
    if gm.agca is not None:
        save["agca"] = gm.agca.state_dict()
        save["vis_router"] = gm.vis_router.state_dict()
        save["signatures"] = gm.signatures.state_dict()
    torch.save(save, out_dir / "ground_modules.pt")
    if not args.no_lora:
        gm.backbone.save_pretrained(str(out_dir / "lora"))
    print("TRAINING COMPLETE", flush=True)
    print(json.dumps({"gate_running_mean": save.get("gate_running_mean")}))


if __name__ == "__main__":
    main()
