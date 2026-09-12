"""OPERA (Huang et al., CVPR 2024, [17]) — Over-trust Penalty and
Retrospection-Allocation decoding, re-implemented on the Qwen2.5-VL
wrapper for Table III/IV baselines.

Mechanism (paper §3, official-repo defaults where published):
  * Beam search (B=5). Each beam tracks last-layer, head-averaged
    self-attention rows of its GENERATED tokens over generated positions.
  * Over-trust penalty: within a local window of the last w generated
    positions, scale attention by σ and take the column-wise product
    (log-domain); φ = max column value ("knowledge-aggregation pattern").
    Beam candidate score = cum-logp + logp(tok) − α·φ.
  * Retrospection-allocation: when a beam's strongest column stays at the
    SAME generated position for ≥ r consecutive steps, decoding restarts
    with the token chosen at that position BANNED there (functionally
    the paper's rollback, implemented as re-decode at re-prefill cost).
  σ=50, α=1, w=10, r=15, B=5, ≤10 rollbacks.

mrope note: every stepped forward passes explicit cache_position and
restores rope_deltas (same fix as VCD — decode lands at position 0
otherwise; HARNESS_CHANGELOG 2026-09-09).
"""
from __future__ import annotations

import torch


class OperaQwen:
    """Harness-compatible: generate(image, prompt, max_new_tokens)."""

    def __init__(self, device: str = "cuda:0", beam: int = 5,
                 sigma: float = 50.0, alpha: float = 1.0, window: int = 10,
                 retro_r: int = 15, max_rollbacks: int = 10):
        from ..models.wrapper import VLM
        self.base = VLM("qwen2_5_vl_7b", device=device)
        self.model = self.base.model
        self.tok = self.base.tok
        self.processor = self.base.processor
        self.device = device
        # attention weights are required at DECODE steps only; eager
        # prefill on native-res images allocates O(T²) (observed 69 GB at
        # T≈11k on AMBER) — so prefill runs under SDPA and the config is
        # flipped to eager just for the stepped decode forwards.
        self._lm_cfg = self.model.model.language_model.config
        self.beam = beam
        self.sigma = sigma
        self.alpha = alpha
        self.window = window
        self.retro_r = retro_r
        self.max_rollbacks = max_rollbacks

    def _prep(self, image, prompt):
        from qwen_vl_utils import process_vision_info
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        imgs, _ = process_vision_info(msgs)
        return self.processor(text=[text], images=imgs, padding=True,
                              return_tensors="pt").to(self.device)

    @torch.no_grad()
    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        inputs = self._prep(image, prompt)
        banned: dict = {}          # generated-position -> {banned tokens}
        text = ""
        for attempt in range(self.max_rollbacks + 1):
            allow = attempt < self.max_rollbacks
            text, retro = self._decode_once(inputs, max_new_tokens, banned,
                                            allow_retro=allow)
            if retro is None:
                return text
            pos, tok = retro
            banned.setdefault(pos, set()).add(tok)
        return text

    def _decode_once(self, inputs, max_new_tokens, banned,
                     allow_retro=True):
        B = self.beam
        inner = self.model.model
        L0 = inputs["input_ids"].shape[1]
        eos = self.tok.eos_token_id

        # batch expansion: [B, ...] tensors repeat along batch dim, but
        # pixel_values is a FLAT patch tensor [n_patches, C] — interleaving
        # it scrambles every image (observed: all-"no" POPE, vision dead).
        # Tile whole tensors instead for the patch-shaped inputs.
        binputs = {}
        for k, v in inputs.items():
            if not torch.is_tensor(v):
                binputs[k] = v
            elif k in ("pixel_values", "pixel_values_videos"):
                binputs[k] = torch.cat([v] * B, 0)
            else:
                binputs[k] = v.repeat_interleave(B, 0)
        self._lm_cfg._attn_implementation = "sdpa"
        out = self.model(**binputs, use_cache=True)
        self._lm_cfg._attn_implementation = "eager"
        past = out.past_key_values
        deltaB = inner.rope_deltas.clone()
        logp0 = torch.log_softmax(out.logits[0, -1].float(), -1)
        for t in banned.get(0, ()):
            logp0[t] = -1e9

        top = torch.topk(logp0, B)
        seqs = [[int(t)] for t in top.indices]
        scores = [float(s) for s in top.values]
        attn_hist = [[] for _ in range(B)]
        col_hist = [[] for _ in range(B)]
        finished = [False] * B

        step = 0
        while step < max_new_tokens - 1:
            cur_len = L0 + step
            toks = torch.tensor([[eos if finished[b] else seqs[b][step]]
                                 for b in range(B)], device=self.device)
            inner.rope_deltas = deltaB
            out = self.model(
                input_ids=toks, past_key_values=past, use_cache=True,
                output_attentions=True,
                cache_position=torch.tensor([cur_len], device=self.device))
            past = out.past_key_values
            logp = torch.log_softmax(out.logits[:, -1].float(), -1)
            att = out.attentions[-1].mean(1)[:, -1, :]     # [B, K]
            gen_att = att[:, L0:]                          # generated keys

            phis = []
            retro = None
            for b in range(B):
                attn_hist[b].append(gen_att[b].float().cpu())
                w = min(self.window, len(attn_hist[b]))
                rows = attn_hist[b][-w:]
                n_cols = len(attn_hist[b][-1])
                lo = max(0, n_cols - w)
                logM = []
                for row in rows:
                    padded = torch.full((n_cols,), 1e-9)
                    padded[: len(row)] = row.clamp_min(1e-9)
                    logM.append(torch.log(self.sigma * padded[lo:]))
                colsum = torch.stack(logM).sum(0)
                phis.append(float(colsum.max().clamp_min(0.0)))
                col_hist[b].append(lo + int(colsum.argmax()))
                h = col_hist[b]
                if allow_retro and not finished[b] \
                        and len(h) >= self.retro_r \
                        and len(set(h[-self.retro_r:])) == 1 \
                        and h[-1] < len(seqs[b]):
                    retro = (h[-1], seqs[b][h[-1]])
            if retro is not None:
                return "", retro

            cand = []
            for b in range(B):
                if finished[b]:
                    cand.append((scores[b], b, eos))
                    continue
                lp = logp[b].clone()
                for t in banned.get(step + 1, ()):
                    lp[t] = -1e9
                tk = torch.topk(lp, 2 * B)
                for s_v, t_i in zip(tk.values, tk.indices):
                    cand.append((scores[b] + float(s_v)
                                 - self.alpha * phis[b], b, int(t_i)))
            cand.sort(key=lambda x: -x[0])
            new = cand[:B]
            order = [b for _, b, _ in new]
            past.reorder_cache(torch.tensor(order, device=self.device))
            seqs = [seqs[b] + [t] for _, b, t in new]
            scores = [s for s, _, _ in new]
            attn_hist = [list(attn_hist[b]) for _, b, _ in new]
            col_hist = [list(col_hist[b]) for _, b, _ in new]
            finished = [finished[b] or t == eos for _, b, t in new]
            step += 1
            if all(finished):
                break

        best = max(range(B), key=lambda b: scores[b] / max(len(seqs[b]), 1))
        ids = [t for t in seqs[best] if t != eos]
        return self.tok.decode(ids, skip_special_tokens=True).strip(), None
