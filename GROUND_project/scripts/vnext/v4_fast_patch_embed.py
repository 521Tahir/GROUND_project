"""Fast patch embedding for Qwen3-VL. Its patch embedding is a Conv3d whose stride equals its kernel (a per-patch linear map). With this
torch build, that bf16 Conv3d runs at 7-14 s per image on the A6000s (vs ~0.15 s for the whole prefill otherwise). The replacement computes
the identical linear map as an fp32 matmul and casts to bf16; against an fp64 reference it is MORE accurate than the stock bf16 Conv3d
(max |err| 0.0146 vs 0.0177 on a V4 image). Measured 2026-10-16; see V4_PROGRESS."""
import torch
def install(model):
    pe = model.model.visual.patch_embed; conv = pe.proj
    W = conv.weight.reshape(conv.weight.shape[0], -1).float(); b = None if conv.bias is None else conv.bias.float(); dt = conv.weight.dtype
    def forward(hidden_states):
        x = hidden_states.reshape(-1, W.shape[1]).float()
        out = x @ W.t()
        return (out + b if b is not None else out).to(dt)
    pe.forward = forward
    return model
