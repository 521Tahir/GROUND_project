"""E11 — computational cost (Table XI): batch 1, fixed 20-image COCO probe,
256 output tokens, single GPU. Reports prefill ms, decode ms/token,
tokens/s, peak GPU memory, and wall-clock relative cost (normalized to the
unmodified backbone by the caller/renderer).

The measurement guard refuses to run if another process holds >2 GB on the
target GPU — contended measurements are meaningless (CLAUDE.md E11 note).

  python -m ground.eval.profile_cost --model qwen2_5_vl_7b --exp E11
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
PROMPT = "Please describe this image in detail."


def others_on_gpu() -> int:
    """MiB used by processes other than us on the VISIBLE GPU only.
    (The first version summed compute apps across ALL cards, so the guard
    could never pass on a busy node — HARNESS_CHANGELOG 2026-09-10.)"""
    me = os.getpid()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    uuid = None
    if vis.isdigit():
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid",
             "--format=csv,noheader"], capture_output=True, text=True).stdout
        for ln in out.splitlines():
            idx, u = [x.strip() for x in ln.split(",")]
            if idx == vis:
                uuid = u
                break
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout
    total = 0
    for ln in out.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid, mem = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if pid == me:
            continue
        if uuid is not None and parts[2] != uuid:
            continue
        total += mem
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method-name", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--exp", default="E11")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from .chair import load_chair_annotations

    contended = others_on_gpu()
    if contended > 2048:
        raise SystemExit(f"GPU contended ({contended} MiB by others) — "
                         "E11 requires an idle GPU; requeue later")

    if args.model == "vcd":
        from ..baselines.vcd import VCDQwen
        model = VCDQwen(device=args.device)
        method = args.method_name or "vcd"
    elif args.model == "posthoc_verifier":
        from ..baselines.posthoc import PosthocVerifierQwen
        model = PosthocVerifierQwen(device=args.device)
        method = args.method_name or "posthoc_verifier"
    elif args.model == "opera":      # 2026-09-21 additive: Table XI rows
        from ..baselines.opera import OperaQwen
        model = OperaQwen(device=args.device)
        method = args.method_name or "opera"
    elif args.model == "spin":
        from ..baselines.spin import SpinQwen
        model = SpinQwen(device=args.device)
        method = args.method_name or "spin"
    elif args.model.startswith("mrmkg:"):   # 2026-10-10 additive (vNext efficiency table): same loaders as harness.py
        from ..baselines.mrmkg import MrMkgQwen
        model = MrMkgQwen(args.model.split(":", 1)[1], device=args.device)
        method = args.method_name or "mrmkg"
    elif args.model == "kg_rag":   # 2026-10-12 additive: same loader as harness.py (general T-Box unless GROUND_BASELINE_TBOX is set)
        from ..baselines.kgrag import KgRagQwen
        _tb = os.environ.get("GROUND_BASELINE_TBOX")
        model = KgRagQwen(device=args.device, **({"tbox_path": _tb} if _tb else {}))
        method = args.method_name or "kg_rag"
    elif args.model == "vti":
        from ..baselines.vti import VtiQwen
        model = VtiQwen(device=args.device)
        method = args.method_name or "vti"
    elif args.model == "aod":
        from ..baselines.aod import AodQwen
        model = AodQwen(device=args.device)
        method = args.method_name or "aod"
    elif args.model.startswith("ground:"):
        from ..models.ground_vlm import GroundEval
        model = GroundEval(args.model.split(":", 1)[1], device=args.device)
        method = args.method_name or "ground"
    else:
        from ..models.wrapper import VLM
        model = VLM(args.model, device=args.device)
        method = args.method_name or args.model

    ann = load_chair_annotations(DATA / "coco", n=args.n, seed=0)
    zf = zipfile.ZipFile(DATA / "coco" / "val2014.zip")
    imgs = [Image.open(io.BytesIO(
        zf.read(f"val2014/{a['file_name']}"))).convert("RGB") for a in ann]

    # warmup
    model.generate(imgs[0], PROMPT, max_new_tokens=8)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    walls, toks = [], []
    t_first = []
    for img in imgs:
        t0 = time.perf_counter()
        # first-token latency proxy: 1-token generation
        model.generate(img, PROMPT, max_new_tokens=1)
        torch.cuda.synchronize()
        t_first.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        out = model.generate(img, PROMPT,
                             max_new_tokens=args.max_new_tokens)
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - t1)
        toks.append(len(model.tok.encode(out) if hasattr(model, "tok")
                        else out.split()))
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 2**30   # 2026-10-11 additive: reserved VRAM reported separately from allocated
    n_tok = sum(toks)
    wall = sum(walls)
    # method-added trainable params (GROUND modules; 0 for pure decoders)
    gm = getattr(model, "gm", None)
    # 2026-09-21 fix: gm registers the frozen backbone as a submodule, so
    # gm.parameters() counted the whole 7B model; count GROUND modules only.
    added_params = (sum(p.numel() for n, p in gm.named_parameters()
                        if not n.startswith("backbone."))
                    if gm is not None else 0)
    metrics = {
        "added_params": added_params,
        "prefill_ms": 1000 * sum(t_first) / len(t_first),
        "decode_ms_per_tok": 1000 * (wall - sum(t_first)) / max(n_tok, 1),
        "tokens_per_s": n_tok / wall,
        "peak_mem_gb": peak_gb, "peak_reserved_gb": peak_reserved_gb,
        "wall_s_per_image": wall / len(imgs),
        "n": len(imgs), "max_new_tokens": args.max_new_tokens,
    }
    run_id = f"{args.exp}_{method}_cost_n{len(imgs)}_s0"
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id, "exp": args.exp, "model": method,
                "model_source": args.model, "benchmark": "cost",
                "n": len(imgs), "seed": 0,
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
                "contended_mib_at_start": contended,
                "started": datetime.now(timezone.utc).isoformat(),
                "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")}}
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out_dir / "metrics.sha").write_text(
        hashlib.sha256(blob.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
