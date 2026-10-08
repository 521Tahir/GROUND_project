"""E12 (Table XII): AGCA compatibility-kernel scaling with |C|.
Measures per-call latency and peak memory for dense N×N, sparse-gather,
and rank-r modes at |C| in {1k, 10k, 30k, 100k}. Dense is EXPECTED to
exhaust memory beyond ~1e4 — that failure is the table's point; it is
caught and reported as OOM, not an error."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import torch

RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))

def bench(n, mode, device, reps=10, d=64):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ground.geometry.manifold import ProductManifoldOntology
    from ground.modules.agca import AGCA, ConceptSignatures, exact_kappa_pairs
    torch.manual_seed(0)
    m = ProductManifoldOntology(n, 2, d_e=d, d_h=d, n_subtrees=4,
                                subtree_of=torch.randint(0, 4, (n,))).to(device)
    sig = ConceptSignatures(n, 64).to(device)
    torch.cuda.reset_peak_memory_stats()
    try:
        if mode == "dense":
            t0 = time.perf_counter()
            for _ in range(reps):
                a = torch.arange(n, device=device)
                K = exact_kappa_pairs(m, a.repeat_interleave(n),
                                      a.repeat(n)).view(n, n)  # N^2
                del K
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / reps
        else:
            agca = AGCA(m, sig, mode=("rank" if mode == "rank" else "sparse")).to(device)
            ids_t = torch.randint(0, n, (1, 64, 8), device=device)
            w_t = torch.softmax(torch.randn(1, 64, 8, device=device), -1)
            ids_v = torch.randint(0, n, (1, 256, 4), device=device)
            w_v = torch.softmax(torch.randn(1, 256, 4, device=device), -1)
            agca(ids_t, w_t, ids_v, w_v)      # warmup
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                agca(ids_t, w_t, ids_v, w_v)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / reps
        peak = torch.cuda.max_memory_allocated() / 2**30
        return {"ms": dt * 1000, "peak_gb": peak, "status": "ok"}
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"ms": None, "peak_gb": None, "status": "OOM"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E12")
    ap.add_argument("--d", type=int, default=64, help="box/ball dimension (deployed model: 128)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    grid = {}
    for n in (1000, 10_000, 30_000, 100_000):
        for mode in ("dense", "sparse", "rank"):
            grid[f"{mode}_{n}"] = bench(n, mode, a.device, d=a.d)
            print(n, mode, grid[f"{mode}_{n}"], flush=True)
    run_id = f"{a.exp}_agca_scaling_s0"
    out = RESULTS / a.exp / run_id
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id, "exp": a.exp, "model": "agca_bench",
                "benchmark": "scaling", "n": len(grid), "seed": 0,
                "started": datetime.now(timezone.utc).isoformat(),
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?")}
    blob = json.dumps({"manifest": manifest, "metrics": grid}, indent=1)
    (out / "metrics.json").write_text(blob)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])

if __name__ == "__main__":
    main()
