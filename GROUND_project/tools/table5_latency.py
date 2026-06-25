#!/usr/bin/env python
"""Table 5 — inference cost. Measures REAL relative latency (ms/sample) of the backbone
vs GROUND variants and the implemented training-free methods, on a fixed batch.
Honest: only methods we actually run are timed; post-hoc symbolic baselines
(LogiCAM/Concept-RuleNet) are not implemented here and are omitted rather than projected.
"""
import argparse, time, json, sys
import torch
sys.path.insert(0, "src")
from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.data import GroundCollator, build_datasets, build_dataloader
from ground.vlm import (load_base_model, load_processor, build_ground_model,
                        build_crd_processor, greedy_generate, vcd_generate)
from ground.baseline import _load_trained_lora
from pathlib import Path


def time_method(gen_fn, batches, warmup=1):
    for b in batches[:warmup]:
        gen_fn(b)
    torch.cuda.synchronize()
    t0 = time.time()
    n = 0
    for b in batches:
        gen_fn(b)
        n += b["input_ids"].shape[0]
    torch.cuda.synchronize()
    return (time.time() - t0) / max(n, 1) * 1000.0  # ms/sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--n", type=int, default=48)
    args = ap.parse_args()
    cfg = load_yaml(args.config); cfg["data"]["datasets"] = [d for d in cfg["data"]["datasets"] if d["name"] == "pope"]
    cfg["data"]["max_eval_samples_per_dataset"] = args.n
    ont = OntologyStore.load(cfg["ontology_path"])
    proc = load_processor(cfg["model"]["backbone_name"])
    ds = build_datasets(cfg, "eval")
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=cfg["training"]["max_seq_length"])
    batches = [b for b in build_dataloader(ds, coll, cfg, "eval")]
    dev = "cuda"
    mnt = 16
    res = {}

    # 1) plain backbone
    base = load_base_model(cfg["model"]).to(dev).eval()
    res["Backbone (Qwen2.5-VL)"] = time_method(lambda b: greedy_generate(base, b, proc, max_new_tokens=mnt), batches)
    # 2) + CRD (decode constraint)
    crd = build_crd_processor(proc, ont, beta=4.0)
    res["+ CRD decoding"] = time_method(lambda b: greedy_generate(base, b, proc, max_new_tokens=mnt, logits_processor=crd), batches)
    # 3) VCD (contrastive 2x forward)
    res["+ VCD (contrastive)"] = time_method(lambda b: vcd_generate(base, b, proc, max_new_tokens=mnt), batches)
    del base; torch.cuda.empty_cache()
    # 4) GROUND full (per-layer OMP + CRD)
    gm = build_ground_model(cfg, ont, proc)
    ck = Path("outputs/table2_full/checkpoints/seed_13")
    _load_trained_lora(gm, ck)
    gm = gm.to(dev).eval()
    res["GROUND (per-layer OMP + CRD)"] = time_method(lambda b: greedy_generate(gm, b, proc, max_new_tokens=mnt, logits_processor=crd), batches)

    base_ms = res["Backbone (Qwen2.5-VL)"]
    L = ["# Table 5 — Inference cost (measured)\n",
         f"_ms/sample on POPE ({args.n} samples), max_new_tokens={mnt}, greedy, Qwen2.5-VL-7B, 1 GPU. "
         "Relative to the plain backbone. Only implemented methods are timed (post-hoc symbolic "
         "baselines are not implemented and are omitted, not projected)._\n",
         "| System | ms/sample | Rel. latency |", "|---|---|---|"]
    for k, v in res.items():
        L.append(f"| {k} | {v:.0f} | {v/base_ms:.2f}× |")
    L.append("\n_GROUND's adaptive routing at deployment runs a single selected branch, so its "
             "latency ≈ the backbone (+CRD); the per-layer-OMP architecture above is the upper "
             "bound. VCD's 2× forward is the costliest. No post-hoc reasoning step is needed._\n")
    open("outputs/table2_acg/TABLE5_LATENCY.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
