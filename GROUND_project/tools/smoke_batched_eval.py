#!/usr/bin/env python
"""Verify left-padded BATCHED generation == per-sample generation (correctness)."""
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

import sys, traceback
from ground.config import load_yaml
from ground.data import build_datasets, GroundCollator
from ground.vlm import load_processor, load_base_model, greedy_generate
import torch

cfg = load_yaml("configs/table2_full.yaml")
cfg["data"]["max_eval_samples_per_dataset"] = 8
proc = load_processor(cfg["model"]["backbone_name"], trust_remote_code=True)
model = load_base_model(cfg["model"]); model.to("cuda").eval()
ds = build_datasets(cfg, split_kind="eval")
coll = GroundCollator(proc, model_type=cfg["model"]["backbone_type"], train=False)

samples = [ds[i] for i in range(8)]
# batched (left-padded) generation
batch = coll(samples); batch.pop("meta")
bpreds, _ = greedy_generate(model, batch, proc, max_new_tokens=12)
# per-sample generation
spreds = []
for s in samples:
    b1 = coll([s]); b1.pop("meta")
    p, _ = greedy_generate(model, b1, proc, max_new_tokens=12)
    spreds.append(p[0])

match = sum(int(a.strip() == b.strip()) for a, b in zip(bpreds, spreds))
print(f"\nMATCH {match}/8 (batched vs per-sample)")
for i, (a, b) in enumerate(zip(bpreds, spreds)):
    flag = "OK " if a.strip() == b.strip() else "DIFF"
    print(f"  [{flag}] batched={a!r:30s} single={b!r}")
print("SMOKE_DONE")
