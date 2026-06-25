#!/usr/bin/env python
"""Smoke-test VCD and SPIN generation paths on a few samples."""
import sys, traceback
from pathlib import Path
from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.data import build_datasets, build_dataloader, GroundCollator
from ground.vlm import load_processor, load_base_model, vcd_generate, greedy_generate
from ground.spin import SpinHeadSuppressor
import torch

cfg = load_yaml("configs/table2.yaml")
cfg["data"]["max_eval_samples_per_dataset"] = 2
proc = load_processor(cfg["model"]["backbone_name"], trust_remote_code=True)
model = load_base_model(cfg["model"])
model.to("cuda").eval()
ds = build_datasets(cfg, split_kind="eval")
coll = GroundCollator(proc, model_type=cfg["model"]["backbone_type"], train=False)
dl = build_dataloader(ds, coll, cfg, split_kind="eval")
batch = next(iter(dl))
batch.pop("meta")

print("=== VCD ===", flush=True)
try:
    preds, confs = vcd_generate(model, batch, proc, max_new_tokens=12)
    print("VCD preds:", preds, flush=True)
except Exception:
    traceback.print_exc()

print("=== SPIN ===", flush=True)
try:
    spin = SpinHeadSuppressor(model, image_token_id=int(cfg["ground"]["image_token_id"]),
                              suppress_frac=0.25, last_layers=12)
    print("layers found:", spin.layers is not None, len(spin.layers) if spin.layers is not None else 0, flush=True)
    with spin.apply(batch):
        preds, confs = greedy_generate(model, batch, proc, max_new_tokens=12)
    print("SPIN preds:", preds, flush=True)
except Exception:
    traceback.print_exc()
print("SMOKE_DONE", flush=True)
