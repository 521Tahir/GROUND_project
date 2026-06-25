#!/usr/bin/env python
"""Pre-download a model to HF cache so parallel workers can load without lock contention."""
import argparse, sys
from transformers import AutoProcessor

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
args = parser.parse_args()

print(f"Pre-downloading {args.model} ...", flush=True)
try:
    from transformers import LlavaNextForConditionalGeneration
    m = LlavaNextForConditionalGeneration.from_pretrained(args.model, torch_dtype="bfloat16", device_map="cpu")
    del m
    print(f"Done: {args.model}", flush=True)
except Exception as e:
    try:
        from transformers import AutoModelForVision2Seq
        m = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype="bfloat16", device_map="cpu")
        del m
        print(f"Done via Vision2Seq: {args.model}", flush=True)
    except Exception as e2:
        print(f"WARN: {e2}", flush=True)
