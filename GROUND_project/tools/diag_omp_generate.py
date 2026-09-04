#!/usr/bin/env python3
"""Quick verify: OMP hooks with ont_inject_ln fix no longer corrupt generate()."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

import torch
from peft import PeftModel
from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import _ensure_image
from qwen_vl_utils import process_vision_info
from datasets import load_dataset

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
device = "cuda:0"

print("Loading model ...", flush=True)
cfg = load_yaml("configs/ground_v2_improved.yaml")
proc = load_processor(cfg["model"]["backbone_name"])
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
emb_path = Path(cfg.get("concept_embeddings_path", ""))
concept_emb = None
if emb_path.exists():
    raw = torch.load(emb_path, map_location="cpu")
    concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw
ont = OntologyStore.load(cfg["ontology_path"])
model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

ckpt_dir = CKPT_ROOT / "rigorous_s13"
adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
if adapter_pt.is_dir(): adapter_pt = adapter_pt / "ground_v2_adapter.pt"
model.load_ground(adapter_pt, strict=False)
model.base_model = PeftModel.from_pretrained(model.base_model, str(ckpt_dir / "lora"))
crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
model.set_crd_buffers(crd_proc)
model = model.to(device).eval()

# One okvqa sample
ds = load_dataset("Multimodal-Fatima/OK-VQA_train", split="train", streaming=True)
sample = next(iter(ds))
img = _ensure_image(sample["image"])
q   = sample.get("question", "What is in the image?")
answers = sample.get("answers", ["unknown"])
gold = answers[0] if isinstance(answers, list) else str(answers)
print(f"Q: {q}  Gold: {gold}", flush=True)

msgs = [{"role": "user", "content": [{"type":"image","image":img},{"type":"text","text":q}]}]
text_inp = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
img_in, _ = process_vision_info(msgs)
inp = proc(text=[text_inp], images=img_in, padding=True, return_tensors="pt").to(device)

for label, ref_mode in [("OMP DISABLED", True), ("OMP ENABLED", False)]:
    model._reference_mode = ref_mode
    with torch.no_grad():
        out = model.base_model.generate(**inp, max_new_tokens=16, do_sample=False,
                                        output_scores=True, return_dict_in_generate=True)
    model._reference_mode = False
    gen_seq = out.sequences
    new_ids = gen_seq[:, inp["input_ids"].shape[1]:]
    pred = tok.decode(new_ids[0], skip_special_tokens=True).strip()
    # logit stats
    with torch.no_grad():
        model._reference_mode = ref_mode
        lout = model.base_model(**inp, return_dict=True).logits[0, -1, :]
        model._reference_mode = False
    p = torch.softmax(lout.float(), -1)
    top1_tok = tok.decode([lout.argmax().item()])
    print(f"\n[{label}]", flush=True)
    print(f"  pred = {repr(pred)}", flush=True)
    print(f"  max_prob={p.max():.4f}  max_logit={lout.max():.2f}  top1={repr(top1_tok)}", flush=True)

print("\nDONE", flush=True)
