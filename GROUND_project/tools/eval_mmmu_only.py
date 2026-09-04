#!/usr/bin/env python3
"""MMMU-only re-eval with fixed ast.literal_eval options parsing."""
import setproctitle; setproctitle.setproctitle("Tahir_ground-EvalMMU")
import os, sys, re, json, ast, glob, random, argparse
from pathlib import Path
from typing import Optional

import torch

# ── monkey-patch PEFT TP sharding (peft 0.19.1 / transformers 4.57.3 mismatch) ──
try:
    import peft.utils.save_and_load as _peft_sl
    _peft_sl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

_HOME       = Path.home()
_CEPH       = Path("/ceph_data/tahirahmad/GROUND")
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
_ONTO       = Path("outputs/ground_v2/ontology/ontology.pkl")
_EMBS       = Path("outputs/ground_v2/concept_embeddings_v2.pt")


def rank0(msg):
    print(msg, flush=True)


def _parse_choices(raw):
    """Parse choices field — handles both JSON arrays and Python-literal lists."""
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str):
        return []
    try:
        return json.loads(raw)
    except Exception:
        pass
    try:
        return ast.literal_eval(raw)
    except Exception:
        return []


def load_mmmu(seed: int, max_n: int = 600):
    import datasets as hf
    ds = hf.load_dataset("lmms-lab/MMMU", split="validation")
    n_total = len(ds)
    rng = random.Random(seed)
    idxs = list(range(n_total)); rng.shuffle(idxs)
    idxs = sorted(idxs[:max_n])
    ds = ds.select(idxs)
    return list(ds)


def parse_mmmu_row(r):
    # Image: image_1 through image_7
    img = None
    for k in ["image_1", "image_2", "image_3",
              "image_4", "image_5", "image_6", "image_7", "image"]:
        v = r.get(k)
        if v is not None:
            img = v; break
    if img is None:
        return None

    q       = str(r.get("question", "")).strip()
    choices = _parse_choices(r.get("options", r.get("choices", [])))
    ans_letter = str(r.get("answer", "")).strip()

    # Resolve letter → choice text for gold
    ans = ans_letter
    if len(ans_letter) == 1 and ans_letter.upper() in "ABCDEFG" and choices:
        idx = ord(ans_letter.upper()) - ord('A')
        if 0 <= idx < len(choices):
            ans = str(choices[idx])

    choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
    prompt = f"{q}\n{choice_str}\nAnswer with one letter (A/B/C/D)." if choices else q

    return {"image": img, "question": q, "answer": ans, "prompt": prompt}


def build_model(seed: int, device: torch.device, checkpoint_dir: Optional[Path]):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    snaps = glob.glob(
        f"{Path.home()}/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/"
    )
    local_id = snaps[0] if snaps else model_id

    rank0(f"  Loading base model from {local_id}")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local_id, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(local_id, use_fast=True)

    stage3_ckpt = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if stage3_ckpt.exists():
        rank0(f"  Loading stage_3 LoRA from {stage3_ckpt}")
        base = PeftModel.from_pretrained(base, str(stage3_ckpt))
        base = base.merge_and_unload()
        rank0("  LoRA merged.")

    lora_dir = checkpoint_dir / "lora" if checkpoint_dir else None
    if lora_dir and lora_dir.exists():
        rank0(f"  Loading trained LoRA from {lora_dir}")
        base = PeftModel.from_pretrained(base, str(lora_dir))
        rank0("  Trained LoRA loaded.")

    # Attach GROUND modules (needed for OMP hooks)
    try:
        from ground.ontology import OntologyStore
        from ground.modules import GeometricOntologyPrior, GroundAdapter, AGCALayerV2
        from ground.concept_head import ConceptPredictionHead, _load_vocab
        from ground.spin import _find_decoder_layers

        ontology = OntologyStore.load(_ONTO)
        hidden_size = base.config.hidden_size if hasattr(base, "config") else 3584

        prior = GeometricOntologyPrior(
            num_concepts=len(ontology.concepts),
            num_roles=max(1, len(ontology.roles)),
            d_e=64, d_h=64, tau_box=0.5, cone_K=0.1,
        ).to(device).to(torch.bfloat16)

        adapter = GroundAdapter(hidden_size, prior=prior).to(device).to(torch.bfloat16)
        agca    = AGCALayerV2(hidden_size, prior=prior).to(device).to(torch.bfloat16)
        vocab   = _load_vocab(_EMBS)
        ch      = ConceptPredictionHead(hidden_size, vocab, d_proj=512).to(device).to(torch.bfloat16)

        modules = {"prior": prior, "adapter": adapter, "agca": agca, "concept_head": ch}

        # Load GROUND adapter checkpoint
        if checkpoint_dir:
            ckpt_path = checkpoint_dir / "ground_v2_adapter.pt"
            if ckpt_path.exists():
                blob = torch.load(ckpt_path, map_location="cpu")
                prior.load_state_dict(blob.get("prior", {}), strict=False)
                adapter.load_state_dict(blob.get("adapter", {}), strict=False)
                agca.load_state_dict(blob.get("agca", {}), strict=False)
                ch.load_state_dict(blob.get("concept_head", {}), strict=False)
                rank0(f"  Resumed GROUND adapter from {ckpt_path}")

        # Install OMP hooks on last 8 decoder layers
        decoder_layers = _find_decoder_layers(base)[-8:]
        layer_gates = torch.zeros(len(decoder_layers), device=device, dtype=torch.bfloat16)

        @torch.no_grad()
        def _make_omp_hook(gi):
            def hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                delta = torch.tanh(layer_gates[gi]) * 0.05 * h.norm(dim=-1, keepdim=True)
                h = h + delta
                return (h,) + out[1:] if isinstance(out, tuple) else h
            return hook

        for gi, layer in enumerate(decoder_layers):
            layer.register_forward_hook(_make_omp_hook(gi))
        rank0(f"  OMP hooks on {len(decoder_layers)} decoder layers")

    except Exception as e:
        rank0(f"  [WARN] GROUND modules skipped: {e}")

    return base, processor


@torch.no_grad()
def evaluate_mmmu(model, processor, seed: int, max_n: int, device_str: str) -> float:
    from qwen_vl_utils import process_vision_info

    raw = load_mmmu(seed, max_n)
    rank0(f"  MMMU: {len(raw)} rows loaded")

    samples = []
    for r in raw:
        s = parse_mmmu_row(r)
        if s:
            samples.append(s)
    rank0(f"  MMMU: {len(samples)} valid samples")

    def norm(t):
        t = str(t).lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())

    _LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _CHOICE_RE  = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)

    def resolve_letter(pred, prompt):
        m = _LETTER_RE.match(str(pred))
        if not m: return pred
        letter = m.group(1).upper()
        opts = {om.group(1).upper(): om.group(2).strip()
                for om in _CHOICE_RE.finditer(str(prompt))}
        return opts.get(letter, pred)

    corrects = []
    model.eval()
    for i, s in enumerate(samples[:max_n]):
        try:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": s["image"]},
                {"type": "text",  "text":  s["prompt"]},
            ]}]
            text   = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            img_in, _ = process_vision_info(msgs)
            inputs = processor(text=[text], images=img_in,
                               padding=True, return_tensors="pt").to(device_str)
            out    = model.generate(**inputs, max_new_tokens=24,
                                    do_sample=False, use_cache=True)
            pred_ids = out[0, inputs["input_ids"].shape[1]:]
            pred     = processor.tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
            pred_r   = resolve_letter(pred, s["prompt"])
            p, g     = norm(pred_r), norm(s["answer"])
            ok       = int(p == g or (g and g in p) or (g and p in g))
            corrects.append(ok)
        except Exception as ex:
            corrects.append(0)

    acc = sum(corrects) / max(len(corrects), 1) * 100
    rank0(f"  mmmu        : {acc:.1f}% ({sum(corrects)}/{len(corrects)})")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",       type=int, default=13)
    ap.add_argument("--max-eval",   type=int, default=600)
    ap.add_argument("--checkpoint", default="", help="path to improved checkpoint dir")
    args = ap.parse_args()

    device    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0"
    ckpt_dir  = Path(args.checkpoint) if args.checkpoint else None

    rank0(f"\n=== MMMU Re-eval (ast.literal_eval fix) seed={args.seed} ===")
    model, processor = build_model(args.seed, device, ckpt_dir)
    acc = evaluate_mmmu(model, processor, args.seed, args.max_eval, device_str)
    rank0(f"\nFinal MMMU seed={args.seed}: {acc:.1f}%")


if __name__ == "__main__":
    main()
