#!/usr/bin/env python3
"""gen_multistage_preds.py — Generate JSONL predictions from a GROUND v2 multistage
stage_6 checkpoint (LoRA + all GROUND modules from train_ground_multistage.py).

Outputs:
  outputs/table2_extended/preds_ground_v2_multistage_s{seed}.jsonl

Schema identical to gen_improved_preds.py:
  {method, seed, dataset, sample_id, prompt, answer, prediction, confidence, log_probs}

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/gen_multistage_preds.py \\
      --seed 13 --checkpoint /ceph_data/.../multistage_s13/stage_6
"""
import os, sys, json, ast, re, glob, random, argparse, math
from pathlib import Path
from typing import Optional

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import peft.utils.save_and_load as _peft_sl
    _peft_sl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.nn.functional as F

_CEPH      = Path("/ceph_data/tahirahmad/GROUND")
_OUT_BASE  = Path("outputs/table2_extended")
MAX_SAMP   = 600
MAX_NEW    = 24

# ── Data loading (reuse from gen_improved_preds) ────────────────────────────

def _parse_list(raw):
    if isinstance(raw, list): return raw
    if not isinstance(raw, str): return []
    try: return json.loads(raw)
    except Exception: pass
    try: return ast.literal_eval(raw)
    except Exception: return []


def _load_ds(name: str, seed: int, max_n: int) -> list:
    import datasets as hf
    LOADERS = {
        "pope":       ("lmms-lab/POPE",                  None, "test"),
        "aokvqa":     ("HuggingFaceM4/A-OKVQA",          None, "validation"),
        "okvqa":      ("Multimodal-Fatima/OK-VQA_train", None, "train"),
        "gqa":        ("vikhyatk/gqa",                   None, "val_balanced"),
        "scienceqa":  ("lmms-lab/ScienceQA-IMG",         None, "train"),
        "mmmu":       ("lmms-lab/MMMU",                  None, "validation"),
        "muslr":      ("Aiden0526/MuSLR",                None, "train"),
    }
    hf_id, cfg, split = LOADERS[name]
    kw = {"split": split}
    if cfg: kw["name"] = cfg
    try:
        ds = hf.load_dataset(hf_id, **kw)
        rng = random.Random(seed)
        idxs = list(range(len(ds))); rng.shuffle(idxs)
        return list(ds.select(sorted(idxs[:max_n])))
    except Exception as e:
        print(f"  [WARN] {name}: {e}")
        return []


def _parse_row(r: dict, ds: str) -> Optional[dict]:
    try:
        if ds == "mmmu":
            img = None
            for k in ["image_1","image_2","image_3","image_4","image_5","image_6","image_7","image"]:
                v = r.get(k)
                if v is not None: img = v; break
        else:
            img = r.get("image")
        if img is None: return None

        if ds == "gqa":
            qa = r.get("qa", [])
            if not qa: return None
            q   = str(qa[0].get("question", "")).strip()
            ans = str(qa[0].get("answer", "")).strip()
            if not q or not ans: return None
            return dict(image=img, question=q, answer=ans, prompt=q)

        q   = str(r.get("question", "")).strip()
        ans = r.get("answer", r.get("answers", ""))
        if isinstance(ans, list): ans = ans[0] if ans else ""
        ans = str(ans).strip()

        choices = _parse_list(r.get("options" if ds == "mmmu" else "choices", []))

        if ds == "aokvqa":
            idx = r.get("correct_choice_idx", 0)
            ans = choices[idx] if isinstance(idx, int) and idx < len(choices) else ans
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)."
        elif ds == "scienceqa":
            try:
                idx = int(ans)
                if choices and 0 <= idx < len(choices): ans = str(choices[idx])
            except (ValueError, TypeError): pass
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
        elif ds == "mmmu":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDEFG":
                idx = ord(ans.upper()) - ord('A')
                if choices and 0 <= idx < len(choices): ans = str(choices[idx])
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
        elif ds == "muslr":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDE":
                idx = ord(ans.upper()) - ord('A')
                if choices and 0 <= idx < len(choices): ans = str(choices[idx])
            ctx = str(r.get("context", r.get("full_context", ""))).strip()
            if choices:
                cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                qtxt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)."
            else:
                qtxt = q + " Answer True or False."
            prompt = (ctx + "\n" + qtxt if ctx else qtxt)
        elif ds == "pope":
            prompt = q + " Answer yes or no."
        else:
            prompt = q

        return dict(image=img, question=q, answer=ans, prompt=prompt)
    except Exception:
        return None


# ── Model loading ────────────────────────────────────────────────────────────

def build_model(seed: int, checkpoint: Path, device: torch.device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    snaps = glob.glob(
        f"{Path.home()}/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/"
    )
    local_id = snaps[0] if snaps else model_id

    print(f"  Loading base model …")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local_id, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(local_id, use_fast=True)

    # Load LoRA from multistage stage_6
    lora_dir = checkpoint / "lora"
    if lora_dir.exists():
        print(f"  Loading multistage LoRA from {lora_dir} …")
        base = PeftModel.from_pretrained(base, str(lora_dir))
    else:
        print(f"  [WARN] No lora/ dir in {checkpoint}, using base model")

    base.eval()
    return base, processor


# ── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_sample(model, processor, sample: dict, device_str: str) -> dict:
    from qwen_vl_utils import process_vision_info
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": sample["image"]},
        {"type": "text",  "text":  sample["prompt"]},
    ]}]
    text   = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_in, _ = process_vision_info(msgs)
    inputs = processor(text=[text], images=img_in,
                       padding=True, return_tensors="pt").to(device_str)

    out = model.generate(
        **inputs, max_new_tokens=MAX_NEW, do_sample=False,
        use_cache=True, return_dict_in_generate=True, output_scores=True,
    )
    seq     = out.sequences[0]
    new_ids = seq[inputs["input_ids"].shape[1]:]
    pred    = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    log_probs = []
    for step_idx, tok_id in enumerate(new_ids.tolist()):
        if step_idx >= len(out.scores): break
        lp = float(F.log_softmax(out.scores[step_idx][0].float(), dim=-1)[tok_id].item())
        log_probs.append(lp)
    confidence = math.exp(sum(log_probs) / max(len(log_probs), 1)) if log_probs else 0.5
    return dict(prediction=pred, confidence=confidence, log_probs=log_probs)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",       type=int, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--datasets",   nargs="+",
                    default=["pope","aokvqa","okvqa","gqa","scienceqa","mmmu","muslr"])
    ap.add_argument("--max-n",      type=int, default=MAX_SAMP)
    ap.add_argument("--outdir",     default=str(_OUT_BASE))
    args = ap.parse_args()

    ckpt   = Path(args.checkpoint)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"preds_ground_v2_multistage_s{args.seed}.jsonl"

    print(f"\n=== gen_multistage_preds  seed={args.seed}  ckpt={ckpt} ===")
    model, processor = build_model(args.seed, ckpt, device)

    with open(out_path, "w") as fout:
        for ds in args.datasets:
            print(f"\n  [{ds}] loading …")
            raw     = _load_ds(ds, args.seed, args.max_n)
            samples = [s for r in raw if (s := _parse_row(r, ds)) is not None]
            print(f"  [{ds}] {len(samples)} samples")

            correct = 0
            for i, s in enumerate(samples):
                try:
                    res = run_sample(model, processor, s, "cuda:0")
                except Exception:
                    res = dict(prediction="", confidence=0.5, log_probs=[])

                record = dict(
                    method="ground_v2_multistage", seed=args.seed,
                    dataset=ds, sample_id=i,
                    prompt=s["prompt"], answer=s["answer"], **res,
                )
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

                pred_n = re.sub(r"[^\w\s]", " ", res["prediction"].lower()).strip()
                ans_n  = re.sub(r"[^\w\s]", " ", s["answer"].lower()).strip()
                if pred_n == ans_n or (ans_n and ans_n in pred_n):
                    correct += 1
                if (i + 1) % 100 == 0:
                    print(f"    {i+1}/{len(samples)}  acc={correct/(i+1)*100:.1f}%")

            acc = correct / max(len(samples), 1) * 100
            print(f"  [{ds}] DONE  acc={acc:.1f}%  n={len(samples)}")

    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
