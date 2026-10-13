"""V1 direct multimodal definition reasoning (W4): the MLLM sees the image, the user's rules (same oracle-retrieved rule text as KG/Ontology-RAG)
and the question, reasons step by step, and ends with 'Final answer: yes|no'. No threshold, no DEV fitting; TEST only. Greedy decoding.
Models: qwen2_5_vl_7b (bf16) or Qwen2.5-VL-32B-Instruct (OC_VLM32=1, 4-bit NF4). Resumable. Output: ontocontrol/direct_cot{SFX}{_vl32b}.jsonl
with generated text, parsed answer (None if unparseable), tokens generated and seconds."""
import json, os, re, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
W = os.environ["VNEXT_W"]; O = os.environ.get("OC_ODIR") or f"{W}/ontocontrol"; SFX = os.environ.get("OC_SUFFIX", ""); D = os.environ["GROUND_DATA"]
src = open(os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py")).read()
ns = {}; exec(src[src.index("def a(w)"):src.index("def compiled_text")], ns); rules_text, a = ns["rules_text"], ns["a"]
U = json.load(open(f"{O}/user_ontology{SFX}.json"))
from qwen_vl_utils import process_vision_info
if os.environ.get("OC_VLM32"):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct")
    mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
else:
    from ground.models.wrapper import VLM
    v = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, mdl = v.processor, v.model
class _Zips:                                    # V2: images may come from train2014 or val2014 (q["zip"]); default train2014
    def __init__(self, D): self.D, self.z = D, {}
    def read(self, q):
        zn = q.get("zip", "train2014")
        if zn not in self.z: self.z[zn] = zipfile.ZipFile(f"{self.D}/coco/{zn}.zip")
        return self.z[zn].read(f"{zn}/{q['file']}")
ZIPS = _Zips(D)
qs = [json.loads(l) for l in open(f"{O}/test_user{SFX}.jsonl")]
# pre-registered evaluation subset (cost): 800 TEST questions, stratified by (family, conflict), seed 20261012; identical for every method
import random as _rnd, collections as _col
_strata = _col.defaultdict(list)
for _q in qs: _strata[(_q["family"], bool(_q.get("conflict")))].append(_q)
_n = min(800, len(qs)); _sel = []
for _k, _v in sorted(_strata.items()):
    _rr = _rnd.Random(f"subset|{SFX.replace('_lex', '').replace('_neu', '')}|{_k}"); _m = round(_n * len(_v) / len(qs)); _sel += _rr.sample(_v, min(_m, len(_v)))
qs = _sel
json.dump([[q["image_id"], q["category"]] for q in qs], open(f"{O}/direct_cot_subset{SFX}.json", "w"))
out_p = f"{O}/direct_cot{SFX}" + ("_vl32b" if os.environ.get("OC_VLM32") else "") + ".jsonl"
done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
MAXTOK = int(os.environ.get("OC_MAXTOK", 320))
if os.environ.get("OC_RETRY_TRUNC"):   # V1: re-generate ONLY outputs that hit the original 320-token cap, with a larger budget (greedy decoding:
    trunc = {(r["image_id"], r["category"]) for r in map(json.loads, open(out_p)) if r["gen_tokens"] >= 320}   # identical to a full re-run)
    qs = [q for q in qs if (q["image_id"], q["category"]) in trunc]; out_p = out_p.replace(".jsonl", "_retry.jsonl")
    done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
if os.environ.get("OC_SHARD"):   # V2: split the remaining questions across GPUs; shard i of n writes its own file (merged afterwards; greedy -> identical outputs)
    _i, _n = map(int, os.environ["OC_SHARD"].split("/")); qs = [q for k_, q in enumerate(qs) if k_ % _n == _i]; out_p = out_p.replace(".jsonl", f"_shard{_i}.jsonl")
    done |= {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
t0 = time.time()
with open(out_p, "a") as f:
    for k, q in enumerate(qs):
        if (q["image_id"], q["category"]) in done: continue
        img = Image.open(BytesIO(ZIPS.read(q))).convert("RGB"); Q = q["category"]
        ask = f"Is there {a(Q)} in the image?" if U[Q]["family"] in ("F4", "WN", "WNedit", "OI") else (f'Is there an item of the product category "{Q}" in the image?' if U[Q]["family"] == "RETAIL" else f'Is there a "{Q}" in the image?')
        prompt = (" ".join(rules_text(Q, U)) + " " + ask + " Use only the definitions above, even if they differ from the usual meaning of the words. "
                  "Think step by step: list which objects that count as this category are visible in the image, then finish with exactly 'Final answer: yes' or 'Final answer: no'.")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
        inp = proc(text=[text], images=ims, return_tensors="pt").to(mdl.device); t1 = time.time()
        with torch.inference_mode(): o = mdl.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)
        gen = o[0, inp["input_ids"].shape[1]:]; txt = proc.tokenizer.decode(gen, skip_special_tokens=True)
        m = re.findall(r"final answer\s*[:\-]?\s*\**\s*(yes|no)", txt.lower()); ans = (m[-1] == "yes") if m else None
        f.write(json.dumps({"image_id": q["image_id"], "category": Q, "gold": q["gold"], "conflict": q.get("conflict", False), "family": q["family"],
                            "answer": ans, "text": txt, "gen_tokens": int(gen.shape[0]), "seconds": time.time() - t1}) + "\n"); f.flush()
        if (k + 1) % 100 == 0: f.flush(); print(f"{k+1}/{len(qs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
