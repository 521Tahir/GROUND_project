"""GROUND V2: plain Qwen2.5-VL-7B leaf evidence on the fresh held-out images (no GROUND component), with per-stage timing (M8).
For every image in OC_IMAGES (images.json: dev/test ids + file names, COCO split OC_ZIP): margin log P(yes) - log P(no) for
'Is there a/an <leaf> in the image? Answer yes or no.' for all 80 COCO leaves (identical prompt to the V1 plain-Qwen evidence), using one image
prefill whose KV cache is reused for every leaf question. Timings per image (GPU-synchronised): image load (zip read + decode), preprocessing
(processor), prefill, mean per-leaf query, and peak memory. Output: OC_OUT (jsonl, resumable)."""
import copy, json, os, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.wrapper import VLM
from qwen_vl_utils import process_vision_info
D = os.environ["GROUND_DATA"]; ZN = os.environ.get("OC_ZIP", "val2014"); J = json.load(open(os.environ["OC_IMAGES"])); out_p = os.environ["OC_OUT"]
t_load0 = time.time(); model = VLM("qwen2_5_vl_7b", device="cuda:0"); torch.cuda.synchronize(); T_MODEL_LOAD = time.time() - t_load0
tok = model.processor.tokenizer; proc = model.processor
Y = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); N = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: LEAVES = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
def a(w): return ("an " if w[0] in "aeiou" else "a ") + w
VEND = tok.convert_tokens_to_ids("<|vision_end|>"); zf = zipfile.ZipFile(f"{D}/coco/{ZN}.zip")
done = {json.loads(l)["image_id"] for l in open(out_p)} if os.path.exists(out_p) else set()
imgs = [(i, J["file"][str(i)], sp) for sp in ("dev", "test") for i in J[sp]]
with open(out_p, "a") as f, torch.inference_mode():
    for k, (iid, fn, sp) in enumerate(imgs):
        if iid in done: continue
        torch.cuda.synchronize(); t0 = time.time(); img = Image.open(BytesIO(zf.read(f"{ZN}/{fn}"))).convert("RGB"); t1 = time.time()
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": f"Is there {a(LEAVES[0])} in the image? Answer yes or no."}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
        full = proc(text=[text], images=ims, return_tensors="pt").to(model.model.device); torch.cuda.synchronize(); t2 = time.time()
        P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
        out = model.model(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
        past = out.past_key_values; torch.cuda.synchronize(); t3 = time.time(); m = {}
        for c in LEAVES:
            t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": f"Is there {a(c)} in the image? Answer yes or no."}]}], tokenize=False, add_generation_prompt=True)
            sfx = tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.model.device); S = sfx.shape[1]
            lg = model.model(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
            m[c] = float(torch.logsumexp(lg[Y], 0) - torch.logsumexp(lg[N], 0))
        torch.cuda.synchronize(); t4 = time.time()
        f.write(json.dumps({"image_id": iid, "split": sp, "m": m, "t_load": t1 - t0, "t_preprocess": t2 - t1, "t_prefill": t3 - t2, "t_leaf_mean": (t4 - t3) / len(LEAVES),
                            "image_tokens": int(P), "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "model_load_s": T_MODEL_LOAD}) + "\n"); f.flush()
        if (k + 1) % 25 == 0: print(f"{k+1}/{len(imgs)} {time.time()-t_load0:.0f}s", flush=True)
print("DONE", time.time() - t_load0)
