"""V5 cost micro-benchmark: leaf evidence queries over one cached image prefix, sequential (V3: one suffix forward per leaf, with a deep copy of
the KV cache per query) versus BATCHED (all leaf suffixes of a request in one forward over the prefix expanded along the batch axis; right
padding; logits read at each row's last real token). Checks that batched margins equal sequential margins (|diff| < 1e-2 in bf16) and
reports seconds per image for 80 leaves and for 13 leaves (the mean proof-guided query count of the V3 report), plus prefill and an
in-context B1-c suffix question for reference. 20 V3 DEV images, GPU-synchronised wall clock, exclusive GPU. Output: ontocontrol/v5/BATCHBENCH.json"""
import copy, json, os, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import numpy as np, torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers.cache_utils import DynamicCache
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v3"; D = os.environ["GROUND_DATA"]
J = json.load(open(f"{OV}/images.json")); IMGS = J["dev"][:int(os.environ.get("OC_N", "20"))]; zf = zipfile.ZipFile(f"{D}/coco/val2014.zip")
COCO = sorted(c["name"] for c in json.loads(zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip").read("annotations/instances_val2014.json"))["categories"])
def load_img(i): return Image.open(BytesIO(zf.read(f"val2014/{J['file'][str(i)]}"))).convert("RGB")
def a_(w): return ("an " if w[0] in "aeiou" else "a ") + w
def sync(): torch.cuda.synchronize()
from ground.models.wrapper import VLM
v = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = v.processor, v.model; tok = proc.tokenizer
YS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); NS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
VEND = tok.convert_tokens_to_ids("<|vision_end|>"); PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
LQ = lambda c: f"Is there {a_(c)} in the image? Answer yes or no."
@torch.inference_mode()
def prefill(img):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    full = proc(text=[text], images=ims, return_tensors="pt").to(M.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
    out = M(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
    return (out.past_key_values, P, img)
def suffix_ids(img, prompt):
    t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
    return tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False)["input_ids"]
@torch.inference_mode()
def ask_seq(st, prompt):
    past, P, img = st; sfx = torch.tensor([suffix_ids(img, prompt)], device=M.device); S = sfx.shape[1]
    lg = M(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
    return float(torch.logsumexp(lg[YS], 0) - torch.logsumexp(lg[NS], 0))
def expand_cache(past, B):
    """prefix KV cache expanded along the batch axis (one copy for all B rows instead of one deep copy per query)."""
    new = DynamicCache()
    for layer in range(len(past)):
        k, v_ = past[layer]; new.update(k.expand(B, *k.shape[1:]).contiguous(), v_.expand(B, *v_.shape[1:]).contiguous(), layer)
    return new
@torch.inference_mode()
def ask_batch(st, prompts, chunk=40):
    past, P, img = st; out = []
    for s in range(0, len(prompts), chunk):
        ids = [suffix_ids(img, p) for p in prompts[s:s + chunk]]; B = len(ids); S = max(map(len, ids))
        x = torch.full((B, S), PAD, dtype=torch.long, device=M.device); am = torch.zeros(B, P + S, dtype=torch.long, device=M.device); am[:, :P] = 1; last = []
        for r, seq in enumerate(ids): x[r, :len(seq)] = torch.tensor(seq, device=M.device); am[r, P:P + len(seq)] = 1; last.append(len(seq) - 1)
        rd = M.model.rope_deltas if hasattr(M.model, 'rope_deltas') and M.model.rope_deltas is not None else torch.zeros(1, 1, device=M.device)
        pos = (torch.arange(P, P + S, device=M.device) + rd.reshape(-1)[0]).view(1, 1, S).expand(3, B, S)   # explicit mRoPE positions: text continuation of the cached prefix for every row
        lg = M(input_ids=x, past_key_values=expand_cache(past, B), attention_mask=am, position_ids=pos, cache_position=torch.arange(P, P + S, device=M.device), use_cache=True).logits.float()
        for r, l in enumerate(last): out.append(float(torch.logsumexp(lg[r, l, YS], 0) - torch.logsumexp(lg[r, l, NS], 0)))
    return out
def timed(fn):
    sync(); t = time.perf_counter(); r = fn(); sync(); return time.perf_counter() - t, r
R = {k: [] for k in ("prefill", "seq80", "batch80", "seq13", "batch13", "b1c_suffix", "deepcopy")}; maxdiff = 0.0; rng = np.random.default_rng(0)
B1C = 'In this task, "wug" means any of the following and nothing else: chair, couch, bench. Is there a "wug" in the image? Answer yes or no.'
for k, i in enumerate(IMGS):
    img = load_img(i); dt, st = timed(lambda: prefill(img)); R["prefill"].append(dt)
    dt, a = timed(lambda: [ask_seq(st, LQ(c)) for c in COCO]); R["seq80"].append(dt)
    dt, b = timed(lambda: ask_batch(st, [LQ(c) for c in COCO])); R["batch80"].append(dt); maxdiff = max(maxdiff, max(abs(x - y) for x, y in zip(a, b)))
    sub = list(rng.choice(COCO, 13, replace=False))
    dt, _ = timed(lambda: [ask_seq(st, LQ(c)) for c in sub]); R["seq13"].append(dt)
    dt, _ = timed(lambda: ask_batch(st, [LQ(c) for c in sub])); R["batch13"].append(dt)
    dt, _ = timed(lambda: ask_seq(st, B1C)); R["b1c_suffix"].append(dt)
    dt, _ = timed(lambda: copy.deepcopy(st[0])); R["deepcopy"].append(dt)
    print(i, {k_: round(v_[-1], 3) for k_, v_ in R.items()}, "maxdiff", round(maxdiff, 4), flush=True)
summ = {k: {"median": float(np.median(v)), "mean": float(np.mean(v)), "p95": float(np.percentile(v, 95))} for k, v in R.items()}
OUT = {"images": len(IMGS), "max_abs_margin_diff_batch_vs_seq": maxdiff, "summary_seconds": summ, "raw": R, "gpu": torch.cuda.get_device_name(0)}
os.makedirs(f"{W}/ontocontrol/v5", exist_ok=True); json.dump(OUT, open(f"{W}/ontocontrol/v5/BATCHBENCH.json", "w"), indent=1); print(json.dumps(summ, indent=1))
