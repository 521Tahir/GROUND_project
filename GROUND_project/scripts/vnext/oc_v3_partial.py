"""GROUND V3 PartialMix in-context baselines (B1-c-open), frozen before any output on the V3 images exists.
For every PartialMix question the MLLM sees the image and the task's definitions (closed: "consists exactly of"; open: "includes ... and also
other kinds of X that are not listed here"), then:
  binary  : '... Answer yes or no.'                                   -> margin = logsumexp(yes tokens) - logsumexp(no tokens)
  threeway: '... Answer yes, no, or unknown. Answer unknown if ...'   -> logsumexp scores for yes / no / unknown tokens
Models: Qwen2.5-VL-7B (bf16, ground VLM wrapper) or Qwen2.5-VL-32B (OC_VLM32=1, 4-bit NF4). Full forward per prompt, greedy-free scoring.
Resumable; output ontocontrol/v3/partialmix_incontext{_vl32b}.jsonl."""
import json, os, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/{os.environ.get('OC_PM_SET', 'v3')}";   # V5: OC_PM_SET=v5 runs the identical prompts on the V5 benchmark files D = os.environ["GROUND_DATA"]; V32 = bool(os.environ.get("OC_VLM32")); t0 = time.time()
if V32:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct")
    mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
else:
    from ground.models.wrapper import VLM
    v = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, mdl = v.processor, v.model
tok = proc.tokenizer
def first_ids(words): return sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in words})
YS = first_ids(("Yes", "yes", " Yes", " yes", "YES")); NS = first_ids(("No", "no", " No", " no", "NO")); US = first_ids(("Unknown", "unknown", " Unknown", " unknown", "UNKNOWN"))
assert not (set(US) & (set(YS) | set(NS))), "unknown shares a first token with yes/no"
PM = json.load(open(f"{OV}/user_ontology_partialmix.json"))
def obj_def(x):
    d = PM[x]; m = ", ".join(d["members"])
    if d["declared"] == "closed": return f'In this task, the category "{x}" consists exactly of these product types: {m}.'
    return f'In this task, the category "{x}" includes these product types: {m}, and also other kinds of {x} that are not listed here.'
def phrase(ph):
    k = next(iter(ph))
    if k == "has": return f'contains an item of the category "{ph["has"]}"'
    if k == "not": return f'contains no item of the category "{ph["not"]["has"]}"' if "has" in ph["not"] else f"does not satisfy ({phrase(ph['not'])})"
    if k == "and": return ", and ".join(phrase(y) for y in ph["and"])
    return "either " + " or ".join(phrase(y) for y in ph["or"])
def refs(ph, acc):
    k = next(iter(ph))
    if k == "has": acc.append(ph["has"])
    elif k == "not": refs(ph["not"], acc)
    else: [refs(y, acc) for y in ph[k]]
    return acc
def definition(S):
    if not PM[S].get("scene"): return obj_def(S), f'Does this image contain an item of the category "{S}"?'
    xs = []; [xs.append(x) for x in refs(PM[S]["formula"], []) if x not in xs]
    return " ".join([f'In this task, an image shows a "{S}" if and only if it {phrase(PM[S]["formula"])}.'] + [obj_def(x) for x in xs]), f'Does this image show a "{S}"?'
BIN = " Answer yes or no."
TRI = " Answer yes, no, or unknown. Answer unknown if the definitions and the image do not let you decide."
@torch.inference_mode()
def scores(img, text):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
    t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    inp = proc(text=[t], images=ims, return_tensors="pt").to(mdl.device); lg = mdl(**inp).logits[0, -1].float()
    f = lambda ids: float(torch.logsumexp(lg[ids], 0)); return f(YS), f(NS), f(US)
zimg = zipfile.ZipFile(f"{D}/coco/val2014.zip")
out_p = f"{OV}/partialmix_incontext" + ("_vl32b" if V32 else "") + ".jsonl"
done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
qs = [dict(q, _split=sp) for sp in ("dev", "test") for q in (json.loads(l) for l in open(f"{OV}/{sp}_user_partialmix.jsonl"))]
if V32:   # post-hoc VL-32B run: fixed stratified subsets (DEV 500 / TEST 800 by gold state); the 7B confirmatory path is unchanged
    import random, collections
    def _strat(xs, n, seed):
        st = collections.defaultdict(list)
        for x in xs: st[x["gold3"]].append(x)
        return [x for k_, v_ in sorted(st.items()) for x in random.Random(f"{seed}|{k_}").sample(v_, min(len(v_), round(n * len(v_) / len(xs))))]
    qs = _strat([q for q in qs if q["_split"] == "dev"], 500, "pmv32|dev") + _strat([q for q in qs if q["_split"] == "test"], 800, "pmv32|test")
if os.environ.get("OC_SMOKE"): qs = qs[:6]; out_p = out_p.replace(".jsonl", "_smoke.jsonl"); done = set()   # smoke test: 6 DEV questions
cur = None
with open(out_p, "a") as fh:
    for k, q in enumerate(qs):
        if (q["image_id"], q["category"]) in done: continue
        if cur != q["image_id"]: img = Image.open(BytesIO(zimg.read(f"val2014/{q['file']}"))).convert("RGB"); cur = q["image_id"]
        dfn, ask = definition(q["category"]); t1 = time.time()
        yb, nb, _ = scores(img, dfn + " " + ask + BIN); y3, n3, u3 = scores(img, dfn + " " + ask + TRI)
        fh.write(json.dumps({"image_id": q["image_id"], "category": q["category"], "split": q["_split"],
                             "m_bin": yb - nb, "tri": {"yes": y3, "no": n3, "unknown": u3}, "seconds": time.time() - t1}) + "\n"); fh.flush()
        if (k + 1) % 200 == 0: print(f"{k + 1}/{len(qs)} {time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
