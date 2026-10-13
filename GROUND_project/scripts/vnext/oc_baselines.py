"""OntoControl job 2 (same-backbone baselines, plain Qwen2.5-VL-7B, no GROUND modules): yes/no margin per question for
 B0 'no definitions'          : 'Is there a <Q> in the image? Answer yes or no.'
 B1-rules (KG/Ontology-RAG protocol, oracle retrieval): all user rules needed for Q (recursively), as a user would write them, then the question.
 B1-compiled (ablation that receives GROUND's symbolic compilation): 'In this task, a "<Q>" means any of: <members>.' then the question.
Control ontology questions: B0 and B1-rules."""
import json, os, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.wrapper import VLM
W = os.environ["VNEXT_W"]; O = os.environ.get("OC_ODIR") or f"{W}/ontocontrol"; t0 = time.time()   # OC_ODIR: V2 data directory
SFX = os.environ.get("OC_SUFFIX", ""); U = json.load(open(f"{O}/user_ontology{SFX}.json")); CT = json.load(open(f"{O}/control_ontology{SFX}.json"))
if os.environ.get("OC_VLM32"):     # V1: Qwen2.5-VL-32B-Instruct, 4-bit NF4 (disclosed), same prompts and margin
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    class _VM: pass
    model = _VM(); model.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct")
    model.model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
else:
    model = VLM("qwen2_5_vl_7b", device="cuda:0")
tok = model.processor.tokenizer
Y = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); N = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
def a(w): return ("an " if w[0] in "aeiou" else "a ") + w
def rules_text(q, onto, seen=None):
    # OC_RULE_STYLE (V1 language stress suite): orig | para (paraphrased templates) | shuf (member order permuted) |
    #   verbose (an unrelated category's rules appended as a distractor) | neg (exclusions phrased as negated statements)
    import os as _o, random as _r
    ST = _o.environ.get("OC_RULE_STYLE", "orig"); top = seen is None
    seen = seen if seen is not None else set()
    if q in seen or q not in onto: return []
    seen.add(q); d = onto[q]; out = []; deps = []
    def order(items):
        items = list(items)
        if ST == "shuf": _r.Random("shuf|" + q).shuffle(items)
        return items
    for r in d["rules"]:
        if r["type"] in ("union", "wordnet"):
            items = order(r["of"]); deps += [x for x in items if x in onto and x != q]
            if d["family"] in ("F4", "WNedit"):
                out.append((f'Ordinarily, "{q}" covers: ' if ST == "para" else f'Normally, the category "{q}" includes: ') + ", ".join(items) + ".")
            else:
                lst = ", ".join(a(x) if x not in onto else f'a "{x}"' for x in items)
                out.append((f'Count something as a "{q}" if it is any one of these: {lst}.' if ST == "para" else f'A "{q}" is any of the following: {lst}.'))
        elif r["type"] == "remove":
            if ST == "neg": out += [f'In this task, {a(x)} is never a "{q}".' for x in order(r["of"])]
            elif ST == "para": out.append(f'For this task, "{q}" excludes: {", ".join(order(r["of"]))}.')
            else: out.append(f'In this task, the following do NOT count as "{q}": {", ".join(order(r["of"]))}.')
        elif r["type"] == "attribute":   # V1 stress set only: a condition outside the supported fragment, rendered as a user would write it
            out.append(f'A "{q}" is any {r["of"][0]} that is {r["attr"]}.')
        elif r["type"] == "add":
            out.append((f'For this task, also treat these as "{q}": ' if ST == "para" else f'In this task, the following DO count as "{q}": ') + ", ".join(order(r["of"])) + ".")
    for x in deps: out += rules_text(x, onto, seen)
    if top and ST == "verbose":
        others = sorted(k for k in onto if k not in seen and onto[k]["family"] in ("F1", "OI", "WN"))
        if others:
            o = _r.Random("verbose|" + q).choice(others); out += rules_text(o, onto, set(seen))
    return out
def compiled_text(q, onto):
    import os as _o, random as _r
    ST = _o.environ.get("OC_RULE_STYLE", "orig"); m = list(onto[q]["members"])
    if ST == "shuf": _r.Random("shuf|" + q).shuffle(m)
    if ST == "para": return f'For this question, the category "{q}" consists exactly of: {", ".join(m)}.'
    return f'In this task, "{q}" means any of the following and nothing else: {", ".join(m)}.'
import copy
from qwen_vl_utils import process_vision_info
VEND = tok.convert_tokens_to_ids("<|vision_end|>"); _cache = {"key": None}
@torch.inference_mode()
def margin_full(img, prompt):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    inp = model.processor(text=[text], images=ims, return_tensors="pt").to(model.model.device)
    lg = model.model(**inp).logits[0, -1].float(); return float(torch.logsumexp(lg[Y], 0) - torch.logsumexp(lg[N], 0))
@torch.inference_mode()
def margin(img, prompt, key=None):
    """image prefix encoded once per image (exact for the plain backbone); suffix = question text + generation prompt."""
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if _cache["key"] != key:
        ims, _ = process_vision_info(msgs); full = model.processor(text=[text], images=ims, return_tensors="pt").to(model.model.device)
        P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
        out = model.model(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
        _cache.update(key=key, past=out.past_key_values, P=P)
    sfx = tok(text.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.model.device); S = sfx.shape[1]; P = _cache["P"]
    lg = model.model(input_ids=sfx, past_key_values=copy.deepcopy(_cache["past"]), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
    return float(torch.logsumexp(lg[Y], 0) - torch.logsumexp(lg[N], 0))
class _Zips:                                    # V2: images may come from train2014 or val2014 (q["zip"]); default train2014
    def __init__(self, D): self.D, self.z = D, {}
    def read(self, q):
        zn = q.get("zip", "train2014")
        if zn not in self.z: self.z[zn] = zipfile.ZipFile(f"{self.D}/coco/{zn}.zip")
        return self.z[zn].read(f"{zn}/{q['file']}")
D = os.environ["GROUND_DATA"]; ZIPS = _Zips(D)
_q0 = json.loads(open(f"{O}/dev_user{SFX}.jsonl").readline()); _im = Image.open(BytesIO(ZIPS.read(_q0))).convert("RGB")
for _p in ("Is there a dog in the image? Answer yes or no.", " ".join(rules_text(_q0["category"], U)) + ' Is there a "x" in the image? Answer yes or no.'):
    print("EQUIV-CHECK full %.4f cached %.4f" % (margin_full(_im, _p), margin(_im, _p, "chk")), flush=True)
for split in ("dev", "test"):
    for kind, onto in ((("user", U),) if os.environ.get("OC_USER_ONLY") else (("user", U), ("control", CT))):
        qs = [json.loads(l) for l in open(f"{O}/{split}_{kind}{SFX}.jsonl")]
        if os.environ.get("OC_SUBSET"):     # V1 pre-registered subsets (identical to oc_direct_cot.py): TEST 800, DEV 500, stratified by (family, conflict)
            import random as _rnd, collections as _col
            _strata = _col.defaultdict(list)
            for _q in qs: _strata[(_q["family"], bool(_q.get("conflict")))].append(_q)
            _n = min(800 if split == "test" else 500, len(qs)); _sel = []
            for _k, _v in sorted(_strata.items()):
                _seed = f"subset|{SFX.replace('_lex', '').replace('_neu', '')}|{_k}" if split == "test" else f"devsubset|{SFX.replace('_lex', '').replace('_neu', '')}|{_k}"
                _rr = _rnd.Random(_seed); _m = round(_n * len(_v) / len(qs)); _sel += _rr.sample(_v, min(_m, len(_v)))
            qs = _sel
        out_p = f"{O}/baselines_{split}_{kind}{SFX}" + ("" if os.environ.get("OC_RULE_STYLE", "orig") == "orig" else "_st" + os.environ["OC_RULE_STYLE"]) + ("_vl32b" if os.environ.get("OC_VLM32") else "") + ("_strong" if os.environ.get("OC_STRONG") else "") + ".jsonl"
        done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
        cache_img = {}
        with open(out_p, "a") as out:
            for k, q in enumerate(qs):
                if (q["image_id"], q["category"]) in done: continue
                img = cache_img.get(q["image_id"]) or Image.open(BytesIO(ZIPS.read(q))).convert("RGB"); cache_img = {q["image_id"]: img}
                Q = q["category"]; ask = f"Is there {a(Q)} in the image? Answer yes or no." if kind == "control" or U.get(Q, {}).get("family") in ("F4", "WN", "WNedit") else f'Is there a "{Q}" in the image? Answer yes or no.'
                if U.get(Q, {}).get("family") == "RETAIL":     # V2 Retail: real product-category names
                    ask = f'Is there an item of the product category "{Q}" in the image? Answer yes or no.'
                if os.environ.get("OC_STRONG"):   # V1 (post preliminary review): instruction-strengthened in-context prompt, applied to B1 and B1-c alike
                    ask = (f'Use only the definition given above, even if it differs from the usual meaning of the word "{Q}". Check each kind of object that counts as "{Q}" '
                           f'under this definition, and answer yes if and only if at least one of them is visible. ') + ask
                K = q["image_id"]; rec = dict(q)
                for _f, _p in (("B0", ask), ("B1_rules", " ".join(rules_text(Q, onto)) + " " + ask)) + ((("B1_compiled", compiled_text(Q, onto) + " " + ask),) if kind == "user" else ()):
                    torch.cuda.synchronize(); _t = time.time(); rec["m_" + _f] = margin(img, _p, K); torch.cuda.synchronize(); rec["s_" + _f] = time.time() - _t   # V1 W4/W5: wall seconds (instrumentation only)
                out.write(json.dumps(rec) + "\n")
                if (k + 1) % 200 == 0: out.flush(); print(f"  {split}/{kind} {k+1}/{len(qs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
