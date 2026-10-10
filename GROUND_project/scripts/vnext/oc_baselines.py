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
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; t0 = time.time()
U = json.load(open(f"{O}/user_ontology.json")); CT = json.load(open(f"{O}/control_ontology.json"))
model = VLM("qwen2_5_vl_7b", device="cuda:0"); tok = model.processor.tokenizer
Y = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); N = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
def a(w): return ("an " if w[0] in "aeiou" else "a ") + w
def rules_text(q, onto, seen=None):
    seen = seen if seen is not None else set()
    if q in seen or q not in onto: return []
    seen.add(q); d = onto[q]; out = []; deps = []
    for r in d["rules"]:
        if r["type"] == "union":
            items = r["of"]; deps += [x for x in items if x in onto and x != q]
            if d["family"] == "F4": out.append(f'Normally, the category "{q}" includes: {", ".join(items)}.')
            else: out.append(f'A "{q}" is any of the following: ' + ", ".join(a(x) if x not in onto else f'a "{x}"' for x in items) + ".")
        elif r["type"] == "remove": out.append(f'In this task, the following do NOT count as "{q}": {", ".join(r["of"])}.')
        elif r["type"] == "add": out.append(f'In this task, the following DO count as "{q}": {", ".join(r["of"])}.')
    for x in deps: out += rules_text(x, onto, seen)
    return out
def compiled_text(q, onto): return f'In this task, "{q}" means any of the following and nothing else: {", ".join(onto[q]["members"])}.'
def margin(img, prompt):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    from qwen_vl_utils import process_vision_info
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    inp = model.processor(text=[text], images=ims, return_tensors="pt").to(model.model.device)
    with torch.inference_mode(): lg = model.model(**inp).logits[0, -1].float()
    return float(torch.logsumexp(lg[Y], 0) - torch.logsumexp(lg[N], 0))
D = os.environ["GROUND_DATA"]; zimg = zipfile.ZipFile(f"{D}/coco/train2014.zip")
for split in ("dev", "test"):
    for kind, onto in (("user", U), ("control", CT)):
        qs = [json.loads(l) for l in open(f"{O}/{split}_{kind}.jsonl")]; out_p = f"{O}/baselines_{split}_{kind}.jsonl"
        done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
        cache_img = {}
        with open(out_p, "a") as out:
            for k, q in enumerate(qs):
                if (q["image_id"], q["category"]) in done: continue
                img = cache_img.get(q["image_id"]) or Image.open(BytesIO(zimg.read(f"train2014/{q['file']}"))).convert("RGB"); cache_img = {q["image_id"]: img}
                Q = q["category"]; ask = f"Is there {a(Q)} in the image? Answer yes or no." if kind == "control" or U.get(Q, {}).get("family") == "F4" else f'Is there a "{Q}" in the image? Answer yes or no.'
                rec = {**q, "m_B0": margin(img, ask), "m_B1_rules": margin(img, " ".join(rules_text(Q, onto)) + " " + ask)}
                if kind == "user": rec["m_B1_compiled"] = margin(img, compiled_text(Q, onto) + " " + ask)
                out.write(json.dumps(rec) + "\n")
                if (k + 1) % 200 == 0: out.flush(); print(f"  {split}/{kind} {k+1}/{len(qs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
