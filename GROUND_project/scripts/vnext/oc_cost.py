"""Per-question cost of GROUND-ONTO vs in-context baselines (reviewer request), measured in ONE process on the same 20 TEST images so the relative
comparison is fair even on a shared card (co-tenant memory is recorded). Times (GPU-synchronised, bf16, batch 1):
  prefill            : image prefix up to <|vision_end|> (shared by every method)
  leaf               : one cached-prefix yes/no query (GROUND-ONTO evidence unit); per-image evidence = leaf x leaves needed
  B1 question        : one cached-prefix query with the compiled definition in context (B1-compiled; KG-RAG is the same cost with longer text)
Per-question cost is reported for GROUND-ONTO amortised over the questions asked of that image (as in OntoControl) and for one ontology vs N ontologies.
Output: ontocontrol/COST_PER_QUESTION.json"""
import copy, json, os, sys, time, zipfile, subprocess, statistics as st
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.ground_vlm import GroundEval
from qwen_vl_utils import process_vision_info
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]
model = GroundEval(os.environ["GROUND_CKPT"] + "/gx23_s0", device="cuda:0"); gm = model.gm; bb = gm.backbone; proc = model.processor; tok = proc.tokenizer
VEND = tok.convert_tokens_to_ids("<|vision_end|>")
U = json.load(open(f"{O}/user_ontology.json")); qs = [json.loads(l) for l in open(f"{O}/test_user.jsonl")]
by = {}
for q in qs: by.setdefault(q["image_id"], []).append(q)
imgs = sorted(by)[:20]; zimg = zipfile.ZipFile(f"{D}/coco/train2014.zip")
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
def sync(): torch.cuda.synchronize()
@torch.inference_mode()
def run(img, qlist):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Is there a cat in the image? Answer yes or no."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    sync(); t0 = time.perf_counter()
    full = proc(text=[text], images=ims, return_tensors="pt").to(bb.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
    gm.set_batch_context(full["input_ids"][:, :P]); gm._ctx["grid_thw"] = full["image_grid_thw"][0].tolist(); gm._ctx["prompt"] = None
    out = bb(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
    sync(); pre = time.perf_counter() - t0; past = out.past_key_values
    def q1(prompt):
        t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
        sfx = tok(t.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(bb.device); S = sfx.shape[1]
        gm._ctx["vis_mask"] = torch.zeros(1, S, dtype=torch.bool, device=bb.device)
        sync(); t1 = time.perf_counter()
        bb(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=bb.device), cache_position=torch.arange(P, P + S, device=bb.device), use_cache=True)
        sync(); return time.perf_counter() - t1
    needed = sorted({m for q in qlist for m in U[q["category"]]["members"]})
    leaf = [q1(f"Is there a {c} in the image? Answer yes or no.") for c in needed]
    b1 = [q1(f'In this task, "{q["category"]}" means any of the following and nothing else: {", ".join(U[q["category"]]["members"])}. Is there a "{q["category"]}" in the image? Answer yes or no.') for q in qlist]
    return pre, leaf, b1, len(needed), len(qlist)
res = []
for k, iid in enumerate(imgs):
    img = Image.open(BytesIO(zimg.read(f"train2014/{by[iid][0]['file']}"))).convert("RGB")
    if k == 0: run(img, by[iid])      # warm-up
    pre, leaf, b1, nl, nq = run(img, by[iid]); res.append({"prefill_s": pre, "leaf_s_mean": st.mean(leaf), "leaves": nl, "b1_s_mean": st.mean(b1), "questions": nq})
gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.strip()
agg = {k: st.mean(r[k] for r in res) for k in res[0]}
onto_per_image = agg["prefill_s"] + agg["leaf_s_mean"] * agg["leaves"]; b1_per_q = agg["prefill_s"] + agg["b1_s_mean"]      # B1 without cross-question prefix reuse
b1_per_q_shared = agg["b1_s_mean"] + agg["prefill_s"] / agg["questions"]
out = {"n_images": len(res), "mean": agg, "onto_evidence_per_image_s": onto_per_image, "onto_per_question_s": onto_per_image / agg["questions"],
       "b1_per_question_s_no_reuse": b1_per_q, "b1_per_question_s_prefix_shared": b1_per_q_shared,
       "onto_per_question_N_ontologies": {n: onto_per_image / (agg["questions"] * n) for n in (1, 2, 5, 10)}, "gpu_memory_used_mb_at_end": gpu}
json.dump(out, open(f"{O}/COST_PER_QUESTION.json", "w"), indent=1); print(json.dumps(out, indent=1))
