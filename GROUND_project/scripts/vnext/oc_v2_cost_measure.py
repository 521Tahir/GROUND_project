"""M8: measured end-to-end workloads (not composed totals). One process per model on an exclusive card (exclusive_card marker), GPU-synchronised
wall clock; 20 fresh held-out images (val2014, ontocontrol/v2/images.json DEV list) and the o1 ontology (29 categories, questions = the o1 DEV
question set restricted to these images' categories, i.e. realistic mixes). Every timing includes everything the method needs after model load:
image read + decode + preprocessing + prefill + queries + decisions. Model loading is timed separately.
Workloads (per image unless stated):
  W1  one ontology, one question            GROUND-ONTO (sequential leaves) | B1-c 7B | direct CoT 7B (1,024 tok)
  W2  one ontology, 10 questions             GROUND-ONTO (union of needed leaves, cached) | B1-c 7B
  W3  5 ontologies x 10 questions            GROUND-ONTO (evidence reused across ontologies) | B1-c 7B
  W4  30 ontology versions x 10 questions    GROUND-ONTO warm (decisions only + evidence for new leaves) | B1-c 7B (re-ask every version)
  W5  cold vs warm cache                     GROUND-ONTO all-80-leaf cache build vs a query on a warm cache
  W6  partial cache (half of the needed leaves cached)
  W7  newly introduced leaf                  one extra leaf query on a warm image
  W9  large Boolean expression               decision time for a 20-leaf non-unate formula (CPU, exact semantics)
  VL-32B: model load; B1-c with the image prefill INCLUDED for 1 and for 10 questions per image.
Output: ontocontrol/v2/COST_MEASURED.json"""
import copy, json, os, sys, time, zipfile, random
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"]); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V2/code")
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]; J = json.load(open(f"{O}/v2/images.json"))
IMGS = J["dev"][:20]; zf = zipfile.ZipFile(f"{D}/coco/val2014.zip")
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: LEAVES = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
U = json.load(open(f"{O}/user_ontology.json")); CATS = sorted(U)
def a(w): return ("an " if w[0] in "aeiou" else "a ") + w
def sync(): torch.cuda.synchronize()
RES = {"images": len(IMGS), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "note": "exclusive card; timings are wall-clock seconds per image unless stated"}
def load_img(i): return Image.open(BytesIO(zf.read(f"val2014/{J['file'][str(i)]}"))).convert("RGB")
class Runner:
    def __init__(self, big=False):
        sync(); t0 = time.time()
        if big:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
            self.proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct")
            self.m = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        else:
            from ground.models.wrapper import VLM
            v = VLM("qwen2_5_vl_7b", device="cuda:0"); self.proc, self.m = v.processor, v.model
        sync(); self.load_s = time.time() - t0; tok = self.proc.tokenizer; self.tok = tok
        self.Y = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); self.N = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
        self.VEND = tok.convert_tokens_to_ids("<|vision_end|>")
    @torch.inference_mode()
    def prefill(self, img):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
        full = self.proc(text=[text], images=ims, return_tensors="pt").to(self.m.device); P = int((full["input_ids"][0] == self.VEND).nonzero()[-1]) + 1
        out = self.m(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
        return (out.past_key_values, P, img)
    @torch.inference_mode()
    def ask(self, st, prompt):
        past, P, img = st
        t_ = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
        sfx = self.tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.m.device); S = sfx.shape[1]
        lg = self.m(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
        return float(torch.logsumexp(lg[self.Y], 0) - torch.logsumexp(lg[self.N], 0))
    @torch.inference_mode()
    def cot(self, img, prompt, n=1024):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
        inp = self.proc(text=[text], images=ims, return_tensors="pt").to(self.m.device); o = self.m.generate(**inp, max_new_tokens=n, do_sample=False); return int(o.shape[1] - inp["input_ids"].shape[1])
def timed(fn):
    sync(); t = time.time(); r = fn(); sync(); return time.time() - t, r
B1C = lambda q: f'In this task, "{q}" means any of the following and nothing else: {", ".join(U[q]["members"])}. Is there a "{q}" in the image? Answer yes or no.'
R7 = Runner(False); RES["load_7b_s"] = R7.load_s; rng = random.Random("cost"); per = {k: [] for k in ("W1_onto", "W1_b1c", "W1_cot", "W2_onto", "W2_b1c", "W3_onto", "W3_b1c", "W4_onto_warm", "W4_b1c", "W5_cold_all80", "W5_warm_query", "W6_partial", "W7_new_leaf")}
from ground_onto.compiler import Compiler; from ground_onto.decide import decide, leaf_decision
COMP = Compiler({k: {"rules": v["rules"]} for k, v in U.items()}, LEAVES)
for i in IMGS:
    qs = rng.sample(CATS, 10); q1 = qs[0]
    # W1
    per["W1_onto"].append(timed(lambda: [R7.ask(st, f"Is there {a(c)} in the image? Answer yes or no.") for st in [R7.prefill(load_img(i))] for c in U[q1]["members"]])[0])
    per["W1_b1c"].append(timed(lambda: [R7.ask(st, B1C(q1)) for st in [R7.prefill(load_img(i))]])[0])
    per["W1_cot"].append(timed(lambda: R7.cot(load_img(i), B1C(q1).replace(" Answer yes or no.", " Think step by step, then finish with exactly 'Final answer: yes' or 'Final answer: no'.")))[0])
    need = sorted({c for q in qs for c in U[q]["members"]})
    per["W2_onto"].append(timed(lambda: [R7.ask(st, f"Is there {a(c)} in the image? Answer yes or no.") for st in [R7.prefill(load_img(i))] for c in need])[0])
    per["W2_b1c"].append(timed(lambda: [R7.ask(st, B1C(q)) for st in [R7.prefill(load_img(i))] for q in qs])[0])
    # W3: 5 ontologies (o1 + 4 renamed/edited variants share leaves): evidence for the union once, decisions per ontology on CPU
    need5 = sorted(set(need) | set(rng.sample(LEAVES, 10)))
    per["W3_onto"].append(timed(lambda: [R7.ask(st, f"Is there {a(c)} in the image? Answer yes or no.") for st in [R7.prefill(load_img(i))] for c in need5])[0])
    per["W3_b1c"].append(timed(lambda: [R7.ask(st, B1C(q)) for st in [R7.prefill(load_img(i))] for q in qs * 5])[0])
    # W5 cold all-80 cache, warm query
    t_cold, dec_scores = timed(lambda: {c: R7.ask(st, f"Is there {a(c)} in the image? Answer yes or no.") for st in [R7.prefill(load_img(i))] for c in LEAVES})
    per["W5_cold_all80"].append(t_cold); dec = {c: leaf_decision(1 / (1 + 2.718281828 ** (-s)), 0.5) for c, s in dec_scores.items()}
    per["W5_warm_query"].append(timed(lambda: [decide(COMP, q, dec) for q in qs])[0] / len(qs))
    # W4: 30 versions x 10 questions, warm cache: decisions only (CPU) ; B1-c re-asks every version
    per["W4_onto_warm"].append(timed(lambda: [decide(COMP, q, dec) for _ in range(30) for q in qs])[0])
    per["W4_b1c"].append(timed(lambda: [R7.ask(st, B1C(q)) for st in [R7.prefill(load_img(i))] for _ in range(30) for q in qs])[0])
    # W6 partial cache: half of the needed leaves missing -> prefill + the missing half
    half = need[::2]; per["W6_partial"].append(timed(lambda: [R7.ask(st, f"Is there {a(c)} in the image? Answer yes or no.") for st in [R7.prefill(load_img(i))] for c in half])[0])
    # W7 new leaf on a warm image: prefill (KV not kept between sessions) + one leaf
    per["W7_new_leaf"].append(timed(lambda: [R7.ask(st, "Is there a kite in the image? Answer yes or no.") for st in [R7.prefill(load_img(i))]])[0])
RES["per_image_7b"] = {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in per.items()}
RES["peak_mem_7b_gb"] = torch.cuda.max_memory_allocated() / 1e9
# W9 large Boolean formula, exact semantics, CPU
import itertools
f20 = {"and": [{"or": [{"leaf": c} for c in LEAVES[k:k + 4]]} for k in range(0, 20, 4)] + [{"not": {"or": [{"leaf": LEAVES[0]}, {"leaf": LEAVES[21]}]}}]}
from ground_onto.decide import eval3
from ground_onto.semantics import U as UU, T as TT, F as FF
dd = {c: rng.choice([TT, FF, UU]) for c in LEAVES}; t = time.time()
for _ in range(200): eval3(f20, dd, "exact")
RES["W9_bool20_exact_ms"] = 1000 * (time.time() - t) / 200
del R7; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
# VL-32B in context with prefill INCLUDED
R32 = Runner(True); RES["load_vl32b_s"] = R32.load_s; p32 = {"b1c_1q": [], "b1c_10q": []}
for i in IMGS[:10]:
    qs = rng.sample(CATS, 10)
    p32["b1c_1q"].append(timed(lambda: [R32.ask(st, B1C(qs[0])) for st in [R32.prefill(load_img(i))]])[0])
    p32["b1c_10q"].append(timed(lambda: [R32.ask(st, B1C(q)) for st in [R32.prefill(load_img(i))] for q in qs])[0])
RES["per_image_vl32b"] = {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in p32.items()}; RES["peak_mem_vl32b_gb"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(RES, open(f"{O}/v2/COST_MEASURED.json", "w"), indent=1); print(json.dumps(RES, indent=1))
