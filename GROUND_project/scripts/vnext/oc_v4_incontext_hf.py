"""GROUND-V4 in-context MLLM baselines (scored), HF, one cached image prefix per image. Models (OC_MODEL): qwen7b (Qwen2.5-VL-7B-Instruct) |
qwen3vl8b (Qwen3-VL-8B-Instruct). For every question (DEV + TEST) of every V4 benchmark and every variant:
  B0      name only + question
  B1      three-state semantics + 3 worked examples + definitions in natural language + question           (zero-shot)
  B1f     as B1 plus 3 solved demonstrations from DEV CAL-FIT images (described as text, one per gold state) (3-shot)
two prompt endings are scored on the first answer token: binary (" Answer with one word: yes or no." -> m_bin = lse(yes) - lse(no)) and three-way
(" ... yes, no, or unknown." -> tri = {yes, no, unknown} log-sum-exp scores). Output: ontocontrol/v4/outputs/incontext_<model>_<variant>__<bench>.jsonl."""
import copy, json, os, sys, time, zipfile, hashlib, random, collections
sys_path_dir = __import__("os").path.dirname(__import__("os").path.abspath(__file__)); __import__("sys").path.insert(0, sys_path_dir); import v4_jsonl
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
import v4_prompts as VP
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; OUTD = f"{OV}/outputs"; os.makedirs(OUTD, exist_ok=True); D = os.environ["GROUND_DATA"]; MODEL = os.environ.get("OC_MODEL", "qwen7b")
BENCHES = os.environ.get("OC_BENCHES", "partialmix_h,partialmix_w,partialmix_lvis,bool_v4,count_v4,attr_v4").split(",")
VARIANTS = os.environ.get("OC_VARIANTS", "B0,B1,B1f").split(",")
J = json.load(open(f"{OV}/images.json")); Z = {}
def load_img(i):
    zn = J["zip"][str(i)]
    if zn not in Z: Z[zn] = zipfile.ZipFile(f"{D}/coco/{zn}.zip")
    return Image.open(BytesIO(Z[zn].read(f"{zn}/{J['file'][str(i)]}"))).convert("RGB")
if MODEL == "qwen7b":
    from ground.models.wrapper import VLM
    vv = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = vv.processor, vv.model
else:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct"); M = Qwen3VLForConditionalGeneration.from_pretrained("Qwen/Qwen3-VL-8B-Instruct", torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval(); import v4_fast_patch_embed; v4_fast_patch_embed.install(M)
tok = proc.tokenizer
def first_ids(ws): return sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ws})
YS, NS, US = first_ids(("Yes", "yes", " Yes", " yes", "YES")), first_ids(("No", "no", " No", " no", "NO")), first_ids(("Unknown", "unknown", " Unknown", " unknown", "UNKNOWN"))
VEND = tok.convert_tokens_to_ids("<|vision_end|>")
@torch.inference_mode()
def prefill(img):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    full = proc(text=[text], images=ims, return_tensors="pt").to(M.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
    kw = {k: v for k, v in full.items() if k not in ("input_ids", "attention_mask")}
    out = M(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], use_cache=True, **kw); return (out.past_key_values, P, img)
@torch.inference_mode()
def score(st, prompt):
    past, P, img = st
    t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
    sfx = tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(M.device); S = sfx.shape[1]
    lg = M(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device),
           cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
    f = lambda ids: float(torch.logsumexp(lg[ids], 0)); return f(YS), f(NS), f(US)
ON = {b: json.load(open(f"{OV}/ontology_{'partialmix_h' if b == 'partialmix_w' else b}.json")) for b in BENCHES}
LB = json.load(open(f"{OV}/labels.json")); CALFIT = {i for i in J["dev"] if int(hashlib.sha1(f"v4cal|{i}".encode()).hexdigest(), 16) % 2 == 0}
def disp_name(b, q): return q.get("name") or q["category"]
def demos(b):
    """3 solved demonstrations (one per gold state where available) from DEV CAL-FIT images, described as text."""
    Q = [json.loads(l) for l in open(f"{OV}/dev_{b}.jsonl")]; Q = [q for q in Q if q["image_id"] in CALFIT]; r = random.Random(f"v4demo|{b}"); r.shuffle(Q); out = []
    key = (lambda q: q.get("gold3_world") or q.get("gold3")) if b == "partialmix_w" else (lambda q: q.get("gold3") or ("YES" if q.get("gold") else "NO"))
    for st in ("YES", "NO", "UNKNOWN"):
        q = next((x for x in Q if key(x) == st), None)
        if q is None: continue
        o, names = ON[b]["ontology"], ON[b].get("names", {})
        nm, defs = VP.definitions(o, {**{k: v for k, v in names.items()}, q["category"]: [disp_name(b, q)]}, q["category"])
        vis = ", ".join(LB["coco_labels"][str(q["image_id"])])
        out.append(f"Demonstration. {' '.join(defs)} Visible objects: {vis}. {VP.question(o, q['category'], nm)} Answer: {st}.")
    return "\n".join(out)
DEMO = {b: demos(b) for b in BENCHES if "B1f" in VARIANTS}
def prompt(b, q, variant, ending):
    o, names = ON[b]["ontology"], ON[b].get("names", {})
    nm = disp_name(b, q)
    if variant == "B0": return VP.question(o, q["category"], nm) + ending
    _, defs = VP.definitions(o, {**names, q["category"]: [nm]}, q["category"])
    head = VP.SEMANTICS + "\n" + VP.EXAMPLES + "\n" + (DEMO[b] + "\n" if variant == "B1f" else "")
    return head + "Definitions: " + " ".join(defs) + "\n" + VP.question(o, q["category"], nm) + ending
t0 = time.time()
for b in BENCHES:
    Qs = [dict(json.loads(l), split=sp) for sp in ("dev", "test") for l in open(f"{OV}/{sp}_{b}.jsonl")]
    if os.environ.get("OC_SMOKE"): Qs = Qs[:4]
    by_img = collections.defaultdict(list)
    for q in Qs: by_img[q["image_id"]].append(q)
    for variant in VARIANTS:
        p_ = f"{OUTD}/incontext_{MODEL}_{variant}{'_smoke' if os.environ.get('OC_SMOKE') else ''}__{b}.jsonl"
        done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(v4_jsonl.repair(p_))} if os.path.exists(p_) else set()
        with open(p_, "a") as fh:
            for i, qq in by_img.items():
                todo = [q for q in qq if (i, q["category"]) not in done]
                if not todo: continue
                st = prefill(load_img(i))
                for q in todo:
                    yb, nb, _ = score(st, prompt(b, q, variant, VP.SCORED_2)); y3, n3, u3 = score(st, prompt(b, q, variant, VP.SCORED_3))
                    fh.write(json.dumps({"image_id": i, "category": q["category"], "split": q["split"], "m_bin": yb - nb, "tri": {"yes": y3, "no": n3, "unknown": u3}}) + "\n")
                fh.flush()
        print(b, variant, f"{time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
