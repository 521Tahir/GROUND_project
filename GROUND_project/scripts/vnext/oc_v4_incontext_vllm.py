"""GROUND-V4 in-context baselines with Qwen2.5-VL-32B-Instruct (bf16, vLLM, tensor parallel over the job's GPUs), generation-based.
Prompts are exactly those of oc_v4_incontext_hf.py (v4_prompts: three-state semantics + 3 worked examples + definitions; B1f adds 3 solved
DEV CAL-FIT demonstrations). Variants (OC_VARIANTS):
  B1, B1f   direct answer, greedy, <= 8 tokens: three-state benchmarks end with " Answer with one word: yes, no, or unknown.", Bool-V4 with
            " Answer with one word: yes or no."
  cot       B1 + "Think step by step ..." + the final-answer line instruction, greedy, 2,048 tokens (PartialMix-H and Bool-V4 only)
Answers parsed by the first word (direct) or the last 'Final answer: ...' line (cot); anything else -> UNPARSED (counted wrong).
Output: ontocontrol/v4/outputs/vl32b_<variant>__<bench>.jsonl {image_id, category, split, answer, gen_tokens}. Resumable."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import v4_vllm_guard; v4_vllm_guard.install()
sys_path_dir = __import__("os").path.dirname(__import__("os").path.abspath(__file__)); __import__("sys").path.insert(0, sys_path_dir); import v4_jsonl
import hashlib, json, os, random, re, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
import v4_prompts as VP
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; OUTD = f"{OV}/outputs"; os.makedirs(OUTD, exist_ok=True); D = os.environ["GROUND_DATA"]
BENCHES = os.environ.get("OC_BENCHES", "partialmix_h,partialmix_w,partialmix_lvis,bool_v4,count_v4,attr_v4").split(",")
VARIANTS = os.environ.get("OC_VARIANTS", "B1,B1f,cot").split(","); SMOKE = bool(os.environ.get("OC_SMOKE"))
J = json.load(open(f"{OV}/images.json")); Z = {}
def load_img(i):
    zn = J["zip"][str(i)]
    if zn not in Z: Z[zn] = zipfile.ZipFile(f"{D}/coco/{zn}.zip")
    return Image.open(BytesIO(Z[zn].read(f"{zn}/{J['file'][str(i)]}"))).convert("RGB")
ON = {b: json.load(open(f"{OV}/ontology_{'partialmix_h' if b == 'partialmix_w' else b}.json")) for b in BENCHES}
LB = json.load(open(f"{OV}/labels.json")); CALFIT = {i for i in J["dev"] if int(hashlib.sha1(f"v4cal|{i}".encode()).hexdigest(), 16) % 2 == 0}
def disp_name(b, q): return q.get("name") or q["category"]
def demos(b):   # identical to oc_v4_incontext_hf.demos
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
def prompt(b, q, variant, ending):   # identical to oc_v4_incontext_hf.prompt (variant "cot" uses the B1 text)
    o, names = ON[b]["ontology"], ON[b].get("names", {}); nm = disp_name(b, q)
    _, defs = VP.definitions(o, {**names, q["category"]: [nm]}, q["category"])
    head = VP.SEMANTICS + "\n" + VP.EXAMPLES + "\n" + (DEMO[b] + "\n" if variant == "B1f" else "")
    return head + "Definitions: " + " ".join(defs) + "\n" + VP.question(o, q["category"], nm) + ending
COT_END = {False: " Think step by step about which defined categories are visible, then " + VP.ANSWER_3[0].lower() + VP.ANSWER_3[1:],
           True: " Think step by step about which defined categories are visible, then " + VP.ANSWER_2[0].lower() + VP.ANSWER_2[1:]}
FINAL = re.compile(r"final answer\s*[:：]\s*\**\s*(yes|no|unknown)\b", re.I)
def parse_direct(t, binary):
    m = re.match(r"\W*(yes|no|unknown)\b", t.strip(), re.I)
    if not m: return None
    a = m.group(1).upper(); return None if (binary and a == "UNKNOWN") else a
def parse_cot(t, binary):
    m = FINAL.findall(t); a = m[-1].upper() if m else None
    return None if (a is None or (binary and a == "UNKNOWN")) else a
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
HF = "Qwen/Qwen2.5-VL-32B-Instruct"; proc = AutoProcessor.from_pretrained(HF)
llm = LLM(model=HF, tensor_parallel_size=int(os.environ.get("OC_TP", "2")), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0, disable_custom_all_reduce=True, enforce_eager=True,
          limit_mm_per_prompt={"image": 1}, enable_prefix_caching=True)
def req(img, text):
    t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}], tokenize=False, add_generation_prompt=True)
    return {"prompt": t, "multi_modal_data": {"image": img}}
t0 = time.time()
for b in BENCHES:
    binary = b == "bool_v4"
    Qs = [dict(json.loads(l), split=sp) for sp in ("dev", "test") for l in open(f"{OV}/{sp}_{b}.jsonl")]
    if SMOKE: Qs = Qs[:4]
    Qs.sort(key=lambda q: q["image_id"])
    for variant in VARIANTS:
        if variant == "cot" and b not in ("partialmix_h", "bool_v4"): continue
        p_ = f"{OUTD}/vl32b_{variant}{'_smoke' if SMOKE else ''}__{b}.jsonl"
        done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(v4_jsonl.repair(p_))} if os.path.exists(p_) else set()
        todo = [q for q in Qs if (q["image_id"], q["category"]) not in done]; CH = 512 if variant != "cot" else 256
        sp = SamplingParams(temperature=0.0, max_tokens=2048 if variant == "cot" else 8)
        with open(p_, "a") as fh:
            for s in range(0, len(todo), CH):
                chunk = todo[s:s + CH]; imgs = {}
                for q in chunk:
                    if q["image_id"] not in imgs: imgs[q["image_id"]] = load_img(q["image_id"])
                end = COT_END[binary] if variant == "cot" else (VP.SCORED_2 if binary else VP.SCORED_3)
                outs = llm.generate([req(imgs[q["image_id"]], prompt(b, q, "B1" if variant == "cot" else variant, end)) for q in chunk], sp, use_tqdm=False)
                for q, o in zip(chunk, outs):
                    t = o.outputs[0].text; a = parse_cot(t, binary) if variant == "cot" else parse_direct(t, binary)
                    fh.write(json.dumps({"image_id": q["image_id"], "category": q["category"], "split": q["split"], "answer": a or "UNPARSED",
                                         "gen_tokens": len(o.outputs[0].token_ids), **({"tail": t[-300:]} if variant == "cot" else {})}) + "\n")
                fh.flush(); print(b, variant, f"{s + len(chunk)}/{len(todo)}", f"{time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
