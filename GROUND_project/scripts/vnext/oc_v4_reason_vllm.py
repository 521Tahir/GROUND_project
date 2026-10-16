"""GROUND-V4 REASONING-ONLY baselines (vLLM, bf16, tensor parallel over the job's GPUs). The LLM gets NO image: it gets GROUND-V4's own
certified-tier leaf decisions as text (ontocontrol/v4/leaf_decisions_v4.json, written by GROUND_V4/evaluation/v4_export_decisions.py), or the
gold COCO labels (OC_EVID=oracle: the oracle-leaves upper bound), plus the shared three-state semantics, three worked examples and the
definitions (v4_prompts.py, fixed before any baseline output). Generation with a final-answer line; answers parsed by the last
'Final answer: YES|NO|UNKNOWN' line (anything else -> UNPARSED, counted wrong).
  OC_MODEL   qwen3_32b (thinking) | r1_32b (DeepSeek-R1-Distill-Qwen-32B) | qwen25_32b (Qwen2.5-32B-Instruct, no thinking)
  OC_PROMPT  corrected (open-world evidence statement) | original (earlier closed-world statement) | corrected_cot (exploratory: corrected + step-by-step instruction)
  OC_SC      number of samples (1 = greedy; >1 = self-consistency, temperature 0.6 / top-p 0.95, per-request seed = sample index)
  OC_MAXTOK  generation budget (default 6144; >= 4096 thinking tokens)
Questions: PartialMix-H DEV CAL-CONF + TEST (and PartialMix-W with OC_BENCHES). Output: ontocontrol/v4/outputs/
reason[_sc]_<model>_<prompt>[_oracle]__<bench>.jsonl with {image_id, category, split, samples: [...], answer (first sample), n_tokens}; raw
text tails on Ceph (OC_RAW_DIR). Resumable."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import v4_vllm_guard; v4_vllm_guard.install()
sys_path_dir = __import__("os").path.dirname(__import__("os").path.abspath(__file__)); __import__("sys").path.insert(0, sys_path_dir); import v4_jsonl
import hashlib, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_prompts as VP
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; OUTD = f"{OV}/outputs"; os.makedirs(OUTD, exist_ok=True)
MODEL = os.environ.get("OC_MODEL", "qwen3_32b"); PROMPT = os.environ.get("OC_PROMPT", "corrected"); SC = int(os.environ.get("OC_SC", "5"))
EVID = os.environ.get("OC_EVID", "ground"); MAXTOK = int(os.environ.get("OC_MAXTOK", "6144"))
BENCHES = os.environ.get("OC_BENCHES", "partialmix_h").split(",")
RAWD = os.environ.get("OC_RAW_DIR", "/ceph_data/tahirahmad/GROUND_v2/logs/v4/reason_raw"); os.makedirs(RAWD, exist_ok=True)
HF = {"qwen3_32b": "Qwen/Qwen3-32B", "r1_32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "qwen25_32b": "Qwen/Qwen2.5-32B-Instruct"}[MODEL]
J = json.load(open(f"{OV}/images.json")); LB = json.load(open(f"{OV}/labels.json")); COCO = json.load(open(f"{OV}/vocab.json"))["COCO"]
CALCONF = {i for i in J["dev"] if int(hashlib.sha1(f"v4cal|{i}".encode()).hexdigest(), 16) % 2 == 1}
DEC = json.load(open(f"{OV}/leaf_decisions_v4.json"))["decisions"] if EVID == "ground" else None
def evidence(i):
    if EVID == "oracle": pres, unc = [c for c in COCO if c in set(LB["coco_labels"][str(i)])], []
    else: d = DEC[str(i)]; pres, unc = [c for c in COCO if d[c] == "T"], [c for c in COCO if d[c] == "U"]
    return (VP.evidence_corrected if PROMPT in ("corrected", "corrected_cot") else VP.evidence_original)(pres, unc, len(COCO))
def build(b, q):
    o = json.load(open(f"{OV}/ontology_{'partialmix_h' if b == 'partialmix_w' else b}.json")) if b not in ON else ON[b]; ON[b] = o
    names = o.get("names", {}); nm = q.get("name") or q["category"]
    _, defs = VP.definitions(o["ontology"], {**names, q["category"]: [nm]}, q["category"])
    ask = VP.question(o["ontology"], q["category"], nm).replace("Does this image", "Does the image")
    return f"{VP.SEMANTICS}\n{VP.EXAMPLES}\n{evidence(q['image_id'])}\nDefinitions: {' '.join(defs)}\n{ask}\n{COT}{VP.ANSWER_3}"
ON = {}
# corrected_cot (exploratory, added 2026-10-16 after Qwen2.5-32B-Instruct answered in one line under the corrected prompt): the same
# prompt plus an explicit step-by-step instruction, for models without a thinking mode. Its file tag "_corrected_cot__" is outside the
# locked H1 glob ("_corrected__"), so it is a descriptive row only.
COT = ("Think step by step: for each definition, decide from the visible objects whether it is satisfied, violated or left open, "
       "then answer.\n") if PROMPT == "corrected_cot" else ""
FINAL = re.compile(r"final answer\s*[:：]\s*\**\s*(yes|no|unknown)\b", re.I)
def parse(txt):
    txt = txt.split("</think>")[-1] if "</think>" in txt else txt
    m = FINAL.findall(txt); return m[-1].upper() if m else None
from vllm import LLM, SamplingParams
llm = LLM(model=HF, tensor_parallel_size=int(os.environ.get("OC_TP", "2")), dtype="bfloat16", max_model_len=MAXTOK + 3072,
          gpu_memory_utilization=0.92, seed=0, disable_custom_all_reduce=True, enforce_eager=True, enable_prefix_caching=True)
tok = llm.get_tokenizer()
def chat_text(p):
    kw = {"enable_thinking": True} if MODEL == "qwen3_32b" else {}
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)
def sp(k):
    if SC == 1: return SamplingParams(temperature=0.0, max_tokens=MAXTOK)
    return SamplingParams(temperature=0.6, top_p=0.95, max_tokens=MAXTOK, seed=k)
t0 = time.time()
for b in BENCHES:
    Q = [dict(json.loads(l), split="dev") for l in open(f"{OV}/dev_{b}.jsonl") if json.loads(l)["image_id"] in CALCONF] + \
        [dict(json.loads(l), split="test") for l in open(f"{OV}/test_{b}.jsonl")]
    if os.environ.get("OC_SMOKE"): Q = Q[:3] + Q[-3:]
    tag = f"reason{'_sc' if SC > 1 else ''}_{MODEL}_{PROMPT}{'_oracle' if EVID == 'oracle' else ''}{'_smoke' if os.environ.get('OC_SMOKE') else ''}"
    p_ = f"{OUTD}/{tag}__{b}.jsonl"; done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(v4_jsonl.repair(p_))} if os.path.exists(p_) else set()
    todo = [q for q in Q if (q["image_id"], q["category"]) not in done]; CH = 256
    with open(p_, "a") as fh, open(f"{RAWD}/{tag}__{b}.jsonl", "a") as fr:
        for s in range(0, len(todo), CH):
            chunk = todo[s:s + CH]; texts = [chat_text(build(b, q)) for q in chunk]
            reqs = [(qi, k) for qi in range(len(chunk)) for k in range(SC)]
            outs = llm.generate([texts[qi] for qi, _ in reqs], [sp(k) for _, k in reqs], use_tqdm=False)
            per = [[None] * SC for _ in chunk]; ntok = [[0] * SC for _ in chunk]; raw = [[""] * SC for _ in chunk]
            for (qi, k), o in zip(reqs, outs):
                t = o.outputs[0].text; per[qi][k] = parse(t); ntok[qi][k] = len(o.outputs[0].token_ids); raw[qi][k] = t[-600:]
            for qi, q in enumerate(chunk):
                fh.write(json.dumps({"image_id": q["image_id"], "category": q["category"], "split": q["split"], "samples": per[qi], "answer": per[qi][0],
                                     "n_tokens": ntok[qi]}) + "\n")
                fr.write(json.dumps({"image_id": q["image_id"], "category": q["category"], "tails": raw[qi]}) + "\n")
            fh.flush(); fr.flush(); print(b, f"{s + len(chunk)}/{len(todo)}", f"{time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
