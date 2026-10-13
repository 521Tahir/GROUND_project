"""OntoControl baseline B2 (VisProg/ViperGPT-style LLM compilation): the same backbone, TEXT ONLY, reads the user rules for each category
and lists the COCO objects that count as that category (greedy, 160 tokens). The list is parsed against the 80 COCO names. Per-question B2
decision = max over the LLM-listed members of the SAME cached verifier evidence GROUND-ONTO uses, so B2 differs from GROUND-ONTO only in who compiles
the ontology (LLM vs DL reasoner). Output: llm_compiled.json with the raw text, parsed members and exact-match vs the reasoner's closure."""
import json, os, re, sys, time
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from ground.models.wrapper import VLM
import importlib.util
W = os.environ["VNEXT_W"]; O = os.environ.get("OC_ODIR") or f"{W}/ontocontrol"; t0 = time.time()
spec = importlib.util.spec_from_file_location("ob", os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py"))
SFX = os.environ.get("OC_SUFFIX", ""); U = json.load(open(f"{O}/user_ontology{SFX}.json")); CT = json.load(open(f"{O}/control_ontology{SFX}.json"))
src = open(os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py")).read()
ns = {}; exec(src[src.index("def a(w)"):src.index("def compiled_text")], ns); rules_text = ns["rules_text"]
COMPILER = os.environ.get("OC_COMPILER")          # 2026-10-12: optional stronger TEXT-ONLY compiler (e.g. Qwen/Qwen2.5-32B-Instruct, 4-bit NF4)
if COMPILER:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    _tok = AutoTokenizer.from_pretrained(COMPILER)
    _lm = AutoModelForCausalLM.from_pretrained(COMPILER, device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    class _P:
        tokenizer = _tok
        def apply_chat_template(self, msgs, **kw): return _tok.apply_chat_template([{"role": m["role"], "content": m["content"][0]["text"]} for m in msgs], **kw)
        def __call__(self, text, return_tensors): return _tok(text, return_tensors=return_tensors)
    class _M: model = _lm
    model = _M(); proc = _P()
else:
    model = VLM("qwen2_5_vl_7b", device="cuda:0"); proc = model.processor
import zipfile
with zipfile.ZipFile(f"{os.environ['GROUND_DATA']}/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
def ask(prompt):
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); inp = proc(text=[text], return_tensors="pt").to(model.model.device)
    torch.cuda.synchronize(); _t = time.time()
    with torch.inference_mode(): out = model.model.generate(**inp, max_new_tokens=(900 if os.environ.get('OC_COT') else 160), do_sample=False)
    torch.cuda.synchronize(); LAST["s"] = time.time() - _t; LAST["gen_tokens"] = int(out.shape[1] - inp["input_ids"].shape[1]); LAST["prompt_tokens"] = int(inp["input_ids"].shape[1])   # V1 W5 cost (instrumentation only)
    return proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
def parse_members(low):
    # 2026-10-12 harness fix (HARNESS_CHANGELOG): longest-match-first with masking. The previous per-item regex matched "bear" inside
    # "teddy bear" and "dog" inside "hot dog", adding spurious members to every compiler's list (B2 baselines only; GROUND-ONTO does not parse).
    mem = set()
    for c in sorted(COCO, key=len, reverse=True):
        pat = r"(?<![a-z])" + re.escape(c) + r"(?![a-z])"
        if re.search(pat, low): mem.add(c); low = re.sub(pat, " # ", low)
    return sorted(mem)
res = {}; LAST = {}; T_LOAD = time.time() - t0
for kind, onto in ((("user", U),) if os.environ.get("OC_COT") else (("user", U), ("control", CT))):   # CoT runs: user ontology only (control lists unused in analysis)
    OPAQUE = os.environ.get("OC_OPAQUE")      # 2026-10-12 reviewer round: category names replaced by opaque IDs in everything the compiler sees
    if OPAQUE:
        ids = {k: f"K{i:02d}" for i, k in enumerate(sorted(onto))}
        onto_v = {ids[k]: {**d, "rules": [{**r, "of": [ids.get(x, x) for x in r["of"]]} for r in d["rules"]]} for k, d in onto.items()}
    for q in onto:
        if os.environ.get("OC_ONLY_EXPECT") and not onto[q].get("expect"): continue     # V1 stress set: compile only the target concepts
        qv = ids[q] if OPAQUE else q; ov = onto_v if OPAQUE else onto
        prompt = (" ".join(rules_text(qv, ov)) + f' Using only these definitions, list every object from the following vocabulary that counts as "{qv}" in this task. '
                  f"Vocabulary: {', '.join(COCO)}. Answer with a comma-separated list of vocabulary items and nothing else.")
        INV = (" If the definitions are circular, contradictory, mention objects that are not in the vocabulary, or use conditions that cannot be expressed "
               "as a list of vocabulary items, answer 'ANSWER: INVALID' instead.") if os.environ.get("OC_ALLOW_INVALID") else ""   # V1 stress set: the compiler may refuse, as the reasoner does
        prompt += INV
        if os.environ.get("OC_COT"):   # 2026-10-12 reviewer round: reason step by step, self-check, then a final line 'ANSWER: ...'
            prompt = (" ".join(rules_text(qv, ov)) + f' Using only these definitions (they may differ from the usual meaning of the words), determine which objects from the vocabulary count as "{qv}" in this task. '
                      f"Vocabulary: {', '.join(COCO)}. Think step by step: expand every category that is defined in terms of other categories, apply every removal and addition, "
                      "then check your list against each definition once more. Finish with one line of the form 'ANSWER: item1, item2, ...' using vocabulary items only." + INV)
            raw = ask(prompt); txt = raw.split("ANSWER:")[-1] if "ANSWER:" in raw else raw
        else:
            txt = ask(prompt)
        low = txt.lower()
        mem = parse_members(low)
        res[f"{kind}:{q}"] = {"raw": txt, "members": mem, "reasoner_members": onto[q]["members"], "exact": mem == sorted(onto[q]["members"]),
                              "missing": sorted(set(onto[q]["members"]) - set(mem)), "extra": sorted(set(mem) - set(onto[q]["members"])), "family": onto[q]["family"], "gen_s": LAST.get("s"), "gen_tokens": LAST.get("gen_tokens"), "prompt_tokens": LAST.get("prompt_tokens")}
        print(kind, q, "exact" if res[f"{kind}:{q}"]["exact"] else f"missing {res[f'{kind}:{q}']['missing']} extra {res[f'{kind}:{q}']['extra']}", flush=True)
json.dump(res, open(f"{O}/llm_compiled{SFX}" + ("_32b" if COMPILER else "") + ("_cot" if os.environ.get("OC_COT") else "") + ("_opaque" if os.environ.get("OC_OPAQUE") else "") + ("" if os.environ.get("OC_RULE_STYLE", "orig") == "orig" else "_st" + os.environ["OC_RULE_STYLE"]) + ".json", "w"), indent=1); print("DONE", time.time() - t0, "LOAD", T_LOAD)
