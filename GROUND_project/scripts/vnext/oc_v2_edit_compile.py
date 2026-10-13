"""V2 edit streams: the strongest LLM compiler (Qwen2.5-32B-Instruct, 4-bit, chain-of-thought + self-check, same prompt as B2-32B-CoT) under
ontology change, with a FAIR incremental strategy: version 0 compiles every category; version k recompiles only categories whose full rule
text (the definition plus every definition it depends on, exactly what the compiler reads) differs from version k-1, and reuses the previous
output otherwise (greedy decoding makes the reuse identical to recompiling; checked on a sample: DETERMINISM_CHECK entries).
Output: ontocontrol/v2/edits/<base>/llm_cot.json {version: {category: {members, raw, gen_s, gen_tokens, reused}}}; resumable per version."""
import json, os, re, sys, time, zipfile, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]; t0 = time.time()
src = open(os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py")).read()
ns = {}; exec(src[src.index("def a(w)"):src.index("def compiled_text")], ns); rules_text = ns["rules_text"]
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
C = "Qwen/Qwen2.5-32B-Instruct"; tk = AutoTokenizer.from_pretrained(C)
lm = AutoModelForCausalLM.from_pretrained(C, device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
T_LOAD = time.time() - t0
def parse(low):
    mem = set()
    for c in sorted(COCO, key=len, reverse=True):
        pat = r"(?<![a-z])" + re.escape(c) + r"(?![a-z])"
        if re.search(pat, low): mem.add(c); low = re.sub(pat, " # ", low)
    return sorted(mem)
def compile_one(q, onto):
    prompt = (" ".join(rules_text(q, onto)) + f' Using only these definitions (they may differ from the usual meaning of the words), determine which objects from the vocabulary count as "{q}" in this task. '
              f"Vocabulary: {', '.join(COCO)}. Think step by step: expand every category that is defined in terms of other categories, apply every removal and addition, "
              "then check your list against each definition once more. Finish with one line of the form 'ANSWER: item1, item2, ...' using vocabulary items only.")
    ids = tk.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to(lm.device)
    torch.cuda.synchronize(); t1 = time.time()
    with torch.inference_mode(): o = lm.generate(ids, max_new_tokens=900, do_sample=False)
    torch.cuda.synchronize(); raw = tk.decode(o[0, ids.shape[1]:], skip_special_tokens=True); txt = raw.split("ANSWER:")[-1] if "ANSWER:" in raw else raw
    return {"members": parse(txt.lower()), "raw": txt, "gen_s": time.time() - t1, "gen_tokens": int(o.shape[1] - ids.shape[1]), "reused": False}
for base in os.environ.get("OC_EDIT_BASES", "o1,o2,WordNet,Retail").split(","):
    d_ = f"{O}/v2/edits/{base}"; out_p = f"{d_}/llm_cot.json"; res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    prev_txt, prev_out = {}, {}
    for k in range(31):
        onto = json.load(open(f"{d_}/v{k}.json")); txt = {q: " ".join(rules_text(q, onto)) for q in onto}
        if str(k) in res:
            prev_txt, prev_out = txt, res[str(k)]; continue
        cur = {}
        for q in onto:
            if q in prev_txt and prev_txt[q] == txt[q]: cur[q] = dict(prev_out[q], reused=True)
            else: cur[q] = compile_one(q, onto)
        res[str(k)] = cur; prev_txt, prev_out = txt, cur
        json.dump(res, open(out_p, "w"), indent=1)
        print(base, k, sum(not v["reused"] for v in cur.values()), "compiled", f"{time.time()-t0:.0f}s", flush=True)
    # determinism check: recompile up to 5 reused categories of the last version and compare
    last = res["30"]; onto = json.load(open(f"{d_}/v30.json")); chk = [q for q, v in last.items() if v["reused"]][:5]
    res["DETERMINISM_CHECK"] = {q: compile_one(q, onto)["members"] == last[q]["members"] for q in chk}
    json.dump(res, open(out_p, "w"), indent=1); print(base, "determinism", res["DETERMINISM_CHECK"], flush=True)
print("DONE", time.time() - t0, "LOAD", T_LOAD)
