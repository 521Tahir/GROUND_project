"""CHiLS-style subclass generation (V2 baseline; adaptation of Novack et al., 2023, CHiLS, to ontology-conditioned existence questions).
CHiLS replaces a class name by a set of subclasses produced from a hierarchy or, when none is available, by a language model from the class
NAME alone, and scores the class by its best subclass, reweighted by the superclass score. This job produces the language-model subclass sets:
Qwen2.5-32B-Instruct (4-bit, greedy) is asked, WITHOUT any user definition, which items of the fixed COCO vocabulary are kinds of the category
name. Output: ontocontrol/chils_subclasses.json {suffix: {category: {raw, members}}} for every flat benchmark (o1, o2, WordNet, Open Images,
o1-misleading, o2-misleading, Retail). The scoring with identical leaf evidence and the reweighting are done on CPU (GROUND_V2 code)."""
import json, os, re, sys, time, zipfile
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]; t0 = time.time()
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
C = "Qwen/Qwen2.5-32B-Instruct"; tk = AutoTokenizer.from_pretrained(C)
lm = AutoModelForCausalLM.from_pretrained(C, device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
def parse(low):
    mem = set()
    for c in sorted(COCO, key=len, reverse=True):
        pat = r"(?<![a-z])" + re.escape(c) + r"(?![a-z])"
        if re.search(pat, low): mem.add(c); low = re.sub(pat, " # ", low)
    return sorted(mem)
SETS = {"": f"{O}/user_ontology.json", "_o2": f"{O}/user_ontology_o2.json", "_wn": f"{O}/user_ontology_wn.json", "_oi": f"{O}/user_ontology_oi.json",
        "_lex": f"{O}/user_ontology_lex.json", "_o2_lex": f"{O}/user_ontology_o2_lex.json", "_retail_2021": f"{O}/v2/user_ontology_retail_2021.json"}
out_p = f"{O}/chils_subclasses.json"; res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for sfx, p in SETS.items():
    U = json.load(open(p)); res.setdefault(sfx, {})
    for q in U:
        if q in res[sfx]: continue
        prompt = (f'List every object from the following vocabulary that is a kind of "{q}" or would usually be called "{q}". '
                  f"Vocabulary: {', '.join(COCO)}. Answer with a comma-separated list of vocabulary items, or 'none' if no item qualifies, and nothing else.")
        ids = tk.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to(lm.device)
        with torch.inference_mode(): o = lm.generate(ids, max_new_tokens=200, do_sample=False)
        raw = tk.decode(o[0, ids.shape[1]:], skip_special_tokens=True); res[sfx][q] = {"raw": raw, "members": parse(raw.lower())}
        print(sfx or "o1", q, res[sfx][q]["members"], flush=True)
    json.dump(res, open(out_p, "w"), indent=1)
print("DONE", time.time() - t0)
