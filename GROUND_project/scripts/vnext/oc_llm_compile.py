"""OntoControl baseline B2 (VisProg/ViperGPT-style LLM compilation): the same backbone, TEXT ONLY, reads the user rules for each category
and lists the COCO objects that count as that category (greedy, 160 tokens). The list is parsed against the 80 COCO names. Per-question B2
decision = max over the LLM-listed members of the SAME cached verifier evidence GROUND-ONTO uses, so B2 differs from GROUND-ONTO only in who compiles
the ontology (LLM vs DL reasoner). Output: llm_compiled.json with the raw text, parsed members and exact-match vs the reasoner's closure."""
import json, os, re, sys, time
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from ground.models.wrapper import VLM
import importlib.util
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; t0 = time.time()
spec = importlib.util.spec_from_file_location("ob", os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py"))
SFX = os.environ.get("OC_SUFFIX", ""); U = json.load(open(f"{O}/user_ontology{SFX}.json")); CT = json.load(open(f"{O}/control_ontology{SFX}.json"))
src = open(os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py")).read()
ns = {}; exec(src[src.index("def a(w)"):src.index("def compiled_text")], ns); rules_text = ns["rules_text"]
model = VLM("qwen2_5_vl_7b", device="cuda:0"); proc = model.processor
import zipfile
with zipfile.ZipFile(f"{os.environ['GROUND_DATA']}/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
def ask(prompt):
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); inp = proc(text=[text], return_tensors="pt").to(model.model.device)
    with torch.inference_mode(): out = model.model.generate(**inp, max_new_tokens=160, do_sample=False)
    return proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
res = {}
for kind, onto in (("user", U), ("control", CT)):
    for q in onto:
        prompt = (" ".join(rules_text(q, onto)) + f' Using only these definitions, list every object from the following vocabulary that counts as "{q}" in this task. '
                  f"Vocabulary: {', '.join(COCO)}. Answer with a comma-separated list of vocabulary items and nothing else.")
        txt = ask(prompt); low = txt.lower()
        mem = sorted(c for c in COCO if re.search(r"(?<![a-z])" + re.escape(c) + r"(?![a-z])", low))
        res[f"{kind}:{q}"] = {"raw": txt, "members": mem, "reasoner_members": onto[q]["members"], "exact": mem == sorted(onto[q]["members"]),
                              "missing": sorted(set(onto[q]["members"]) - set(mem)), "extra": sorted(set(mem) - set(onto[q]["members"])), "family": onto[q]["family"]}
        print(kind, q, "exact" if res[f"{kind}:{q}"]["exact"] else f"missing {res[f'{kind}:{q}']['missing']} extra {res[f'{kind}:{q}']['extra']}", flush=True)
json.dump(res, open(f"{O}/llm_compiled{SFX}.json", "w"), indent=1); print("DONE", time.time() - t0)
