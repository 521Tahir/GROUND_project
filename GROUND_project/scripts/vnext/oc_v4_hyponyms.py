"""C1 open-vocabulary expansion of external names: for every OPEN object concept of PartialMix-H, Qwen2.5-32B-Instruct (bf16, vLLM,
tensor parallel over the job's GPUs) lists up to 20 kinds of the category that are NOT among its listed members, from the concept's name and
listed members only (no image). Greedy; one call per concept; cached to ontocontrol/v4/hyponyms_v4.json. Pre-registered in PREREGISTRATION.md."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import v4_vllm_guard; v4_vllm_guard.install()
import json, os, re, sys
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; MODEL = os.environ.get("OC_MODEL", "Qwen/Qwen2.5-32B-Instruct")
from vllm import LLM, SamplingParams
o = json.load(open(f"{OV}/ontology_partialmix_h.json"))["ontology"]
opens = sorted(k for k, v in o.items() if v.get("declared") == "open")
def members(k, seen=()):
    out = set()
    for r in o[k].get("rules", []):
        if r["type"] == "union":
            for x in r["of"]:
                if x.startswith("other kinds of"): continue
                out |= members(x, seen + (k,)) if x in o and x not in seen else {x}
        elif r["type"] == "remove": out -= set(r["of"])
        elif r["type"] == "add": out |= set(r["of"])
    return out
prompts = []
for k in opens:
    mem = sorted(members(k))
    prompts.append([{"role": "user", "content": (f'The category "{k}" includes these kinds: {", ".join(mem)}, and also other kinds that are not listed. '
                    f"List up to 20 other common, concrete, visually recognisable kinds of {k} that are NOT in the list above. Use short singular nouns. "
                    "Answer with one line: KINDS: kind1; kind2; ...")}])
llm = LLM(model=MODEL, tensor_parallel_size=int(os.environ.get("OC_TP", "2")), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.92, seed=0, disable_custom_all_reduce=True, enforce_eager=True)
outs = llm.chat(prompts, SamplingParams(temperature=0.0, max_tokens=300))
res = {}
for k, out in zip(opens, outs):
    txt = out.outputs[0].text; line = txt.split("KINDS:")[-1]
    kinds = [re.sub(r"[^a-z0-9 \-]", "", x.strip().lower()) for x in re.split(r"[;\n]", line)]
    mem = {m.lower() for m in members(k)}; res[k] = [x for x in dict.fromkeys(kinds) if x and x not in mem][:20]
json.dump(res, open(f"{OV}/hyponyms_v4.json", "w"), indent=1); json.dump({k: o_.outputs[0].text for k, o_ in zip(opens, outs)}, open(f"{OV}/hyponyms_v4_raw.json", "w"), indent=1)
print(len(res), "concepts;", sum(len(v) for v in res.values()), "hyponyms")
