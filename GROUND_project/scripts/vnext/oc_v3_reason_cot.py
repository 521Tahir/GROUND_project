"""GROUND V3 POST-HOC baseline (internal review round 2): REASONING-ONLY WITH CHAIN-OF-THOUGHT.
Qwen2.5-32B-Instruct (4-bit NF4) receives NO image, only GROUND-ONTO V3's own banded leaf decisions as text plus the COMPILED definition
(Bool-V3: the reasoner's compiled formula over COCO classes, as in B1-c; PartialMix: the B1-c-open definitions, which already list members),
and reasons step by step, ending with 'Final answer: yes|no' (Bool-V3) or 'Final answer: yes|no|unknown' (PartialMix). Greedy, 512 new tokens,
batched generation (left padding). Fixed TEST subsets: 200 questions per benchmark (OC_N), stratified by gold, seed strings 'reasoncot|<bench>'.
Output ontocontrol/v3/reason_32b_cot.jsonl (resumable)."""
import json, os, re, sys, time, random, collections
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v3"; t0 = time.time(); MAXTOK = int(os.environ.get("OC_MAXTOK", 512)); BS = int(os.environ.get("OC_BS", 16)); NSUB = int(os.environ.get("OC_N", 200))
os.environ.setdefault("OC_ODIR", OV); os.environ.setdefault("OC_BOOL_SFX", "boolv3"); os.environ.setdefault("OC_BOOL_MODE", "none")
HERE = os.path.dirname(os.path.abspath(__file__))
bsrc = open(f"{HERE}/oc_bool_gpu.py").read(); NB = {"__file__": f"{HERE}/oc_bool_gpu.py"}; exec(bsrc[:bsrc.index('if MODE == "baselines"')], NB)
psrc = open(f"{HERE}/oc_v3_partial.py").read(); NP = {"json": json, "OV": OV}; exec(psrc[psrc.index("PM = json.load"):psrc.index("@torch.inference_mode()")], NP)
COCO = NB["COCO"]; DEC = json.load(open(f"{OV}/leaf_decisions_v3.json"))["decisions"]
def evidence(i, bench):
    d = DEC[str(i)][bench]; pres = [c for c in COCO if d[c] == "T"]; unc = [c for c in COCO if d[c] == "U"]
    return ("Visual evidence for this image, over the 80 COCO object types: present: " + (", ".join(pres) or "none") + "; uncertain: " + (", ".join(unc) or "none")
            + "; every other object type is absent. Use only this evidence and the definitions below; the image itself is not shown.")
def strat(qs, n, key, seed):
    st = collections.defaultdict(list)
    for x in qs: st[key(x)].append(x)
    return [x for k_, v_ in sorted(st.items()) for x in random.Random(f"{seed}|{k_}").sample(v_, min(len(v_), round(n * len(v_) / len(qs))))]
Q = [("partialmix", q) for q in strat([json.loads(l) for l in open(f"{OV}/test_user_partialmix.jsonl")], NSUB, lambda q: q["gold3"], "reasoncot|partialmix")] + \
    [("boolv3", q) for q in strat([json.loads(l) for l in open(f"{OV}/test_user_boolv3.jsonl")], NSUB, lambda q: str(q["gold"]), "reasoncot|boolv3")]
def prompt(b, q):
    if b == "partialmix":
        dfn, ask = NP["definition"](q["category"]); ask = ask.replace("Does this image", "Does the image")
        tail = (" Think step by step: decide for each condition whether the evidence and the definitions make it true, false, or undetermined (a category that includes "
                "unlisted kinds can be shown present by a listed member but never shown absent). Then finish with exactly one line 'Final answer: yes', "
                "'Final answer: no', or 'Final answer: unknown' (unknown if the definitions and the evidence do not decide the question).")
        return evidence(q["image_id"], b) + " " + dfn + " " + ask + tail
    S = q["category"]
    return (evidence(q["image_id"], b) + " " + NB["compiled_text"](S) + " " + NB["ASK"](S).replace("Does this image", "Does the image").replace(" Answer yes or no.", "")
            + " Think step by step: check each condition of the definition against the evidence (treat an uncertain object type as whichever value is more likely), "
              "then finish with exactly one line 'Final answer: yes' or 'Final answer: no'.")
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-32B-Instruct"); tok.padding_side = "left"
mdl = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
out_p = f"{OV}/reason_32b_cot.jsonl"; done = {(json.loads(l)["bench"], json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
if os.environ.get("OC_SMOKE"): Q = Q[:2] + Q[-2:]; out_p = out_p.replace(".jsonl", "_smoke.jsonl"); done = set(); MAXTOK = 200
todo = [(b, q) for b, q in Q if (b, q["image_id"], q["category"]) not in done]
def parse(txt, three):
    m = re.findall(r"final answer\s*[:\-]?\s*\**\s*(yes|no|unknown)", txt.lower())
    a = m[-1] if m else None
    return a if (a != "unknown" or three) else None
with open(out_p, "a") as fh, torch.inference_mode():
    for s in range(0, len(todo), BS):
        batch = todo[s:s + BS]; texts = [tok.apply_chat_template([{"role": "user", "content": prompt(b, q)}], tokenize=False, add_generation_prompt=True) for b, q in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(mdl.device); t1 = time.time()
        o = mdl.generate(**enc, max_new_tokens=MAXTOK, do_sample=False, pad_token_id=tok.eos_token_id)
        for (b, q), row in zip(batch, o[:, enc["input_ids"].shape[1]:]):
            txt = tok.decode(row, skip_special_tokens=True); ntok = int((row != tok.pad_token_id).sum())
            fh.write(json.dumps({"bench": b, "image_id": q["image_id"], "category": q["category"], "answer": parse(txt, b == "partialmix"), "gen_tokens": ntok, "max_tokens": MAXTOK,
                                 "text": txt, "seconds_batch": time.time() - t1}) + "\n")
        fh.flush(); print(f"{s + len(batch)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
