"""GROUND-V4 translator baselines and CEGTR (vLLM, bf16, tensor parallel over the job's GPUs). Every method reads the SAME natural-language
definitions of a scene concept (v4_prompts.definitions, as given to every in-context baseline) and must produce a formula; parsing is shared
(GROUND_V4/cegtr/parse.py). Methods (OC_MODEL = qwen25_32b | qwen3_32b):
  b2       one-shot translation (Qwen3: non-thinking)
  b2cot    step-by-step translation with self-check (Qwen2.5: CoT prompt, 2,048 tokens; Qwen3: thinking mode, 8,192 tokens)
  logiclm  Logic-LM-style: b2cot + up to 3 refinement rounds driven by solver (parser) error messages
  viper    ViperGPT-style: a Python program over exists(name), converted to a formula by exhaustive execution
  cegtr    counterexample-guided translation repair (C4): b2cot + up to 5 rounds of feedback from the necessary conditions D2/D3 (hard) and D1
           (advisory) checked by SAT against the definitions text; mirrors GROUND_V4/cegtr/cegtr.py:repair_loop
Bool-V4 (all 72 scene concepts): full compilation to a formula over the 80 vocabulary items -> outputs/translate_<model>_<method>.json.
Count-V4 / Attr-V4 (b2, b2cot): formula of the counting/attribute fragment over the defined categories -> outputs/fragtranslate_<model>_<method>__<bench>.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import v4_vllm_guard; v4_vllm_guard.install()
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
import v4_prompts as VP
from cegtr.parse import parse_bool, parse_fragment, program_to_formula
from cegtr.cegtr import check, advisory, feedback
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; OUTD = f"{OV}/outputs"; os.makedirs(OUTD, exist_ok=True)
MODEL = os.environ.get("OC_MODEL", "qwen25_32b"); HF = {"qwen25_32b": "Qwen/Qwen2.5-32B-Instruct", "qwen3_32b": "Qwen/Qwen3-32B"}[MODEL]
METHODS = os.environ.get("OC_METHODS", "b2,b2cot,logiclm,viper,cegtr").split(","); ROUNDS = 5; LL_ROUNDS = 3
COCO = json.load(open(f"{OV}/vocab.json"))["COCO"]; SMOKE = bool(os.environ.get("OC_SMOKE"))
THINK = MODEL == "qwen3_32b"; COT_TOK = 8192 if THINK else 2048; MAXLEN_ = COT_TOK + 6144
from vllm import LLM, SamplingParams
llm = LLM(model=HF, tensor_parallel_size=int(os.environ.get("OC_TP", "2")), dtype="bfloat16", max_model_len=MAXLEN_, gpu_memory_utilization=0.92, seed=0, disable_custom_all_reduce=True, enforce_eager=True)
tok = llm.get_tokenizer()
def gen(convs, cot):
    """Per-request output budget = min(nominal, context left); a prompt that leaves < 256 tokens is not sent and counts as unparsed
    (harness fix 2026-10-17, all methods: a multi-round conversation could exceed max_model_len and abort the whole job)."""
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **({"enable_thinking": cot} if THINK else {})) for c in convs]
    lens = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]; cap = COT_TOK if cot else 512
    idx = [i for i, n in enumerate(lens) if MAXLEN_ - n - 16 >= 256]; res = [("", 0)] * len(texts)
    outs = [] if not idx else llm.generate([texts[i] for i in idx], [SamplingParams(temperature=0.0, max_tokens=min(cap, MAXLEN_ - lens[i] - 16)) for i in idx], use_tqdm=False)
    for i, o in zip(idx, outs): res[i] = (o.outputs[0].text, len(o.outputs[0].token_ids))
    return res
def strip_think(t):
    """visible answer text; in thinking mode an output cut off inside <think> (no </think>) has no visible answer, so the unfinished
    reasoning is not fed back as the assistant turn (harness fix 2026-10-17)."""
    if THINK and "<think>" in t and "</think>" not in t: return ""
    return t.split("</think>")[-1].strip()
def texts_of(b):
    O = json.load(open(f"{OV}/ontology_{b}.json")); o, names = O["ontology"], O.get("names", {}); out = {}
    for k, v in o.items():
        if "formula" not in v or not v.get("scene", True): continue
        disp = (names.get(k) or [k])[0]; _, defs = VP.definitions(o, {**names, k: [disp]}, k); out[k] = (" ".join(defs), disp)
    return dict(list(out.items())[:3]) if SMOKE else out
sfx = "_smoke" if SMOKE else ""; t0 = time.time()
# ---------------- Bool-V4 ----------------
TB = texts_of("bool_v4"); ks = sorted(TB)
def save(name, res): json.dump(res, open(f"{OUTD}/{name}{sfx}.json", "w"), indent=1)
for meth in METHODS:
    res = {}
    if meth in ("b2", "b2cot"):
        cot = meth == "b2cot"; outs = gen([[{"role": "user", "content": VP.translate_bool(TB[k][0], TB[k][1], COCO, cot)}] for k in ks], cot)
        for k, (t, n) in zip(ks, outs): res[k] = {"formula": parse_bool(t, COCO), "raw": strip_think(t)[-1500:], "gen_tokens": n, "rounds": 0}
    elif meth == "viper":
        outs = gen([[{"role": "user", "content": VP.translate_viper(TB[k][0], TB[k][1], COCO)}] for k in ks], False)
        for k, (t, n) in zip(ks, outs): res[k] = {"formula": program_to_formula(t, COCO), "raw": strip_think(t)[-1500:], "gen_tokens": n, "rounds": 0}
    elif meth in ("logiclm", "cegtr"):
        R = LL_ROUNDS if meth == "logiclm" else ROUNDS
        conv = {k: [{"role": "user", "content": VP.translate_bool(TB[k][0], TB[k][1], COCO, True)}] for k in ks}; active = list(ks)
        hist = {k: [] for k in ks}; ntok = {k: 0 for k in ks}
        for r in range(R + 1):
            if not active: break
            outs = gen([conv[k] for k in active], True); nxt = []
            for k, (t, n) in zip(active, outs):
                ntok[k] += n; g = parse_bool(t, COCO); text = TB[k][0]
                if g is None:
                    hist[k].append({"round": r, "parsed": False})
                    fb = (VP.LOGICLM_FEEDBACK.format(err="it is not a formula over the vocabulary using only &, |, ! and parentheses") if meth == "logiclm"
                          else "Your answer could not be parsed. Answer with one line 'ANSWER: <formula>' using only vocabulary items, &, |, ! and parentheses.")
                    if r == R: res[k] = {"formula": None, "rounds": r, "certificate": None, "history": hist[k], "gen_tokens": ntok[k], "raw": strip_think(t)[-1500:]}
                    else: conv[k] += [{"role": "assistant", "content": strip_think(t)}, {"role": "user", "content": fb}]; nxt.append(k)
                    continue
                if meth == "logiclm":   # Logic-LM refines on solver errors only: the first executable formula is final
                    hist[k].append({"round": r, "parsed": True}); res[k] = {"formula": g, "rounds": r, "history": hist[k], "gen_tokens": ntok[k], "raw": strip_think(t)[-1500:]}; continue
                ok, bad = check(g, text, COCO); adv = advisory(g, text, COCO)
                hist[k].append({"round": r, "parsed": True, "violations": [(a, x) for a, x, _ in bad], "advisory": [x for _, x, _ in adv]})
                if (not bad and not adv) or r == R:
                    res[k] = {"formula": g, "rounds": r, "certificate": {"satisfied": [(a, x) for a, x, _ in ok], "unsatisfied": [(a, x) for a, x, _ in bad],
                              "advisory": [x for _, x, _ in adv]}, "history": hist[k], "gen_tokens": ntok[k], "raw": strip_think(t)[-1500:]}
                else:
                    conv[k] += [{"role": "assistant", "content": strip_think(t)}, {"role": "user", "content": " ".join(feedback(v) for v in (bad + adv)[:3])}]; nxt.append(k)
            active = nxt
    else:
        continue
    save(f"translate_{MODEL}_{meth}", res); print("bool", meth, sum(v["formula"] is not None for v in res.values()), "/", len(res), f"{time.time() - t0:.0f}s", flush=True)
# ---------------- Count-V4 / Attr-V4 (descriptive) ----------------
for b in ("count_v4", "attr_v4"):
    TF = texts_of(b); kf = sorted(TF)
    for meth in [m for m in METHODS if m in ("b2", "b2cot")]:
        cot = meth == "b2cot"; outs = gen([[{"role": "user", "content": VP.translate_fragment(TF[k][0], TF[k][1], cot)}] for k in kf], cot)
        res = {k: {"formula": parse_fragment(t), "raw": strip_think(t)[-1500:], "gen_tokens": n} for k, (t, n) in zip(kf, outs)}
        save(f"fragtranslate_{MODEL}_{meth}__{b}", res); print(b, meth, sum(v["formula"] is not None for v in res.values()), "/", len(res), flush=True)
print("DONE", time.time() - t0)
