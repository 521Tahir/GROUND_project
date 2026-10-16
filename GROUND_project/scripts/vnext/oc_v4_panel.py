"""GROUND-V4 human-validation STAND-IN: a panel of three VLMs from different families answers the 900 validation items
(GROUND_V4/benchmarks_v4/annotation/items.json) with the annotators' own instructions (instructions.md, without the consent paragraph),
the item's definitions and question. Greedy; the model writes a short reason and a final line 'ANSWER: YES | NO | CANNOT_DECIDE'.
Results are reported as a labelled VLM panel, never as human agreement.
  OC_PANEL = qwen32 (Qwen2.5-VL-32B-Instruct, vLLM TP=2) | internvl8 (InternVL2.5-8B, vLLM) | llama11 (Llama-3.2-11B-Vision-Instruct, HF)
Output: ontocontrol/v4/outputs/panel_<model>.jsonl {item_id, answer, raw_tail}. Resumable."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import v4_vllm_guard; v4_vllm_guard.install()
sys_path_dir = __import__("os").path.dirname(__import__("os").path.abspath(__file__)); __import__("sys").path.insert(0, sys_path_dir); import v4_jsonl
import json, os, re, sys, time, zipfile
from io import BytesIO
from PIL import Image
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; OUTD = f"{OV}/outputs"; os.makedirs(OUTD, exist_ok=True); D = os.environ["GROUND_DATA"]
A = "/home/tahirahmad/GROUND_project/GROUND_V4/benchmarks_v4/annotation"; PANEL = os.environ.get("OC_PANEL", "qwen32")
ITEMS = json.load(open(f"{A}/items.json")); ITEMS = ITEMS[:4] if os.environ.get("OC_SMOKE") else ITEMS
INSTR = open(f"{A}/instructions.md").read().split("Consent and data:")[0].replace("# Annotation instructions (GROUND-V4 human validation)", "").strip()
Z = {}
def load_img(it):
    zn = it["zip"]
    if zn not in Z: Z[zn] = zipfile.ZipFile(f"{D}/coco/{zn}.zip")
    return Image.open(BytesIO(Z[zn].read(f"{zn}/{it['file']}"))).convert("RGB")
def text(it):
    return (f"{INSTR}\n\nDefinitions: {' '.join(it['definitions'])}\nQuestion: {it['question']}\n"
            "Give a one- or two-sentence reason, then finish with exactly one line: 'ANSWER: YES', 'ANSWER: NO' or 'ANSWER: CANNOT_DECIDE'.")
PAT = re.compile(r"ANSWER\s*:\s*\**\s*(YES|NO|CANNOT[ _]?(?:BE[ _])?DECIDED?)", re.I)
def parse(t):
    m = PAT.findall(t or "")
    if not m: return "UNPARSED"
    a = m[-1].upper().replace(" ", "_"); return "CANNOT_DECIDE" if a.startswith("CANNOT") else a
out_p = f"{OUTD}/panel_{PANEL}{'_smoke' if os.environ.get('OC_SMOKE') else ''}.jsonl"
done = {json.loads(l)["item_id"] for l in open(v4_jsonl.repair(out_p))} if os.path.exists(out_p) else set()
todo = [it for it in ITEMS if it["item_id"] not in done]; t0 = time.time()
if PANEL in ("qwen32", "internvl8"):
    from vllm import LLM, SamplingParams
    if PANEL == "qwen32":
        HF = "Qwen/Qwen2.5-VL-32B-Instruct"; from transformers import AutoProcessor; proc = AutoProcessor.from_pretrained(HF)
        llm = LLM(model=HF, tensor_parallel_size=int(os.environ.get("OC_TP", "2")), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0, disable_custom_all_reduce=True, enforce_eager=True, limit_mm_per_prompt={"image": 1})
        def req(it):
            t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text(it)}]}], tokenize=False, add_generation_prompt=True)
            return {"prompt": t, "multi_modal_data": {"image": load_img(it)}}
    else:
        HF = os.environ.get("OC_INTERNVL", "OpenGVLab/InternVL2_5-8B")
        llm = LLM(model=HF, trust_remote_code=True, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0, disable_custom_all_reduce=True, enforce_eager=True, limit_mm_per_prompt={"image": 1})
        tok = llm.get_tokenizer()
        def req(it):
            t = tok.apply_chat_template([{"role": "user", "content": "<image>\n" + text(it)}], tokenize=False, add_generation_prompt=True)
            return {"prompt": t, "multi_modal_data": {"image": load_img(it)}}
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    with open(out_p, "a") as fh:
        for s in range(0, len(todo), 128):
            ch = todo[s:s + 128]; outs = llm.generate([req(it) for it in ch], sp, use_tqdm=False)
            for it, o in zip(ch, outs): fh.write(json.dumps({"item_id": it["item_id"], "answer": parse(o.outputs[0].text), "raw_tail": o.outputs[0].text[-400:]}) + "\n")
            fh.flush(); print(PANEL, s + len(ch), "/", len(todo), f"{time.time() - t0:.0f}s", flush=True)
else:
    import torch
    from transformers import AutoProcessor, MllamaForConditionalGeneration
    HF = os.environ.get("OC_LLAMA", "unsloth/Llama-3.2-11B-Vision-Instruct"); proc = AutoProcessor.from_pretrained(HF)
    M = MllamaForConditionalGeneration.from_pretrained(HF, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    with open(out_p, "a") as fh:
        for k, it in enumerate(todo):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text(it)}]}]
            t = proc.apply_chat_template(msgs, add_generation_prompt=True); inp = proc(images=load_img(it), text=t, add_special_tokens=False, return_tensors="pt").to(M.device)
            with torch.inference_mode(): o = M.generate(**inp, max_new_tokens=512, do_sample=False)
            r = proc.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            fh.write(json.dumps({"item_id": it["item_id"], "answer": parse(r), "raw_tail": r[-400:]}) + "\n"); fh.flush()
            if (k + 1) % 50 == 0: print(PANEL, k + 1, "/", len(todo), f"{time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
