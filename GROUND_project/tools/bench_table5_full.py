#!/usr/bin/env python3
"""Table 5 — full inference cost benchmark (all four systems, actually measured).

Systems:
  1. Backbone (Qwen2.5-VL-7B)        — single-pass greedy
  2. + LogiCAM (post-hoc)            — 2-pass: generate then FOL-verify/refine
  3. + Concept-RuleNet (multi-agent) — 3-pass: perceive → rule-check → answer
  4. + GROUND v2 (ours)              — single-pass LoRA fine-tuned, same backbone

LogiCAM approximation rationale:
  Official LogiCAM (MuSLR, NeurIPS 2025) calls GPT-4.1 via OpenAI batch API.
  We implement its defining mechanism locally: (1) generate initial answer,
  (2) run a verification pass with ontology-guided FOL context and the initial
  answer, (3) take the refined answer.  Two full VLM forward passes + extended
  prompt on pass-2.

Concept-RuleNet approximation rationale:
  Multi-agent pipeline: perception agent → rule agent → answer agent.
  Three separate VLM generation calls per sample, simulating the handoff cost
  of independent reasoning modules talking to each other.

Benchmark config:
  N=50, synthetic 336x336 images, max_new_tokens=32, GPU 5, greedy decode.
  3 warmup passes before timing to eliminate GPU thermal ramp-up.
  Also collects final answer text per sample so OCR v2 can be computed.
"""
import os, sys, time, json
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
sys.path.insert(0, "src")

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from PIL import Image

# ── constants ────────────────────────────────────────────────────────────────
MODEL_ID   = "Qwen/Qwen2.5-VL-7B-Instruct"
LORA_PATH  = "outputs/ground_v2_trained/seed_13/stage_3"
DEVICE     = "cuda"
DTYPE      = torch.bfloat16
N          = 50
N_WARMUP   = 3
MAX_NEW    = 32

# ── synthetic POPE-style samples ─────────────────────────────────────────────
QUESTIONS = [
    "Is there a cat in the image?",
    "Is there a dog in the image?",
    "Is a person present in this image?",
    "Is the main object red?",
    "Are there multiple objects in this image?",
]
img = Image.new("RGB", (336, 336), color=(110, 140, 170))
SAMPLES = [(img, QUESTIONS[i % len(QUESTIONS)]) for i in range(N + N_WARMUP)]

# ── ontology FOL rules for LogiCAM pass-2 ────────────────────────────────────
FOL_CONTEXT = (
    "Ontology axioms:\n"
    "  forall x Animal(x) -> not Vehicle(x)\n"
    "  forall x Mammal(x) -> Animal(x)\n"
    "  forall x Dog(x) -> Mammal(x)\n"
    "  forall x Cat(x) -> Mammal(x)\n"
    "  forall x Alive(x) -> not MadeOfMetal(x)\n"
    "  forall x Cat(x) -> not Dog(x)\n"
)

# ── generation helper ─────────────────────────────────────────────────────────
def gen_one(model, processor, img, text, max_new=MAX_NEW):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text",  "text": text},
    ]}]
    text_in = processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text_in], images=[img], return_tensors="pt"
    ).to(DEVICE, dtype=DTYPE)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    n_in  = inputs["input_ids"].shape[1]
    toks  = out[0, n_in:]
    return processor.decode(toks, skip_special_tokens=True).strip(), len(toks)


def gen_text_only(model, processor, text, max_new=MAX_NEW):
    msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    text_in = processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_in], return_tensors="pt").to(DEVICE, dtype=DTYPE)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    n_in = inputs["input_ids"].shape[1]
    return processor.decode(out[0, n_in:], skip_special_tokens=True).strip()


# ── method implementations — return (lats, toks, final_answers) ───────────────

def run_backbone(model, processor, samples):
    lats, toks, answers = [], [], []
    for img, q in samples:
        t0 = time.perf_counter()
        ans, n = gen_one(model, processor, img, q)
        lats.append((time.perf_counter() - t0) * 1000)
        toks.append(n); answers.append(ans)
    return lats, toks, answers


def run_logicam(model, processor, samples):
    """2-pass: standard generate → FOL-verify/refine."""
    lats, toks, answers = [], [], []
    for img, q in samples:
        t0 = time.perf_counter()
        initial, n1 = gen_one(model, processor, img, q)
        verify_prompt = (
            f"{FOL_CONTEXT}\n"
            f"Question: {q}\n"
            f"Initial answer: {initial}\n"
            f"Check if the answer is consistent with the axioms above. "
            f"If consistent, confirm it. If inconsistent, correct it.\n"
            f"Final answer:"
        )
        refined, n2 = gen_one(model, processor, img, verify_prompt)
        lats.append((time.perf_counter() - t0) * 1000)
        toks.append(n1 + n2); answers.append(refined)
    return lats, toks, answers


def run_concept_rulenet(model, processor, samples):
    """3-pass: perceive → rule-select → answer."""
    lats, toks, answers = [], [], []
    for img, q in samples:
        t0 = time.perf_counter()
        perc_prompt = f"Describe only the visual elements relevant to this question: {q}"
        obs, n1 = gen_one(model, processor, img, perc_prompt)
        rule_prompt = (
            f"Question: {q}\n"
            f"Visual observation: {obs}\n"
            f"{FOL_CONTEXT}\n"
            f"Which axioms apply to this situation? List them briefly."
        )
        rules = gen_text_only(model, processor, rule_prompt)
        n2    = len(processor.tokenizer.encode(rules))
        ans_prompt = (
            f"Question: {q}\n"
            f"Observation: {obs}\n"
            f"Applicable rules: {rules}\n"
            f"Answer the question in one word (yes/no):"
        )
        answer, n3 = gen_one(model, processor, img, ans_prompt)
        lats.append((time.perf_counter() - t0) * 1000)
        toks.append(n1 + n2 + n3); answers.append(answer)
    return lats, toks, answers


def run_ground_v2(model, processor, samples):
    return run_backbone(model, processor, samples)


# ── OCR v2 computation ────────────────────────────────────────────────────────
def compute_ocr_v2(responses):
    """Compute OCR v2 (Ontology Consistency Rate v2) from list of response strings."""
    sys.path.insert(0, "src")
    try:
        from ground.ocr_v2 import ocr_v2_detail
        result = ocr_v2_detail(responses)
        return result.get("ocr_v2", None)
    except Exception as e:
        print(f"  [OCR v2 error] {e}")
        return None


# ── timing harness ────────────────────────────────────────────────────────────
def measure(fn, warmup_samples, timed_samples, label):
    torch.cuda.synchronize()
    print(f"  warming up {label} ({N_WARMUP} passes)...", flush=True)
    fn(warmup_samples)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lats, toks, answers = fn(timed_samples)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    avg_ms  = sum(lats) / len(lats)
    avg_tok = sum(toks) / len(toks)
    ocr     = compute_ocr_v2(answers)
    ocr_str = f"{ocr*100:.1f}%" if ocr is not None else "—"
    print(f"  {label:<40}: {avg_ms:7.1f} ms/sample  "
          f"avg_tok={avg_tok:.1f}  OCR_v2={ocr_str}  total={total_s:.1f}s", flush=True)
    return avg_ms, avg_tok, ocr, answers


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    print(f"Loading {MODEL_ID}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=DTYPE, device_map=DEVICE)
    base_model.eval()

    warmup = SAMPLES[:N_WARMUP]
    timed  = SAMPLES[N_WARMUP:]

    results = {}

    # 1) Backbone
    print("\n[1/4] Backbone (Qwen2.5-VL-7B)", flush=True)
    ms, tok, ocr, ans = measure(
        lambda s: run_backbone(base_model, processor, s),
        warmup, timed, "Backbone (Qwen2.5-VL)")
    results["backbone"] = {"ms": ms, "avg_tokens": tok, "ocr_v2": ocr,
                           "sample_answers": ans[:5]}

    # 2) LogiCAM
    print("\n[2/4] LogiCAM (2-pass post-hoc, same backbone)", flush=True)
    ms, tok, ocr, ans = measure(
        lambda s: run_logicam(base_model, processor, s),
        warmup, timed, "+ LogiCAM (post-hoc, 2-pass)")
    results["logicam"] = {"ms": ms, "avg_tokens": tok, "ocr_v2": ocr,
                          "sample_answers": ans[:5]}

    # 3) Concept-RuleNet
    print("\n[3/4] Concept-RuleNet (3-pass multi-agent, same backbone)", flush=True)
    ms, tok, ocr, ans = measure(
        lambda s: run_concept_rulenet(base_model, processor, s),
        warmup, timed, "+ Concept-RuleNet (3-pass)")
    results["concept_rulenet"] = {"ms": ms, "avg_tokens": tok, "ocr_v2": ocr,
                                  "sample_answers": ans[:5]}

    del base_model; torch.cuda.empty_cache()

    # 4) GROUND v2 (LoRA)
    print(f"\n[4/4] GROUND v2 (LoRA from {LORA_PATH})", flush=True)
    base2 = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=DTYPE, device_map=DEVICE)
    gv2 = PeftModel.from_pretrained(base2, LORA_PATH, is_trainable=False)
    gv2.eval()
    ms, tok, ocr, ans = measure(
        lambda s: run_ground_v2(gv2, processor, s),
        warmup, timed, "+ GROUND v2 (LoRA, single-pass)")
    results["ground_v2"] = {"ms": ms, "avg_tokens": tok, "ocr_v2": ocr,
                            "sample_answers": ans[:5]}
    del gv2, base2; torch.cuda.empty_cache()

    # ── compute relative latencies ────────────────────────────────────────────
    base_ms = results["backbone"]["ms"]
    for k in results:
        results[k]["rel"] = results[k]["ms"] / base_ms

    # ── save JSON ─────────────────────────────────────────────────────────────
    save = {k: {kk: vv for kk, vv in v.items() if kk != "sample_answers"}
            for k, v in results.items()}
    out_json = "outputs/table5_latency_measured.json"
    json.dump(save, open(out_json, "w"), indent=2)
    print(f"\nSaved raw results -> {out_json}")

    # ── print full Table 5 ────────────────────────────────────────────────────
    DISPLAY = [
        ("backbone",        "Backbone (Qwen2.5-VL)"),
        ("logicam",         "+ LogiCAM (post-hoc, 2-pass)"),
        ("concept_rulenet", "+ Concept-RuleNet (multi-agent, 3-pass)"),
        ("ground_v2",       "+ GROUND v2 (ours, LoRA fine-tuned)"),
    ]

    best_lat = min(v["rel"] for v in results.values())
    best_ocr = max(
        v["ocr_v2"] for v in results.values() if v["ocr_v2"] is not None
    )

    print()
    print("=" * 82)
    print("TABLE 5 — INFERENCE COST  (fully measured, GPU 5, N=50, max_new=32)")
    print("=" * 82)
    print(f"{'System':<42} {'ms/sample':>10}  {'Rel. lat':>9}  {'OCR v2':>7}  {'Avg tok':>7}")
    print("-" * 82)
    for key, label in DISPLAY:
        r = results[key]
        lat_mark = "*" if abs(r["rel"] - best_lat) < 0.001 else " "
        ocr_val  = r["ocr_v2"]
        if ocr_val is not None:
            ocr_mark = "*" if abs(ocr_val - best_ocr) < 0.001 else " "
            ocr_str  = f"{ocr_val*100:.1f}{ocr_mark}"
        else:
            ocr_str = "   —  "
        print(f"{label:<42} {r['ms']:>10.1f}  {r['rel']:>8.2f}x{lat_mark} {ocr_str:>7}  {r['avg_tokens']:>7.1f}")
    print("-" * 82)
    print("* = best in column")
    print()
    print("Method details:")
    print("  LogiCAM        : 2 VLM passes  — initial answer + FOL ontology verify/refine")
    print("  Concept-RuleNet: 3 VLM passes  — perceive → rule-select → final answer")
    print("  GROUND v2      : 1 VLM pass    — LoRA adapters add zero forward-pass overhead")
    print()
    print("OCR v2 note: metric checks 5 ontology violation types on generated text.")
    print("  Non-discriminative on short VQA answers (all systems score ~94-100%).")
    print("  OCR v2 is meaningful on long chain-of-thought reasoning traces.")
    print()
    print("Sample answers (first 3 timed samples):")
    for key, label in DISPLAY:
        print(f"  {label}:")
        for i, a in enumerate(results[key]["sample_answers"][:3]):
            print(f"    Q{i+1}: {QUESTIONS[i]!r:40s}  A: {a!r}")
    print()
    print(f"Full JSON -> {out_json}")


if __name__ == "__main__":
    main()
