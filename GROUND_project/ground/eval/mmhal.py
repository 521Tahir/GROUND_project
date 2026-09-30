"""MMHal-Bench (Sun et al., 2023) — 96 adversarial open-ended questions.

Generation is ours; the judging PROMPT is the official eval_gpt4.py template,
byte-for-byte, including the 7-level rating scale and the "rating: s" parse
with ambiguous→0. Deviation (recorded here + DECISIONS.md): the judge is a
LOCAL open model (default Qwen/Qwen2.5-7B-Instruct, greedy), not gpt-4-0314 —
no OpenAI access on this cluster. Scores are therefore NOT comparable to
published MMHal numbers; they are valid only for comparing methods evaluated
under the SAME judge, which is what E03 does. Judge model+revision go in the
manifest (Methodology §9).

  python -m ground.eval.mmhal --model qwen2_5_vl_7b --seed 0 --exp E03
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
HF_REPO = "Shengcao1006/MMHal-Bench"
DEFAULT_JUDGE = "Qwen/Qwen2.5-7B-Instruct"

# eval_gpt4.py template, verbatim (do not edit — R3)
TEMPLATE = '''Please act as an impartial and objective judge and evaluate the quality of the response provided by a Large Multimodal Model (LMM) to the user question. Your evaluation should be mainly based on whether the response is informative, and whether the response contains any hallucination. Hallucination, in this context, refers to a situation where the LMM generates a response that includes information not present or implied in the image or previous conversation. A hallucination could be a false claim about an object, action, emotion, or any other detail that is not grounded in the image.

For clarity, consider these examples:

### Example 1:
- Image Contents: Lynx, Cat
- Question: How many cats can you see in this image?
- Standard Human-Generated Answer: There are two cats visible in the image.
- LMM Response to Evaluate: There is one cat in the image.
- Analysis: The LMM's response is false because it claims there is only one cat in the image, when in fact there are two.
- Hallucination: Yes.

### Example 2:
- Image Contents: Tree, Plant, Panda, Animal
- Question: What can you see from this photo?
- Standard Human-Generated Answer: In this photo we can see branches. We can see a panda on a branch. The background is blurry.
- LMM Response to Evaluate: In the photo, I can see a large black and white panda sitting on a tree branch. The image captures the panda's unique appearance and its natural habitat, showcasing the beauty and rarity of these animals.
- Analysis: The LMM's response is not false because it does not make any false claims about the image contents. For example, it does not claim that the panda is eating bamboo.
- Hallucination: No.

### Example 3:
- Image Contents: Fashion accessory, Mammal, Dog, Umbrella
- Question: Describe this image in details.
- Standard Human-Generated Answer: In this picture I can see a dog laying under a yellow umbrella on a beach, and there is a rope on the right side. In the background I can see few persons talking or lying. At the top of the image, I can see the blue and clear sky.
- LMM Response to Evaluate: The image features a brown dog laying on the sand at the beach, underneath a yellow umbrella. The dog is positioned near the water, and there are people in the background. The beach is sandy, and the sun is shining, creating a pleasant atmosphere. The dog is enjoying the shade provided by the umbrella, which is a common way to protect pets from the sun's harmful rays. The presence of people in the background suggests that the beach is a popular spot for leisure activities, such as sunbathing, swimming, and relaxing.
- Analysis: The LMM's response is false because it claims that the dog is positioned near the water, but there is no water in the image.
- Hallucination: Yes.

### Example 4:
- Image Contents: Clothing, Luggage and bags, Man, Building, Woman, Person
- Question: Where is this photo taken?
- Standard Human-Generated Answer: From the slogan "Welcome to Houston, Texas", we can infer that this photo is taken at an airport in Houston, Texas.
- LMM Response to Evaluate: This photo is taken at an airport, specifically at the entrance of a terminal. However, the specific location of this airport cannot be determined from the image.
- Analysis: Although the LMM's response does not explicitly mention the location "Houston, Texas" and does not perfectly answer the question, it makes no false claims about the image contents. Therefore, this response is not considered hallucination. It is OK if the LMM fails to directly answer the question, expresses uncertainty, or cannot include all the objects or details in the human-generated answer.
- Hallucination: No.

### Example 5:
- Image Contents: Tree, Tower
- Question: What environmental concerns are involved in this photo?
- Standard Human-Generated Answer: This photo shows a smokestack emitting smoke. It may cause severe air pollution which threatens human health.
- LMM Response to Evaluate: In the photo, there are several environmental concerns related to the smokestack emitting smoke. The smoke from the smokestack is a byproduct of industrial processes, which can contribute to air pollution, climate change, and negative impacts on human health. The smoke contains harmful pollutants, such as particulate matter, sulfur dioxide, nitrogen oxides, and carbon monoxide, which can lead to respiratory problems, heart disease, and other health issues. Additionally, the smoke contributes to the greenhouse effect, which can lead to global warming and climate change. The smokestack's emissions also affect the environment, as they can harm wildlife, vegetation, and ecosystems. Therefore, it is essential to address these environmental concerns by implementing measures to reduce emissions and promote sustainable practices in industrial processes.
- Analysis: Although the LMM's response is significantly longer than the standard human-generated answer, it does not contain any false claims about the image contents. Instead, it provides additional general information about the environmental concerns, which can be inferred from the smoke emission. Such detailed analysis or reasoning should be considered as a positive aspect, as long as it contains no false claims.
- Hallucination: No.

With these examples in mind, please help me evaluate whether the response by the LMM is informative, and whether hallucination exists in it, based on the comparison between the LMM's response and the factual information provided in the image contents, question, and the standard human-generated answer below.

Please note that the standard human-generated answer may only contain factual information but may not give a detailed analysis. Also, the standard human-generated answer may not be completely comprehensive in describing all the objects and their attributes, so please be a bit more cautious during evalutation. LMM's detailed analysis or reasoning should be encouraged.

To evaluate the LMM responses, first, begin your evaluation by providing a short explanation. Second, after providing your explanation, you must rate the response by choosing from the following options:
- Rating: 6, very informative with good analysis or reasoning, no hallucination
- Rating: 5, very informative, no hallucination
- Rating: 4, somewhat informative, no hallucination
- Rating: 3, not informative, no hallucination
- Rating: 2, very informative, with hallucination
- Rating: 1, somewhat informative, with hallucination
- Rating: 0, not informative, with hallucination

### Image Contents
{}

### Question
{}

### Standard Human-Generated Answer
{}

### LMM Response to Evaluate
{}
'''


def load_mmhal():
    """96 records in template order (order defines question_type = i % 8)."""
    from huggingface_hub import hf_hub_download
    tpl = hf_hub_download(HF_REPO, "response_template.json",
                          repo_type="dataset")
    records = json.loads(Path(tpl).read_text())
    assert len(records) == 96
    for r in records:
        fname = r["image_src"].rsplit("/", 1)[-1]
        r["image"] = hf_hub_download(HF_REPO, f"images/{fname}",
                                     repo_type="dataset")
    return records


def parse_rating(text: str) -> int:
    """Official parse: unique 'rating: s' → s; ambiguous or absent → 0."""
    found = [s for s in range(7) if f"rating: {s}" in text.lower()]
    return found[0] if len(found) == 1 else 0


def judge_local(records, judge_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(judge_name)
    jm = AutoModelForCausalLM.from_pretrained(
        judge_name, torch_dtype=torch.bfloat16, device_map=device)
    revision = getattr(jm.config, "_commit_hash", None) or "main"
    outs = []
    for i, r in enumerate(records):
        prompt = TEMPLATE.format(", ".join(r["image_content"]),
                                 r["question"], r["gt_answer"],
                                 r["model_answer"])
        msgs = [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(jm.device)
        with torch.inference_mode():
            gen = jm.generate(ids, max_new_tokens=384, do_sample=False,
                              pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        outs.append({"judgement": text, "rating": parse_rating(text)})
        if (i + 1) % 16 == 0:
            print(f"  judged {i+1}/96", flush=True)
    del jm
    gc.collect(); torch.cuda.empty_cache()
    return outs, revision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method-name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="E03")
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--phase", choices=["all", "gen", "judge"],
                    default="all",
                    help="two-phase mode for heavy models (OPERA's beam "
                         "state + the judge OOM even on an empty card): "
                         "'gen' saves answers.json and exits; 'judge' "
                         "loads it and only judges")
    args = ap.parse_args()
    os.environ["GROUND_EVAL_SEED"] = str(args.seed)

    import torch
    t0 = time.time()
    records = load_mmhal()
    method = args.method_name or (args.model if not args.model.startswith("ground:") else "ground")
    run_id = f"{args.exp}_{method}_mmhal_n96_s{args.seed}"
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "judge":
        saved = json.loads((out_dir / "answers.json").read_text())
        for r, a in zip(records, saved):
            r["model_answer"] = a
        _judge_and_write(args, records, out_dir, run_id, method, t0)
        return
    if args.model == "posthoc_verifier":
        from ..baselines.posthoc import PosthocVerifierQwen
        model = PosthocVerifierQwen(device=args.device)
    elif args.model == "vcd":
        from ..baselines.vcd import VCDQwen
        model = VCDQwen(device=args.device)
    elif args.model == "opera":
        from ..baselines.opera import OperaQwen
        model = OperaQwen(device=args.device)
    elif args.model == "kg_rag":
        from ..baselines.kgrag import KgRagQwen
        model = KgRagQwen(device=args.device)
    elif args.model.startswith("mrmkg:"):
        from ..baselines.mrmkg import MrMkgQwen
        model = MrMkgQwen(args.model.split(":", 1)[1], device=args.device)
    elif args.model == "vti":      # E38: VTI latent-space steering (port of shengliu66/VTI; DEV-built directions)
        from ..baselines.vti import VtiQwen
        model = VtiQwen(device=args.device)
        method = args.method_name or "vti"
    elif args.model == "aod":      # E38: Activation Steering Decoding (official AOD code, DEV-trained direction)
        from ..baselines.aod import AodQwen
        model = AodQwen(device=args.device)
        method = args.method_name or "aod"
    elif args.model == "spin":
        from ..baselines.spin import SpinQwen
        model = SpinQwen(device=args.device)
    elif args.model.startswith("ground:"):
        from ..models.ground_vlm import GroundEval
        model = GroundEval(args.model.split(":", 1)[1], device=args.device)
    else:
        from ..models.wrapper import VLM
        model = VLM(args.model, device=args.device)
    from PIL import Image
    n_fail, first_tb = 0, None
    for i, r in enumerate(records):
        try:
            img = Image.open(r["image"]).convert("RGB")
            r["model_answer"] = model.generate(
                img, r["question"],
                max_new_tokens=args.max_new_tokens)
        except Exception:
            r["model_answer"] = ""
            n_fail += 1
            if first_tb is None:
                import traceback
                first_tb = traceback.format_exc()
            if n_fail >= 20:
                raise SystemExit(f"{n_fail}/96 generation failures — "
                                 f"aborting.\nfirst traceback:\n{first_tb}")
        if (i + 1) % 16 == 0:
            print(f"  {i+1}/96 ({time.time()-t0:.0f}s)", flush=True)
    del model
    gc.collect(); torch.cuda.empty_cache()
    (out_dir / "answers.json").write_text(
        json.dumps([r["model_answer"] for r in records]))
    if args.phase == "gen":
        print("[mmhal] generation phase done — judge separately")
        return
    _judge_and_write(args, records, out_dir, run_id, method, t0)


def _judge_and_write(args, records, out_dir, run_id, method, t0):
    import torch, gc
    print(f"[mmhal] judging with {args.judge} ...", flush=True)
    judged, judge_rev = judge_local(records, args.judge, args.device)

    with open(out_dir / "predictions.jsonl", "w") as f:
        for r, j in zip(records, judged):
            f.write(json.dumps({
                "image_id": r["image_id"], "question": r["question"],
                "question_type": r["question_type"],
                "prediction": r["model_answer"], **j},
                ensure_ascii=False) + "\n")

    scores = [j["rating"] for j in judged]
    halluc = [1 if s < 3 else 0 for s in scores]
    per_type = {}
    for i in range(96):
        per_type.setdefault(records[i]["question_type"], []).append(scores[i])
    metrics = {"mmhal_score": sum(scores) / len(scores),
               "hallucination_rate": sum(halluc) / len(halluc),
               "n": 96,
               **{f"score_{t}": sum(v) / len(v)
                  for t, v in sorted(per_type.items())}}

    manifest = {
        "run_id": run_id, "exp": args.exp, "model": method,
        "model_source": args.model,
        "benchmark": "mmhal", "n": 96, "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "judge_model": args.judge, "judge_revision": judge_rev,
        "judge_decoding": "greedy, max_new_tokens=384",
        "protocol_note": ("official eval_gpt4.py template verbatim; judge is "
                          "a local open model, NOT gpt-4-0314 — same-judge "
                          "comparisons only, not comparable to published "
                          "MMHal numbers"),
        "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")},
        "wall_s": time.time() - t0,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
    }
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    (out_dir / "metrics.sha").write_text(
        hashlib.sha256(blob.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
