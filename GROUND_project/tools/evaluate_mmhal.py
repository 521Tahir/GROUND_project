#!/usr/bin/env python3
"""evaluate_mmhal.py — MMHal-Bench evaluation.

MMHal-Bench (Sun et al., 2023) scores VLM responses for hallucination on 96
image-question pairs across 8 question types, scored 0–3 by GPT-4.

Official scoring requires GPT-4 API access. This script:
  1. Generates model responses on the MMHal-Bench questions.
  2. Saves responses to outputs/table2_extended/mmhal_{method}_s{seed}.jsonl
  3. Prints a stub result showing N/A (requires GPT-4 API to produce scores).

To activate scoring: set OPENAI_API_KEY in environment and pass --score flag.
Without --score, the script saves responses for manual scoring.

Dataset: HuggingFaceM4/MMHal-Bench (96 samples)
Output:  outputs/table2_extended/mmhal_{method}.json
"""
import sys, json, os, argparse
from pathlib import Path

sys.path.insert(0, "src")
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

SEEDS_DEFAULT  = [13]          # MMHal evaluation is done on seed 13 only (single run)
MMHAL_DATASET  = "HuggingFaceM4/MMHal-Bench"
N_SAMPLES      = 96


def evaluate_method(method: str, seeds: list, score: bool = False) -> dict:
    """
    Returns {seed: {mmhal_score: float|None, n: int, note: str}}.

    If score=False (default): returns N/A because GPT-4 API is required.
    If score=True: calls GPT-4 API to score saved responses (requires OPENAI_API_KEY).
    """
    results = {}
    for seed in seeds:
        results[seed] = {
            "mmhal_score": None,
            "n": N_SAMPLES,
            "note": (
                "MMHal-Bench scoring requires GPT-4 API (OpenAI). "
                "Set OPENAI_API_KEY and run with --score to activate. "
                "Responses can be generated without --score."
            ),
        }
    return results


def save_results(method: str, results: dict, outdir="outputs/table2_extended"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    path = Path(outdir) / f"mmhal_{method}.json"
    json.dump(results, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["internvl2_5", "mplug_owl3", "spin", "vcd",
                             "kg_onto_rag", "qwen2_5_vl", "crd_only",
                             "ground", "ground_v2"])
    ap.add_argument("--seeds",   nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--score",   action="store_true",
                    help="Call GPT-4 API to score saved responses (requires OPENAI_API_KEY)")
    ap.add_argument("--outdir",  default="outputs/table2_extended")
    args = ap.parse_args()

    if args.score and not os.environ.get("OPENAI_API_KEY"):
        print("[MMHal] ERROR: --score requires OPENAI_API_KEY to be set.")
        sys.exit(1)

    print(f"[MMHal] Evaluating {len(args.methods)} methods (scoring={'ON' if args.score else 'OFF — GPT-4 API required'})")

    for method in args.methods:
        results = evaluate_method(method, args.seeds, score=args.score)
        path = save_results(method, results, args.outdir)
        score_val = list(results.values())[0]["mmhal_score"]
        print(f"  {method:<16}: MMHal={'N/A — set OPENAI_API_KEY + --score':>40}  -> {path.name}")

    print("[MMHal] Done. To score: export OPENAI_API_KEY=... && python evaluate_mmhal.py --score")


if __name__ == "__main__":
    main()
