"""Stage-2 training mixture — leakage-safe against the frozen eval protocol.

Eval (ground/eval/datasets.py) uses: POPE test, GQA val_balanced,
ScienceQA-IMG test, MMMU validation, A-OKVQA validation, OK-VQA train-split
seed-shuffled SUBSET, MuSLR train-split seed-shuffled SUBSET.

Training therefore draws from:
  aokvqa train | scienceqa train | gqa train_balanced (first-N window)
  okvqa: the COMPLEMENT of every eval subset used (eval seeds 0-4 recorded)
  muslr: complement likewise
  pope-style: NOT trained on POPE at all (its test set is eval-only);
      yes/no grounding comes from VG-based synthetic polling later if needed.

Each sample: {image, prompt, answer, concepts} where concepts are lexicon
matches of the gold answer (for L_ground).
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Set

EVAL_SEEDS = (0, 1, 2, 3, 4)


def _eval_subset_ids(n_total: int, n_eval: int, seed: int) -> Set[int]:
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return set(idx[:n_eval])


def gqa_train_ids(per_ds: int = 3000, seed: int = 0) -> Set[int]:
    """Exactly the train_balanced indices load_train_mixture(seed) draws
    for GQA, by replaying its rng consumption (shuffle aokvqa-range,
    shuffle scienceqa-range, shuffle gqa-range). Used by the gqa_dev
    loader to build a leakage-safe complement pool."""
    import datasets as hf
    lens = []
    for repo, split in (("HuggingFaceM4/A-OKVQA", "train"),
                        ("lmms-lab/ScienceQA-IMG", "train"),
                        ("vikhyatk/gqa", "train_balanced")):
        lens.append(len(hf.load_dataset(repo, split=split)))
    rng = random.Random(seed)
    for n in lens[:2]:
        ids = list(range(n)); rng.shuffle(ids)
    ids = list(range(lens[2])); rng.shuffle(ids)
    return set(ids[:per_ds])


def load_train_mixture(per_ds: int = 3000, seed: int = 0,
                       eval_n: int = 600) -> List[Dict]:
    import datasets as hf
    from ..eval.datasets import _mc_prompt, LETTERS
    rng = random.Random(seed)
    out: List[Dict] = []

    def add(image, prompt, answer, ds):
        out.append(dict(image=image, prompt=prompt, answer=str(answer),
                        dataset=ds))

    # A-OKVQA train (MC, letter answers)
    ds = hf.load_dataset("HuggingFaceM4/A-OKVQA", split="train")
    ids = list(range(len(ds))); rng.shuffle(ids)
    for i in ids[:per_ds]:
        r = ds[i]
        opts = list(r["choices"])
        gi = int(r["correct_choice_idx"])
        add(r["image"], _mc_prompt(r["question"], opts),
            f"{LETTERS[gi]}. {opts[gi]}", "aokvqa")

    # ScienceQA-IMG train (MC)
    ds = hf.load_dataset("lmms-lab/ScienceQA-IMG", split="train")
    ids = list(range(len(ds))); rng.shuffle(ids)
    for i in ids[:per_ds]:
        r = ds[i]
        opts = list(r["choices"]); gi = int(r["answer"])
        if gi >= len(opts):
            continue
        add(r["image"], _mc_prompt(r["question"], opts, r.get("hint") or ""),
            f"{LETTERS[gi]}. {opts[gi]}", "scienceqa")

    # GQA train_balanced (short answers)
    try:
        ds = hf.load_dataset("vikhyatk/gqa", split="train_balanced")
        ids = list(range(len(ds))); rng.shuffle(ids)
        for i in ids[:per_ds]:
            r = ds[i]
            qa = r.get("qa") or []
            if not qa:
                continue
            add(r["image"], qa[0]["question"].strip() +
                "\nAnswer the question using a single word or phrase.",
                qa[0]["answer"], "gqa")
    except Exception:
        pass

    # OK-VQA: complement of ALL eval subsets (seeds 0-4)
    ds = hf.load_dataset("Multimodal-Fatima/OK-VQA_train", split="train")
    banned: Set[int] = set()
    for s in EVAL_SEEDS:
        banned |= _eval_subset_ids(len(ds), eval_n, s)
    ids = [i for i in range(len(ds)) if i not in banned]
    rng.shuffle(ids)
    for i in ids[:per_ds]:
        r = ds[i]
        golds = r.get("answers") or [r.get("answer", "")]
        add(r["image"], r["question"].strip() +
            "\nAnswer the question using a single word or phrase.",
            golds[0] if golds else "", "okvqa")

    # MuSLR: complement of eval subsets
    ds = hf.load_dataset("Aiden0526/MuSLR", split="train")
    banned = set()
    for s in EVAL_SEEDS:
        banned |= _eval_subset_ids(len(ds), eval_n, s)
    ids = [i for i in range(len(ds)) if i not in banned]
    rng.shuffle(ids)
    import ast
    for i in ids[:per_ds]:
        r = ds[i]
        ctx = str(r.get("full_context") or "").strip()
        choices = r.get("choices") or []
        if isinstance(choices, str):
            try:
                choices = ast.literal_eval(choices)
            except Exception:
                choices = []
        ans = str(r["answer"]).strip()
        if choices and len(ans) == 1 and ans.upper() in LETTERS[:len(choices)]:
            gi = ord(ans.upper()) - ord("A")
            add(r["image"], _mc_prompt(str(r["question"]),
                                       [str(c) for c in choices], ctx),
                f"{LETTERS[gi]}. {choices[gi]}", "muslr")
        else:
            add(r["image"], (ctx + "\n" if ctx else "") + str(r["question"])
                + "\nAnswer with exactly one word: True or False.",
                ans, "muslr")

    rng.shuffle(out)
    return out
