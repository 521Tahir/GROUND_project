"""Benchmark adapters — FROZEN under R3 after E02 sign-off.

Uniform record schema:
  {id, image, question, prompt, kind, options?, gold_idx?, gold?, golds?,
   split_tag?}
kind ∈ {yesno, mc, open_exact, open_vqa, open_relaxed}

Subset selection is seed-shuffled and deterministic; the full available
evaluation split is used when n is None.
"""
from __future__ import annotations

import ast
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional

LETTERS = "ABCDEFGHIJ"


def _mc_prompt(question: str, options: List[str], context: str = "") -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    head = (context.strip() + "\n") if context else ""
    return (f"{head}{question}\n{opts}\n"
            f"Answer with the option's letter from the given choices directly.")


def _subset(n_total: int, n: Optional[int], seed: int) -> List[int]:
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[: n or n_total])


def load_benchmark(name: str, n: Optional[int] = None, seed: int = 0
                   ) -> List[Dict]:
    import datasets as hf
    out: List[Dict] = []

    if name == "pope":
        ds = hf.load_dataset("lmms-lab/POPE", split="test")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            out.append(dict(
                id=f"pope/{i}", image=r["image"],
                question=r["question"],
                prompt=r["question"].strip() +
                       " Answer the question using a single word or phrase.",
                kind="yesno", gold=r["answer"].strip().lower() == "yes",
                split_tag=r.get("category", "unknown"),    # rand/pop/adv
                image_source=r.get("image_source")))       # E37/E39: COCO file stem (additive)

    elif name == "mme_hal":
        # E27 (additive, 2026-09-30): MME hallucination-related subsets (existence / count / position /
        # color), yes/no; the official prompt already ends with "Please answer yes or no."
        ds = hf.load_dataset("lmms-lab/MME", split="test")
        keep = [i for i, c in enumerate(ds["category"]) if c in ("existence", "count", "position", "color")]
        for i in _subset(len(keep), n, seed):
            r = ds[keep[i]]
            out.append(dict(id=f"mme/{r['question_id']}", image=r["image"], question=r["question"],
                            prompt=r["question"].strip(), kind="yesno",
                            gold=r["answer"].strip().lower() == "yes", split_tag=r["category"]))

    elif name == "hallusionbench":
        # E27 (additive): HallusionBench image split (VD + VS), yes/no on gt_answer ("1" = yes)
        ds = hf.load_dataset("lmms-lab/HallusionBench", split="image")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            q = r["question"].strip()
            if not q.lower().endswith(("yes or no", "yes or no.", "?")):
                q = q + " Answer yes or no."
            out.append(dict(id=f"hb/{r['category']}/{r['subcategory']}/{r['set_id']}/{r['figure_id']}/{r['question_id']}",
                            image=r["image"], question=r["question"], prompt=q, kind="yesno",
                            gold=str(r["gt_answer"]).strip() == "1", split_tag=r["category"]))

    elif name == "presence_dev":
        # v4.0 GROUND-X grounding DEV split (ADR-005 §1): POPE-style existence
        # queries on held-out COCO-TRAIN images built by
        # scripts/build_coco_grounding.py. Used for every selection decision;
        # never touches COCO-val (the POPE/CHAIR/AMBER pool).
        import io, json, os, zipfile
        from PIL import Image
        data = Path(os.environ["GROUND_DATA"])
        rows = [json.loads(l) for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "dev_presence.jsonl")]
        zf = zipfile.ZipFile(data / "coco" / "train2014.zip") \
            if any("file" in r for r in rows[:1]) else None
        for i in _subset(len(rows), n, seed):
            r = rows[i]
            # 2026-09-25: rows may carry an image "path" (grounding_med, Table XVII)
            img = (Image.open(r["path"]) if "path" in r else
                   Image.open(io.BytesIO(zf.read(f"train2014/{r['file']}")))).convert("RGB")
            q = f"Is there a {r['concept']} in the image?"
            out.append(dict(
                id=f"presence_dev/{r['image_id']}/{r['cid']}", image=img,
                question=q,
                prompt=q + " Answer the question using a single word or phrase.",
                kind="yesno", gold=bool(r["gold"]), split_tag="dev"))

    elif name == "presence_dev_adv":
        # v4.2.2 POPE-style adversarial negatives on the grounding DEV images
        # (scripts/build_presence_dev_adv.py); positives as in presence_dev.
        import io, json, os, zipfile
        from PIL import Image
        data = Path(os.environ["GROUND_DATA"])
        rows = [json.loads(l) for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "dev_presence_adv.jsonl")]
        zf = zipfile.ZipFile(data / "coco" / "train2014.zip")
        for i in _subset(len(rows), n, seed):
            r = rows[i]
            img = Image.open(io.BytesIO(zf.read(f"train2014/{r['file']}"))).convert("RGB")
            q = f"Is there a {r['concept']} in the image?"
            out.append(dict(
                id=f"presence_dev_adv/{r['image_id']}/{r['cid']}", image=img,
                question=q,
                prompt=q + " Answer the question using a single word or phrase.",
                kind="yesno", gold=bool(r["gold"]), split_tag="dev"))

    elif name == "presence_dev_hyper":
        # v4.2.0 hypernym existence DEV set (scripts/build_hyper_presence.py):
        # category-level claims with COCO-supercategory gold on the same
        # held-out COCO-TRAIN images; never touches COCO-val.
        import io, json, os, zipfile
        from PIL import Image
        data = Path(os.environ["GROUND_DATA"])
        rows = [json.loads(l) for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "dev_presence_hyper.jsonl")]
        zf = zipfile.ZipFile(data / "coco" / "train2014.zip")
        for i in _subset(len(rows), n, seed):
            r = rows[i]
            img = Image.open(io.BytesIO(zf.read(f"train2014/{r['file']}"))).convert("RGB")
            out.append(dict(
                id=f"presence_dev_hyper/{r['image_id']}/{r['hyper']}", image=img,
                question=r["question"],
                prompt=r["question"] + " Answer the question using a single word or phrase.",
                kind="yesno", gold=bool(r["gold"]), split_tag="dev"))

    elif name in ("vqa_rad", "vqa_rad_dev", "slake", "slake_dev", "slake_trainq"):
        # 2026-09-25 (Table XVII, cross-domain): full TEST splits, English only for
        # SLAKE. Closed yes/no questions are scored as yes/no; every other answer by
        # strict normalized exact match (GQA protocol). `group` = closed/open, reported
        # as accgrp_closed / accgrp_open alongside overall accuracy.
        import io, json, os
        from PIL import Image
        med = Path(os.environ["GROUND_DATA"]) / "medvqa"
        sfx = " Answer the question using a single word or phrase."
        items = []; IMGNAME = {}
        if name in ("vqa_rad", "vqa_rad_dev"):
            import pandas as pd, hashlib
            df = pd.read_parquet(next((med / "vqa_rad" / "data").glob("test-*.parquet")))
            if name == "vqa_rad_dev":
                # 2026-09-26: VQA-RAD TRAIN rows on images absent from the test split (734), DEV only
                test_h = set(df.image.map(lambda b: hashlib.md5(b["bytes"]).hexdigest()))
                df = pd.read_parquet(next((med / "vqa_rad" / "data").glob("train-*.parquet")))
                df = df[~df.image.map(lambda b: hashlib.md5(b["bytes"]).hexdigest()).isin(test_h)]
            for i, r in df.iterrows():
                a = str(r["answer"]).strip()
                items.append((f"{name}/{i}", lambda b=r["image"]["bytes"]:
                              Image.open(io.BytesIO(b)), r["question"], a,
                              "closed" if a.lower() in ("yes", "no") else "open"))
        else:
            # slake_dev = SLAKE VALIDATION split (image-disjoint from test), DEV-only (2026-09-26)
            # slake_trainq = SLAKE TRAIN questions, used only for cross-fitted (out-of-fold) DEV fits
            split = {"slake_dev": "validation", "slake_trainq": "train"}.get(name, "test")
            for r in json.load(open(med / "slake" / f"{split}.json")):
                if r.get("q_lang") != "en":
                    continue
                IMGNAME[f"{name}/{r['qid']}"] = r["img_name"]
                items.append((f"{name}/{r['qid']}", lambda pth=med / "slake" / "imgs" / r["img_name"]:
                              Image.open(pth), r["question"], str(r["answer"]).strip(),
                              "closed" if r["answer_type"] == "CLOSED" else "open"))
        for i in _subset(len(items), n, seed):
            rid, load, q, a, grp = items[i]
            q = q.strip(); q = q[0].upper() + q[1:] if q else q
            rec = dict(id=rid, image=load().convert("RGB"), question=q,
                       prompt=q + sfx, group=grp, gold=a, image_name=IMGNAME.get(rid, ""))
            if a.lower() in ("yes", "no"):
                rec.update(kind="yesno", gold=a.lower() == "yes", split_tag=grp)
            else:
                rec.update(kind="open_exact")
            out.append(rec)

    elif name == "gqa_dev":
        # E10 dev split: complement of every training seed's GQA draw
        # (train_balanced has 72,140 rows; the previous fixed 200k offset
        # was out of bounds and yielded n=0 — HARNESS_CHANGELOG 2026-09-10)
        from ..data.train_mix import gqa_train_ids
        ds = hf.load_dataset("vikhyatk/gqa", split="train_balanced")
        banned: set = set()
        for s in range(5):
            banned |= gqa_train_ids(seed=s)
        pool = [i for i in range(len(ds)) if i not in banned]
        idxs = [pool[j] for j in _subset(len(pool), n, seed)]
        for i in idxs:
            r = ds[i]
            qa = r.get("qa", [])
            if not qa:
                continue
            q = qa[0]
            out.append(dict(
                id=f"gqa_dev/{i}", image=r["image"], question=q["question"],
                prompt=q["question"].strip() +
                       "\nAnswer the question using a single word or phrase.",
                kind="open_exact", gold=q["answer"]))

    elif name == "gqa":
        # official reporting split: testdev_balanced (val_balanced runs ~10
        # points hot for models trained on GQA train — see HARNESS_CHANGELOG
        # 2026-09-04, found during E02 before any GROUND v2 score existed)
        ins = hf.load_dataset("lmms-lab/GQA", "testdev_balanced_instructions",
                              split="testdev")
        ims = hf.load_dataset("lmms-lab/GQA", "testdev_balanced_images",
                              split="testdev")
        img_of = {r["id"]: r["image"] for r in ims}
        for i in _subset(len(ins), n, seed):
            r = ins[i]
            out.append(dict(
                id=f"gqa/{r['id']}", image=img_of[r["imageId"]],
                question=r["question"],
                prompt=r["question"].strip() +
                       "\nAnswer the question using a single word or phrase.",
                kind="open_exact", gold=r["answer"]))

    elif name == "scienceqa":
        ds = hf.load_dataset("lmms-lab/ScienceQA-IMG", split="test")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            options = list(r["choices"])
            gold_idx = int(r["answer"])
            hint = r.get("hint") or ""
            out.append(dict(
                id=f"scienceqa/{i}", image=r["image"], question=r["question"],
                prompt=_mc_prompt(r["question"], options, hint),
                kind="mc", options=options, gold_idx=gold_idx))

    elif name == "mmmu":
        ds = hf.load_dataset("lmms-lab/MMMU", split="validation")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            try:
                options = r["options"]
                if isinstance(options, str):
                    options = ast.literal_eval(options)
            except Exception:
                continue
            if not isinstance(options, list) or not options \
                    or len(options) > len(LETTERS):
                continue
            ans = str(r["answer"]).strip().upper()
            if len(ans) != 1 or ans not in LETTERS[: len(options)]:
                continue
            img = None
            for k in ("image_1", "image"):
                if r.get(k) is not None:
                    img = r[k]
                    break
            if img is None:
                continue
            q = r["question"].replace("<image 1>", "").strip()
            out.append(dict(
                id=f"mmmu/{i}", image=img, question=q,
                prompt=_mc_prompt(q, [str(o) for o in options]),
                kind="mc", options=[str(o) for o in options],
                gold_idx=ord(ans) - ord("A")))

    elif name == "aokvqa":
        ds = hf.load_dataset("HuggingFaceM4/A-OKVQA", split="validation")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            options = list(r["choices"])
            out.append(dict(
                id=f"aokvqa/{i}", image=r["image"], question=r["question"],
                prompt=_mc_prompt(r["question"], options),
                kind="mc", options=options,
                gold_idx=int(r["correct_choice_idx"])))

    elif name == "okvqa":
        ds = hf.load_dataset("Multimodal-Fatima/OK-VQA_train", split="train")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            golds = r.get("answers") or []
            if isinstance(golds, str):
                golds = [golds]
            if not golds and r.get("answer"):
                golds = [r["answer"]] * 3
            out.append(dict(
                id=f"okvqa/{i}", image=r["image"], question=r["question"],
                prompt=r["question"].strip() +
                       "\nAnswer the question using a single word or phrase.",
                kind="open_vqa", golds=[str(g) for g in golds]))

    elif name == "muslr":
        ds = hf.load_dataset("Aiden0526/MuSLR", split="train")
        for i in _subset(len(ds), n, seed):
            r = ds[i]
            ctx = str(r.get("full_context") or "").strip()
            q = str(r["question"]).strip()
            choices = r.get("choices") or []
            if isinstance(choices, str):
                try:
                    choices = ast.literal_eval(choices)
                except Exception:
                    choices = []
            ans = str(r["answer"]).strip()
            if choices:
                gi = None
                if len(ans) == 1 and ans.upper() in LETTERS[: len(choices)]:
                    gi = ord(ans.upper()) - ord("A")
                elif ans in choices:
                    gi = choices.index(ans)
                if gi is None:
                    continue
                out.append(dict(
                    id=f"muslr/{i}", image=r["image"], question=q,
                    prompt=_mc_prompt(q, [str(c) for c in choices], ctx),
                    kind="mc", options=[str(c) for c in choices], gold_idx=gi,
                    split_tag=f"depth{r.get('depth', -1)}"))
            else:
                out.append(dict(
                    id=f"muslr/{i}", image=r["image"], question=q,
                    prompt=(ctx + "\n" if ctx else "") + q +
                           "\nAnswer with exactly one word: True or False.",
                    kind="open_relaxed", gold=ans,
                    split_tag=f"depth{r.get('depth', -1)}"))
    else:
        raise ValueError(f"unknown benchmark {name}")
    return out
