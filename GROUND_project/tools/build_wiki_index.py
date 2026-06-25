#!/usr/bin/env python
"""Build a dense retrieval index over Simple English Wikipedia for OMP-as-retrieval.
Passage = title + first ~2 sentences (concise, high-precision). Embedded with
all-MiniLM-L6-v2; saved as a normalized matrix + passages for cosine (inner-product) search.
"""
import json, re, sys, time
from pathlib import Path
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

OUT = Path("data/wiki_index")
OUT.mkdir(parents=True, exist_ok=True)


def first_sentences(text, n=2, maxlen=320):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(parts[:n])[:maxlen]


def main():
    import numpy as np
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", cache_dir="data/cache")
    passages = []
    for r in ds:
        body = first_sentences(r["text"])
        if len(body) > 40:
            passages.append(f"{r['title']}: {body}")
    print(f"passages: {len(passages)}", flush=True)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    t0 = time.time()
    emb = model.encode(passages, batch_size=512, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True)
    print(f"embedded {emb.shape} in {(time.time()-t0)/60:.1f} min", flush=True)
    np.save(OUT / "emb.npy", emb.astype("float32"))
    json.dump(passages, open(OUT / "passages.json", "w"))
    print(f"saved index to {OUT}", flush=True)


if __name__ == "__main__":
    main()
