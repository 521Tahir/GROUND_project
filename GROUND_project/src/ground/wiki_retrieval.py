"""OMP-as-retrieval: dense Simple-Wikipedia retrieval for knowledge-VQA augmentation.

High-precision + relevance-gated: embed the question, retrieve top-k Wikipedia passages by
cosine, and inject ONLY those above a similarity threshold (so noisy/irrelevant retrieval is
dropped — the failure mode of the old WordNet-RAG). Returns a concise prefix string.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np

_INDEX_DIR = Path("data/wiki_index")
_STATE = {"emb": None, "passages": None, "model": None}


def _load(device: str = "cuda"):
    if _STATE["emb"] is None:
        _STATE["emb"] = np.load(_INDEX_DIR / "emb.npy")  # [N, d] normalized float32
        _STATE["passages"] = json.load(open(_INDEX_DIR / "passages.json"))
    if _STATE["model"] is None:
        from sentence_transformers import SentenceTransformer
        _STATE["model"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    return _STATE


def _clean_query(prompt: str) -> str:
    # use the question line(s), drop the answer-format instruction and choices boilerplate
    q = prompt.split("\nChoices:")[0]
    q = re.sub(r"Answer (with|yes|the).*$", "", q, flags=re.I | re.M)
    q = q.replace("Context:", " ").strip()
    return q[:300]


import re as _re

_STOPWORDS = {"what", "is", "the", "a", "an", "are", "this", "that", "in", "on",
              "of", "to", "does", "do", "color", "colour", "kind", "type", "how",
              "many", "there", "picture", "image", "photo", "shown", "name"}


def _content_words(text: str) -> set:
    words = _re.findall(r"[a-zA-Z]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def _lexical_gate(query: str, passage: str) -> bool:
    """Reject high-cosine but topically unrelated matches (the dominant failure
    mode behind the -21 OK-VQA regression): require the query and the passage
    TITLE (text before the first colon) to share a content word."""
    title = passage.split(":", 1)[0]
    return bool(_content_words(query) & _content_words(title))


def wiki_facts(prompt: str, k: int = 1, threshold: float = 0.60, device: str = "cuda") -> List[str]:
    """High-precision retrieval: cosine >= threshold AND lexical title overlap.
    k defaults to 1 (a second, lower-ranked passage is more likely off-topic
    than additive). Pulls a wider candidate pool (k*5) before filtering since
    the lexical gate rejects most of the raw top-k."""
    st = _load(device)
    q = _clean_query(prompt)
    qv = st["model"].encode([q], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = st["emb"] @ qv
    pool = min(k * 5, len(sims) - 1)
    idx = np.argpartition(-sims, pool)[:pool]
    idx = idx[np.argsort(-sims[idx])]
    out = []
    for i in idx:
        if sims[int(i)] < threshold:
            break
        passage = st["passages"][int(i)]
        if _lexical_gate(q, passage):
            out.append(passage)
        if len(out) >= k:
            break
    return out


def wiki_rag_prefix(prompt: str, k: int = 2, threshold: float = 0.45, device: str = "cuda") -> str:
    facts = wiki_facts(prompt, k=k, threshold=threshold, device=device)
    if not facts:
        return ""
    return "Relevant facts:\n- " + "\n- ".join(facts) + "\n\n"
