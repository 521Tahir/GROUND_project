"""High-precision WordNet fact retrieval for knowledge-VQA augmentation.

The existing KG/Onto-RAG baseline hurt because it injected a noisy text-induced ontology.
Here we retrieve only CONCISE, RELEVANT factual snippets (WordNet definitions + one
hypernym) for the salient content nouns in the question — short and on-topic, so the
backbone gains facts without being distracted.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import List

_STOP = {
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how", "the", "a",
    "an", "is", "are", "was", "were", "do", "does", "did", "this", "that", "these",
    "those", "there", "here", "image", "picture", "photo", "shown", "see", "seen",
    "answer", "option", "choices", "choice", "correct", "short", "following", "could",
    "would", "should", "can", "may", "might", "of", "in", "on", "at", "to", "for",
    "with", "and", "or", "from", "by", "about", "person", "people", "man", "woman",
    "thing", "object", "color", "many", "much", "some", "any", "be", "being",
}
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


@lru_cache(maxsize=4096)
def _gloss(noun: str) -> str:
    try:
        from nltk.corpus import wordnet as wn
        syns = wn.synsets(noun.replace("_", " "), pos=wn.NOUN)
        if not syns:
            return ""
        syn = syns[0]
        d = syn.definition()
        hyp = syn.hypernyms()
        kind = hyp[0].lemmas()[0].name().replace("_", " ") if hyp else ""
        d = d[:120]
        return f"{noun} ({kind}): {d}" if kind else f"{noun}: {d}"
    except Exception:
        return ""


def wordnet_facts(question: str, max_facts: int = 3) -> List[str]:
    """Return up to `max_facts` concise WordNet fact lines for the salient nouns in the
    question. Preserves question order; skips stopwords / generic terms."""
    q = str(question or "").split("Choices:")[0]   # focus on the question, not the options
    seen, facts = set(), []
    for w in _WORD.findall(q):
        lw = w.lower()
        if lw in _STOP or lw in seen:
            continue
        seen.add(lw)
        g = _gloss(lw)
        if g:
            facts.append(g)
        if len(facts) >= max_facts:
            break
    return facts


def rag_prefix(question: str, max_facts: int = 3) -> str:
    facts = wordnet_facts(question, max_facts=max_facts)
    if not facts:
        return ""
    return "Knowledge:\n" + "\n".join(f"- {f}" for f in facts) + "\n\n"
