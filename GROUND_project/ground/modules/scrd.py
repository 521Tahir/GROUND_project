"""v4.0 S-CRD — span/entity/claim-level consistency-regularised decoding
(ADR-005 §3). Replaces single-token CRD for two claim types.

Existence claims (yes/no questions).  Parse "Is there a bicycle in the image?"
into q = ∃e: C(e) and score it against the image ABox:

    s(q)   = ê(C) − λ · E_O(∃e: C(e) | A_I)                          (Eq. 22)
    E_O    = min_k  conflict(C, e_k)   (0 when no entity is asserted)
    l'_yes = l_yes + α s̃(q),   l'_no = l_no − α s̃(q),   s̃ = s − s₀       (Eq. 23)

applied at the first generated token only. s₀ (decision point), α and λ are
fixed on the grounding DEV split (COCO-train presence queries), never on POPE.

Object assertions (captions).  At each decode step, for the top-K candidate
tokens that begin a physical concept name C, with e_t the entity in scope
(the entity with the highest posterior for the last concept asserted in this
mention span, else none):

    penalty(C) = γ_v · (τ − ê(C, e_t))⁺  +  γ_O · conflict(C, e_t)        (Eq. 24)

so an unevidenced object is suppressed in proportion to its evidence deficit
and an ontologically impossible re-typing of the current entity (dog → vehicle)
is suppressed by the declared-disjointness mass. Both terms read the ABox
(K_local), not the 30k lens. Cost: one gather of ≤ K entries per step.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set

import torch
from transformers import LogitsProcessor

from .abox import ImageABox, entity_conflicts

_YESNO = re.compile(r"^\s*(is|are|does|do|can|could|was|were)\b", re.I)
# v4.2.2: the claim path is defined for EXISTENCE claims q = ∃e: C(e) (§6′). Only
# questions of the existence form trigger it ("Is there a/an/any X …", "Are there
# (any) Xs …", "Does the image contain/show (a) X", "Is/Are X present/visible");
# other yes/no questions ("Is the man wearing a hat?") are answered by the LM.
_EXIST = re.compile(r"^\s*((is|are)\s+there\b|does\s+(the|this)\s+(image|picture|photo)\s+(contain|show|include|have)\b|"
                    r"(is|are)\s+.+\b(present|visible|in\s+(the|this)\s+(image|picture|photo))\s*\?)", re.I)


class ClaimParser:
    """question → list of (concept id, span) for existence claims."""

    def __init__(self, matcher, names: Sequence[str], stoplist: Set[str],
                 physical: Optional[torch.Tensor] = None):
        self.matcher, self.names, self.stop = matcher, names, set(stoplist)
        self.physical = physical                         # bool [N] or None

    def is_yesno(self, question: str) -> bool:
        """True only for existence-form yes/no questions (v4.2.2)."""
        q = question.split("?", 1)[0] + "?" if "?" in question else question
        return bool(_YESNO.match(q)) and bool(_EXIST.match(q))

    def concepts(self, question: str) -> List[int]:
        """Concepts of the existence claim. Only the question sentence (up to
        its '?') is parsed: harness prompts append an instruction suffix
        ("… using a single word or phrase.") whose words must never become
        the claimed concept (v4.1.8 fix)."""
        from ..eval.extractor import _norm_words
        if "?" in question:
            question = question.split("?", 1)[0]
        words = _norm_words(question)
        out = []
        for _, _, cid in self.matcher.find(words):
            nm = self.names[cid]
            if nm in self.stop or nm in ("image", "picture", "photo", "there", "scene"):
                continue
            if self.physical is not None and not bool(self.physical[cid]):
                continue
            out.append(cid)
        return out


def claim_score(ab: Optional[ImageABox], cid: int, disj: Dict[int, Set[int]],
                lam: float = 1.0) -> Optional[float]:
    """Eq. (22); None when there is no ABox (text-only prompt)."""
    if ab is None or ab.evidence is None:
        return None
    e_hat = ab.e_hat(cid, default=0.0)
    if ab.entities:
        e_o = min(entity_conflicts(ab, cid, e.id, disj) for e in ab.entities)
    else:
        e_o = 0.0
    return e_hat - lam * e_o


class YesNoShift(LogitsProcessor):
    """Eq. (23) at the first generated position only."""

    def __init__(self, yes_ids: Sequence[int], no_ids: Sequence[int],
                 s: float, alpha: float, s0: float, dead: float = 0.0):
        self.yes, self.no = list(yes_ids), list(no_ids)
        # v4.1.5 decisive-claim rule: the ABox overrides the LM only where its
        # evidence is decisive, |s − s₀| ≥ dead; inside the dead zone the LM
        # answers alone (δ, α, s₀ from DEV).
        d = float(s) - float(s0)
        self.delta = float(alpha) * d if abs(d) >= float(dead) else 0.0
        self.fired = False

    def __call__(self, input_ids, scores):
        if self.fired:
            return scores
        self.fired = True
        scores[0, self.yes] = scores[0, self.yes] + self.delta
        scores[0, self.no] = scores[0, self.no] - self.delta
        return scores


class FusedYesNo(LogitsProcessor):
    """v4.1.7 claim fusion (Eq. 23′), first generated position only:
        m  = logsumexp(l_yes) − logsumexp(l_no)          (LM margin, unshifted)
        p  = σ(a·m + b·ê + c)                           (a, b, c fitted on DEV)
    the yes/no logits are set so that argmax follows p (other tokens untouched):
        l_yes ← M + ½·logit(p),  l_no ← M − ½·logit(p),  M = max(l_yes, l_no)."""

    def __init__(self, yes_ids, no_ids, e_hat, a: float, b: float, c: float):
        self.yes, self.no = list(yes_ids), list(no_ids)
        self.e, self.a, self.b, self.c = float(e_hat), float(a), float(b), float(c)
        self.fired = False; self.m = None; self.p = None

    def __call__(self, input_ids, scores):
        if self.fired:
            return scores
        self.fired = True
        sc = scores[0].float()
        self.m = float(torch.logsumexp(sc[self.yes], 0) - torch.logsumexp(sc[self.no], 0))
        z = self.a * self.m + self.b * self.e + self.c
        self.p = float(torch.sigmoid(torch.tensor(z)))
        M = float(max(sc[self.yes].max(), sc[self.no].max()))
        scores[0, self.yes] = M + 0.5 * z
        scores[0, self.no] = M - 0.5 * z
        return scores


class SpanCRD(LogitsProcessor):
    """Eq. (24). Needs gm._ctx['abox'] (ImageABox), gm._evidence_index
    (first token → physical concept ids), gm.crd (entity scope: last concept
    asserted in the open mention span, via crd._cur_concept when present)."""

    def __init__(self, gm, disj: Dict[int, Set[int]], anc: Dict[int, Set[int]],
                 tau: float, gamma_v: float, gamma_o: float, topk: int = 20,
                 skip_ids=()):
        self.gm, self.disj, self.anc = gm, disj, anc
        self.tau, self.gv, self.go, self.topk = float(tau), float(gamma_v), float(gamma_o), int(topk)
        self.skip = set(int(t) for t in skip_ids)      # yes/no answer tokens are never object names
        self.n_braked = 0

    def _entity_in_scope(self, ab: ImageABox) -> Optional[int]:
        crd = getattr(self.gm, "crd", None)
        cur = getattr(crd, "_cur_concept", None) if crd is not None else None
        if cur is None or cur < 0 or not ab.entities:
            return None
        best, best_q = None, 0.0
        for e in ab.entities:
            q = ab.entity_evidence(cur, e.id)
            if q > best_q:
                best, best_q = e.id, q
        return best

    def __call__(self, input_ids, scores):
        ab = self.gm._ctx.get("abox")
        idx = getattr(self.gm, "_evidence_index", None)
        if ab is None or ab.evidence is None or not idx:
            return scores
        k = self._entity_in_scope(ab)
        cand = scores[0].topk(min(self.topk, scores.shape[-1])).indices.tolist()
        for t in cand:
            cs = idx.get(t)
            if cs is None or t in self.skip:
                continue
            # best-supported concept starting with this token
            if k is None:
                e_hat = max(ab.e_hat(int(c), 0.0) for c in cs.tolist())
                conflict = 0.0
            else:
                vals = [(ab.entity_evidence(int(c), k), int(c)) for c in cs.tolist()]
                e_hat, c_best = max(vals)
                conflict = entity_conflicts(ab, c_best, k, self.disj)
            pen = self.gv * min(max(self.tau - e_hat, 0.0), 1.0) + self.go * conflict
            if pen > 0:
                scores[0, t] = scores[0, t] - pen
                self.n_braked += 1
        return scores
