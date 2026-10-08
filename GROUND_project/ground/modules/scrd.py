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

import os
import re
from typing import Dict, List, Optional, Sequence, Set

import torch
from transformers import LogitsProcessor

from .abox import ImageABox, entity_conflicts, entity_conflict_detail, conflict_reduce_mode

# v4.2.2: the claim path is defined for EXISTENCE claims q = ∃e: C(e) (§6′). Only
# questions of the existence form trigger it ("Is there a/an/any X …", "Are there
# (any) Xs …", "Does the image contain/show (a) X", "Is/Are X present/visible");
# other yes/no questions ("Is the man wearing a hat?") are answered by the LM.
_EXIST = re.compile(r"^\s*((is|are)\s+there\b|does\s+(the|this)\s+(image|picture|photo)\s+(contain|show|include|have)\b|"
                    r"(is|are)\s+.+\b(present|visible|in\s+(the|this)\s+(image|picture|photo))\s*\?|"
                    # v4.2.4: "Does the liver appear/exist (in this picture)?"
                    r"(does|do)\s+(the\s+)?.+\s+(appear|exist)\b)", re.I)
_YESNO = re.compile(r"^\s*(is|are|does|do|can|could|was|were)\b", re.I)

# v4.2.4 abnormality claims (METHODOLOGY 4.2.4): q = ∃e: Abnormality(e) ⊓ ∃located_in.R, answered
# from the ABox through the T-Box (subsumption under "abnormality" + located_in role axioms).
# polarity +1: "yes" asserts an abnormality; −1: "yes" asserts normality.
_ABN = [
    (+1, re.compile(r"^\s*(?:is|are) (?:the )?(?P<r>.+?) abnormal\s*\??$", re.I)),
    (+1, re.compile(r"^\s*(?:does|do) (?:the )?(?P<r>.+?) look abnormal\s*\??$", re.I)),
    (+1, re.compile(r"^\s*(?:is|are) there (?:any )?abnormalit(?:y|ies) in (?:the )?(?:patient'?s )?(?P<r>.+?)\s*\??$", re.I)),
    (+1, re.compile(r"^\s*(?:is|are) there (?:any )?(?P<r>)abnormalit(?:y|ies)\s*\??$", re.I)),
    (-1, re.compile(r"^\s*(?:is|are) (?:the )?(?P<r>.+?) (?:healthy|normal(?: appearing)?)\s*\??$", re.I)),
    (-1, re.compile(r"^\s*(?:does|do) (?:the )?(?P<r>.+?) look (?:normal|healthy)\s*\??$", re.I)),
]
_WHOLE = re.compile(r"^(?:this|the) (?:image|picture|photo)$", re.I)


# v4.2.5 bare-claim rule (ClaimParser.concepts): template lead, trailing locative/verb and
# leading determiners are removed; the rest must be exactly one concept name. "imange" is a
# misspelling that occurs in POPE's own question files.
_LEAD_NP = re.compile(r"^(?:(?:is|are) there |(?:does|do) (?:the|this) (?:image|picture|photo) "
                      r"(?:contain|show|include|have) )")          # an NP follows: "a stop sign"
_LEAD_SUBJ = re.compile(r"^(?:(?:does|do) (?:the )?|(?:is|are) )")  # "Is the X present", "Does the X appear"
_LOC = r"(?: (?:in|on) (?:the|this) (?:image|imange|picture|photo|photograph|scene))"
_TAIL = re.compile(_LOC + r"?(?: (?:present|visible|appear|exist))?" + _LOC + r"?$")
_DET = {"a", "an", "any", "some", "the"}


def _is_adjective(word: str, _cache={}) -> bool:
    """True if WordNet lists an adjective sense (red, small, two, only, potted ...)."""
    if word not in _cache:
        try:
            from nltk.corpus import wordnet as wn
            _cache[word] = bool(wn.synsets(word, pos=wn.ADJ))
        except LookupError:                     # no WordNet data: be conservative
            _cache[word] = True
    return _cache[word]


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

    def abn_claim(self, question: str):
        """v4.2.4: (polarity, region concept ids) for an abnormality claim, else None.
        Region [] = the whole image. Only the question sentence is parsed."""
        from ..eval.extractor import _norm_words
        q = question.split("?", 1)[0].strip()
        for pol, pat in _ABN:
            m = pat.match(q + "?")
            if not m:
                continue
            reg = (m.group("r") or "").strip()
            if not reg or _WHOLE.match(reg):
                return pol, []
            cids = [cid for _, _, cid in self.matcher.find(_norm_words(reg))
                    if self.physical is None or bool(self.physical[cid])]
            return (pol, cids) if cids else None
        return None

    def concepts(self, question: str) -> List[int]:
        """Concept of the existence claim, as a 0/1-element list.

        Only the question sentence (up to its '?') is parsed: harness prompts append an
        instruction suffix whose words must never become the claimed concept (v4.1.8).

        v4.2.5 (bare-claim rule): the question is an existence claim q = ∃e.C(e) only when,
        after removing the template lead ("is/are there", "does the image contain", ...), a
        trailing locative/verb ("in the image", "present", "visible", "appear", "exist") and
        leading determiners (a/an/any/some/the), what remains is EXACTLY one physical concept
        name (singular or plural) -- after "is there"/"does the image contain", optionally preceded
        by non-adjective noun modifiers ("a stop sign" claims sign). Anything else -- a numeral ("only one dog"), a negation
        ("no person"), an attribute ("the grass green", "a red coat"), a relation ("a mirror
        near the lamp") -- makes it a different claim, which the LM answers alone. Before
        v4.2.5 the last matched concept was claimed regardless, so attribute, count, negation
        and relation questions were scored with object-existence evidence.
        """
        from ..eval.extractor import _norm_words
        if "?" in question:
            question = question.split("?", 1)[0]
        s = " ".join(_norm_words(question))
        np_form = bool(_LEAD_NP.match(s))
        s = (_LEAD_NP if np_form else _LEAD_SUBJ).sub("", s, count=1)
        s = _TAIL.sub("", s, count=1).strip()
        rem = s.split()
        while rem and rem[0] in _DET:
            rem = rem[1:]
        if not rem:
            return []
        last = rem[-1]
        forms = [rem]
        if last.endswith("es") and len(last) > 3:
            forms.append(rem[:-1] + [last[:-2]])
        if last.endswith("s") and len(last) > 2:
            forms.append(rem[:-1] + [last[:-1]])
        for words in forms:
            hits = self.matcher.find(words)
            # every word must belong to a concept name; the head (last) concept is claimed
            if not hits or sum(e - b for b, e, _ in hits) != len(words) or hits[-1][1] != len(words):
                continue
            if len(hits) > 1:
                # "Is there a stop sign" (noun compound) is an existence claim about the head;
                # "Is there a red car / only one dog / two dogs" is not. Modifiers are allowed
                # only after an NP lead and only when no modifier word is an adjective.
                if not np_form or any(_is_adjective(w) for b, e, _ in hits[:-1] for w in words[b:e]):
                    continue
            st, en, cid = hits[-1]
            nm = self.names[cid]
            if nm in self.stop or nm in ("image", "picture", "photo", "there", "scene"):
                return []
            if self.physical is not None and not bool(self.physical[cid]):
                return []
            return [cid]
        return []


def claim_score_detail(ab: Optional[ImageABox], cid: int, disj: Dict[int, Set[int]],
                       lam: float = 1.0, mode: str = "image") -> Optional[dict]:
    """Existence-claim evidence with full entity provenance (v4.2.7). Returns None when there is no ABox.

    Witness: e* = argmax_k q(C|e_k) over ABox entities (None when the ABox has no entities). Evidence source is
    "entity" when the score's evidence is the witness's own q(C|e*), "pooled" when it is the spatially unbound
    top-k-cell fallback of ê(C) (v4.1.6), which is not an entity witness.

    mode="image"  (v4.1.7 deployed rule, METHODOLOGY Eq. 22): s = ê(C) − λ_c · min_k conflict(C, e_k).
        The conflict term is the MINIMUM over all entities; it is non-zero only when every entity conflicts, and
        the entity realising the minimum need not be the witness → `same_entity` records whether it is.
    mode="entity" (E33): s = max( max_k [q(C|e_k) − λ_c·conflict(C, e_k)], pooled(C) − λ_c·conflict(C, e*) ).
    mode="entity_strict" (paper Eq. 14, verbatim): s = max_k [q(C|e_k) − λ_c·conflict(C, e_k)]; 0 with no entity.
        Evidence and conflict always come from the same entity; the pooled fallback is not used.
    Fields: score, e_hat, raw_conflict (the conflict actually used, Eq. 7), claim_lambda, weighted_conflict,
    entity_id (entity whose conflict is used), conflicting_concept, conflict_source, witness_entity, witness_q,
    witness_conflict (Eq. 7 conflict ON the witness), evidence_source, same_entity (no conflict used, or the conflict
    used is the witness's own AND the evidence is the witness's own q — pooled evidence has no entity, so any conflict
    combined with it is cross-entity), cross_entity_conflicts ({k: raw} for every other entity — never used by the score),
    legacy_conflict_mass, mode, reduce.
    """
    if ab is None or ab.evidence is None:
        return None
    red = conflict_reduce_mode()
    def raw(det): return det.legacy_mass if red == "sum" else det.raw
    ents = list(ab.entities)
    dets = {e.id: entity_conflict_detail(ab, cid, e.id, disj) for e in ents}
    qs = {e.id: ab.entity_evidence(cid, e.id) for e in ents}
    witness = max(qs, key=qs.get) if qs else None
    i = ab.pos.get(cid); lifted = float(ab.evidence[i]) if (i is not None) else None
    pooled = ab.e_hat(cid, default=0.0)                       # = max(lifted, top-k-cell mean)
    evidence_source = "entity" if (witness is not None and lifted is not None and pooled <= lifted + 1e-9) else "pooled"
    base = {"claim_lambda": lam, "max_evidence_entity": witness, "mode": mode, "reduce": red}
    def pack(score, e_hat, k_used, src, k_witness):
        """k_witness: the entity whose evidence the score uses (None for pooled evidence); k_used: the entity whose
        conflict is subtracted (None when no conflict is used). same_entity ⇔ no conflict used, or both are the
        same ABox entity. In the entity-coherent modes the two coincide by construction (Eq. 14 picks one k*)."""
        det = dets.get(k_used) if k_used is not None else None
        rc = raw(det) if det else 0.0
        wq = qs[k_witness] if k_witness is not None else 0.0
        wc = raw(dets[k_witness]) if k_witness is not None else 0.0
        return {**base, "score": score, "e_hat": e_hat, "raw_conflict": rc, "weighted_conflict": lam * rc,
                "entity_id": k_used, "conflicting_concept": det.concept if det else None, "conflict_source": det.source if det else None,
                "legacy_conflict_mass": det.legacy_mass if det else 0.0, "evidence_source": src,
                "witness_entity": k_witness, "witness_q": wq, "witness_conflict": wc,
                "cross_entity_conflicts": {int(k): raw(d) for k, d in dets.items() if k != k_witness and raw(d) > 0},
                "same_entity": (rc == 0.0) or (k_used == k_witness and src == "entity")}
    if mode == "entity_strict":
        if not ents:
            return pack(0.0, 0.0, None, "none", None)
        sc, k = max((qs[e.id] - lam * raw(dets[e.id]), e.id) for e in ents)      # k* realises Eq. 14; evidence and conflict both on k*
        return pack(sc, qs[k], k, "entity", k)
    if mode == "entity":
        cands = [(qs[e.id] - lam * raw(dets[e.id]), e.id, "entity") for e in ents]
        cands.append((pooled - lam * (raw(dets[witness]) if witness is not None else 0.0), witness, "pooled" if evidence_source == "pooled" else "entity"))
        sc, k, src = max(cands)
        return pack(sc, qs[k] if (src == "entity" and k is not None) else pooled, k, src, k if src == "entity" else None)
    # mode == "image" (deployed before 4.2.7)
    if ents:
        e_o, k_min = min((raw(dets[e.id]), e.id) for e in ents)
    else:
        e_o, k_min = 0.0, None
    return pack(pooled - lam * e_o, pooled, k_min if e_o > 0 else None, evidence_source, witness if evidence_source == "entity" else None)


def claim_score(ab: Optional[ImageABox], cid: int, disj: Dict[int, Set[int]],
                lam: float = 1.0, mode: str = "image") -> Optional[float]:
    """Existence-claim evidence; None when there is no ABox (text-only prompt). See claim_score_detail."""
    d = claim_score_detail(ab, cid, disj, lam=lam, mode=mode)
    return None if d is None else d["score"]


def abn_score(ab: Optional[ImageABox], abn: dict, regions: List[int]) -> Optional[float]:
    """v4.2.4: evidence that an abnormality located in `regions` (any, if empty) is present:
        s = max { ê(C) : C ⊑* abnormality, C ⊑ ∃located_in.t, t ⊑* R or R ⊑* t, R asked }.
    `abn` = {"desc": set of concept ids ⊑* abnormality, "loc": C -> set of located_in targets,
    "anc": concept -> ancestor ids}. None when there is no ABox or no candidate concept."""
    if ab is None or ab.evidence is None or not abn.get("desc"):
        return None
    if regions:
        want = set(regions)
        # location t matches an asked region R if t = R, t ⊑* R (a part/subtype of R) or R ⊑* t
        # (R is a more specific region inside t: "left lung" vs findings located in "lung")
        up = set().union(*[abn["anc"].get(r, set()) for r in want])
        cands = [c for c in abn["desc"]
                 if any(t in want or (want & abn["anc"].get(t, set())) or t in up
                        for t in abn["loc"].get(c, ()))]
    else:
        cands = list(abn["desc"])
    if not cands:
        return None
    return max(ab.e_hat(c, 0.0) for c in cands)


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
            det = None
            if k is None:
                e_hat = max(ab.e_hat(int(c), 0.0) for c in cs.tolist())
                conflict = 0.0
                c_best = int(max(cs.tolist(), key=lambda c: ab.e_hat(int(c), 0.0)))
            else:
                vals = [(ab.entity_evidence(int(c), k), int(c)) for c in cs.tolist()]
                e_hat, c_best = max(vals)
                det = entity_conflict_detail(ab, c_best, k, self.disj)
                conflict = det.legacy_mass if conflict_reduce_mode() == "sum" else det.raw   # Eq. 7 raw conflict (v4.2.6)
            vis_pen = self.gv * min(max(self.tau - e_hat, 0.0), 1.0)
            conf_pen = self.go * conflict
            pen = vis_pen + conf_pen                                        # Eq. 13 d_t(C, e) for this candidate
            if pen > 0:
                if os.environ.get("GROUND_SCRD_TRACE") == "1":          # E49 (diagnostic): record the probability shift
                    p_before = float(torch.softmax(scores[0].float(), -1)[t])
                    scores[0, t] = scores[0, t] - pen
                    p_after = float(torch.softmax(scores[0].float(), -1)[t])
                    self.gm._ctx.setdefault("scrd_trace", []).append({
                        "tok": int(t), "candidate_concept": int(c_best), "concept": int(c_best), "entity_id": k, "entity": k,
                        "p_before": p_before, "p_after": p_after,
                        "e_hat": float(e_hat), "visual_penalty": float(vis_pen),
                        "raw_conflict": float(conflict), "conflict_weight": float(self.go), "weighted_conflict_penalty": float(conf_pen),
                        "total_decoding_penalty": float(pen), "pen": float(pen),
                        "conflicting_concept": (det.concept if det else None), "conflict_source": (det.source if det else None),
                        "legacy_conflict_mass": float(det.legacy_mass) if det else 0.0, "conflict_reduce": conflict_reduce_mode(),
                        "step": int(input_ids.shape[-1]) if input_ids is not None else -1})
                else:
                    scores[0, t] = scores[0, t] - pen
                self.n_braked += 1
        return scores


class SpanCRDv2(SpanCRD):
    """V2 recovery (2026-10-08) — entity-scoped, confidence-gated, bounded span penalties. Selected ONLY when
    GROUND_SCRD_V2 is set (the deployed SpanCRD above is untouched = 'original'). Spec string, comma-separated
    key=value: qmin (link gate; 0 = off), umax (per-step penalty cap; inf = off), cmax (cumulative cap per
    (entity, concept) across the mention; inf = off), prefix (min|legacy), absence (gated|legacy), dedupe (1|0),
    both (1|0: abstain + flag when the candidate concept itself has strong support q >= tau on the entity).
    Implemented equation per candidate token t with readings C(t) = {concepts whose name starts with t}:
        g_link = q(C_cur | e_k) if an entity e_k is in scope else 0            (calibrated lens posterior, [0,1])
        gate   = 1[g_link >= qmin]                                          (exactly zero below the threshold)
        for each reading c: d_c = gamma_v * clip(tau - e(c), 0, 1) * (absence gate) + gamma_o * conflict(c, e_k) * gate
        pen(t) = min( umax, min_c d_c )  under prefix=min  (a shared prefix is penalised only by what EVERY reading deserves)
        cumulative: sum of pen applied for (e_k, c_best) within the open mention is capped at cmax; a (e_k, conflicting
        concept) proof is applied at most once per mention when dedupe=1.
    Variant A = gates (qmin, absence=gated, prefix=min, both=1), Variant B = bounds (umax, cmax, dedupe=1), A+B = all."""

    def __init__(self, gm, disj, anc, tau, gamma_v, gamma_o, topk=20, skip_ids=(), spec: str = ""):
        super().__init__(gm, disj, anc, tau, gamma_v, gamma_o, topk, skip_ids)
        kv = dict(x.split("=") for x in spec.split(",") if "=" in x)
        self.qmin = float(kv.get("qmin", 0.0)); self.umax = float(kv.get("umax", "inf")); self.cmax = float(kv.get("cmax", "inf"))
        self.prefix = kv.get("prefix", "legacy"); self.absence = kv.get("absence", "legacy"); self.dedupe = kv.get("dedupe", "0") == "1"; self.both = kv.get("both", "0") == "1"
        self.stats = {"candidates": 0, "penalised": 0, "abstain_no_entity": 0, "abstain_link_gate": 0, "abstain_both_supported": 0, "prefix_min_reduced": 0, "capped_step": 0, "capped_cumulative": 0, "dedup_skipped": 0, "total_penalty": 0.0}
        self._cum: Dict[tuple, float] = {}; self._proofs: Set[tuple] = set(); self._last_mid = None

    def __call__(self, input_ids, scores):
        ab = self.gm._ctx.get("abox"); idx = getattr(self.gm, "_evidence_index", None)
        if ab is None or ab.evidence is None or not idx:
            return scores
        crd = getattr(self.gm, "crd", None); mid = getattr(crd, "mention_id", None)
        if mid != self._last_mid:                       # new mention -> cumulative caps and proofs reset
            self._cum = {}; self._proofs = set(); self._last_mid = mid
        k = self._entity_in_scope(ab)
        cur = getattr(crd, "_cur_concept", None) if crd is not None else None
        g_link = ab.entity_evidence(int(cur), k) if (k is not None and cur is not None and cur >= 0) else 0.0
        gate = 1.0 if (k is not None and g_link >= self.qmin) else 0.0
        cand = scores[0].topk(min(self.topk, scores.shape[-1])).indices.tolist()
        trace = os.environ.get("GROUND_SCRD_TRACE") == "1"
        for t in cand:
            cs = idx.get(t)
            if cs is None or t in self.skip:
                continue
            self.stats["candidates"] += 1
            readings = [int(c) for c in cs.tolist()]
            pens = []; dets = []
            for c in readings:
                if k is None:
                    e_hat = ab.e_hat(c, 0.0); conflict = 0.0; det = None
                else:
                    e_hat = ab.entity_evidence(c, k); det = entity_conflict_detail(ab, c, k, self.disj)
                    conflict = det.legacy_mass if conflict_reduce_mode() == "sum" else det.raw
                vis = self.gv * min(max(self.tau - e_hat, 0.0), 1.0)
                if self.absence == "gated":
                    vis = vis * gate                       # non-detection alone is not falsity: only inside a resolved entity context
                conf = self.go * conflict * gate
                if self.both and k is not None and conflict > 0 and e_hat >= self.tau:
                    conf = 0.0; self.stats["abstain_both_supported"] += 1   # both sides supported -> possible link/ontology error, abstain
                pens.append(vis + conf); dets.append((c, e_hat, conflict, det))
            if self.prefix == "min":
                j = min(range(len(pens)), key=lambda i: pens[i]); pen = pens[j]
                if len(pens) > 1 and pen < max(pens): self.stats["prefix_min_reduced"] += 1
            else:
                j = max(range(len(dets)), key=lambda i: dets[i][1]); pen = pens[j]
            c_best, e_hat, conflict, det = dets[j]
            if k is None and self.qmin > 0 and pen > 0:
                self.stats["abstain_no_entity"] += 1; pen = 0.0
            elif k is not None and gate == 0.0 and pen > 0 and self.absence == "gated":
                self.stats["abstain_link_gate"] += 1
            if pen > self.umax:
                pen = self.umax; self.stats["capped_step"] += 1
            key = (k, c_best)
            if self.dedupe and det is not None and det.concept is not None and conflict > 0:
                proof = (k, det.concept)
                if proof in self._proofs:
                    pen = min(pen, self.gv * min(max(self.tau - e_hat, 0.0), 1.0) * (gate if self.absence == "gated" else 1.0)); self.stats["dedup_skipped"] += 1
                else:
                    self._proofs.add(proof)
            used = self._cum.get(key, 0.0)
            if used + pen > self.cmax:
                pen = max(self.cmax - used, 0.0); self.stats["capped_cumulative"] += 1
            if pen > 0:
                if trace:
                    p_before = float(torch.softmax(scores[0].float(), -1)[t]); scores[0, t] = scores[0, t] - pen
                    p_after = float(torch.softmax(scores[0].float(), -1)[t])
                    self.gm._ctx.setdefault("scrd_trace", []).append({"tok": int(t), "concept": int(c_best), "entity_id": k, "g_link": float(g_link), "gate": gate, "p_before": p_before, "p_after": p_after, "e_hat": float(e_hat),
                        "raw_conflict": float(conflict), "pen": float(pen), "total_decoding_penalty": float(pen), "n_readings": len(readings), "conflicting_concept": (det.concept if det else None), "conflict_source": (det.source if det else None), "v2": True,
                        "step": int(input_ids.shape[-1]) if input_ids is not None else -1})
                else:
                    scores[0, t] = scores[0, t] - pen
                self._cum[key] = used + pen; self.n_braked += 1; self.stats["penalised"] += 1; self.stats["total_penalty"] += float(pen)
        self.gm._ctx["scrd_v2_stats"] = dict(self.stats)
        return scores
