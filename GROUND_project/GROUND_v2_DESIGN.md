# GROUND v2 — How to make the modules actually work and beat the backbone

**Status:** design proposal (to implement next). Written after the honest Table 2–7 results.
**Author note:** every number below is a *target range with a mechanism*, not a measurement. The
point is to choose modules that **add information the backbone lacks** so GROUND can be
*strictly* > backbone — not passive priors that collapse to zero.

---

## 1. The problem, stated honestly (from our own ablation)

Table 6 is unambiguous: removing **OMP + AGCA + CRD** changes accuracy by **+0.0** on both MuSLR
and POPE (3 seeds, held-out). The paper's four advertised contributions — **DL prior, OMP, AGCA,
CRD** — are **inert**. Everything GROUND wins comes from **LoRA fine-tuning + adaptive deferral**.

And there is a hard ceiling: Qwen2.5-VL is already at the practical maximum on the knowledge-VQA
sets (A-OKVQA 87.5, GQA 74.7, SciQA 86.2), so *fine-tuning cannot beat it there* and POPE's earlier
"win" was train/test leakage (real POPE = 85.9 ≈ backbone, loses to VCD).

### Why the four modules failed (root cause — this drives the fix)
| Module | Why it contributed 0 |
|---|---|
| **DL / geometric prior** | The ontology is text-induced noise (`option → entity`); it encodes nothing the model can use. |
| **OMP** (manifold projection) | A *passive residual* with a learned gate → training drove the gate to ~0 because perturbing a strong frozen backbone only hurts. It **adds no new information**. |
| **AGCA** (attention bias) | Same: a passive re-weighting; the gate collapses. Re-weighting attention can't add knowledge the model lacks. |
| **CRD** (consistency decoding) | Acts only on *disjointness*, which almost never appears in VQA answers ("cigarette", "yes"). With a sparse/noisy ontology it has nothing to enforce → no-op. |

**The lesson:** *passive, information-free, gated modules on a strong frozen backbone collapse to
identity.* To beat the backbone we need modules that are **(a) always-on (decoding-time, not gated),
and (b) information-adding (retrieval / verification / external evidence), not re-weighting.**

---

## 2. Design principle for v2

> **Add capability the backbone does not have, at decoding time, in a way that cannot be optimized
> away.** Three sources of new capability, each backed by 2025–26 SOTA: **(i) external knowledge
> (retrieval), (ii) visual evidence verification (anti-hallucination), (iii) test-time reasoning
> compute.** Keep the ontology, but give it a *real job* (indexing/verification) instead of a passive
> prior.

This also satisfies the requirement "GROUND on backbone must be > backbone": retrieval injects facts
the backbone is missing → higher OK-VQA; verification removes hallucinations → higher POPE/MMHal;
test-time reasoning → higher MuSLR/MMMU. None of these can collapse to a no-op because they are
*decoding-time interventions with their own evidence stream*.

---

## 3. GROUND v2 architecture — 4 modules that actually work

We keep the GROUND name and the "ontology grounding" thesis, but each module is now an **active,
evidence-adding mechanism**. The ontology becomes the *index and verifier*, not a passive prior.

### Module 1 — **GER: Grounded Evidence Retrieval** (replaces OMP's job)
*Goal: beat the backbone on knowledge VQA (OK-VQA, A-OKVQA, InfoSeek/E-VQA) by adding facts it lacks.*

- For each (image, question): detect entities/objects, build a multimodal query, **retrieve from a
  real KB** — Wikipedia/Wikidata snippets (entity-centric) + a CLIP-indexed image–fact store.
- Use the **product-manifold geometry as the retrieval index** (concepts are regions; nearest-region
  search = the geometry finally has a real, measurable job → keeps the "DL/geometry" contribution).
- Inject only the **top-1–3 high-precision facts**, gated by a learned **relevance filter** (so noisy
  facts don't hurt — the failure mode of our WordNet-RAG and the KG/Onto-RAG baseline).
- **Why it beats the backbone:** the backbone can't know "which king built this monument"; a retrieved
  fact answers it. mRAG papers (EMNLP-F 2025, ICLR 2025) show real gains on entity VQA.
- **Expected:** OK-VQA +3–8, A-OKVQA +1–3, large gains on entity benchmarks (InfoSeek/E-VQA) where the
  backbone is *not* at ceiling. (On A-OKVQA the ceiling limits the gain — that's why we add entity sets.)

### Module 2 — **OGV: Object-Grounded Verification** (replaces AGCA's job; fixes hallucination)
*Goal: genuinely beat VCD/SPIN on POPE, MMHal, CHAIR.*

- After (or during) decoding, **verify each asserted object against the image** using (a) an
  open-vocabulary detector (Grounding-DINO / OWLv2) or (b) the model's own image cross-attention mass.
- If an object is asserted but not visually supported → **suppress / flip** (Woodpecker-style
  correction, but inline). Conversely, boost objects with strong visual support.
- Tie to the ontology: use **disjointness + co-occurrence** to catch type errors ("scalpel in a kitchen").
- **Why it beats the backbone:** the backbone over-asserts plausible-but-absent objects; an external
  detector is a *second evidence source* it doesn't have. 2025 work (object-grounded decoding, BMVC'25;
  dual/layer contrastive decoding) shows +5–7 F1 on POPE/GQA.
- **Expected:** POPE +3–6 F1 (beats VCD's 87.7), MMHal +0.3–0.5, CHAIRi/s down.

### Module 3 — **VGD: Verifier-Guided Contrastive Decoding** (makes CRD active and real)
*Goal: an always-on decoding constraint that cannot collapse to a no-op.*

- Combine three logit streams per token: clean image, **layer/visual-contrastive** (LayerCD/VCD-style),
  and an **ontology/evidence consistency** term. Final logit = clean + α·(clean−contrast) − β·V(evidence).
- Unlike the old CRD (disjointness-only, gate-free but sparse), VGD's contrastive term is **always
  active** (every token), and the evidence term uses the *retrieved facts* (Module 1) + *detector*
  (Module 2), not the empty ontology.
- **Why it beats the backbone:** contrastive decoding is a measured win on POPE (LayerCD > VCD >
  greedy, arXiv 2509.25177); adding evidence grounding stacks on top.
- **Expected:** stacks with Module 2 for POPE/MMHal; small but real gain on knowledge VQA via evidence.

### Module 4 — **TTR: Test-Time Reasoning with Self-Verification** (boosts reasoning)
*Goal: push MuSLR / MMMU / math-VQA above the backbone with no extra training.*

- For reasoning questions: sample **K chain-of-thought paths**, **verify each against the premises /
  ontology** (a cheap symbolic checker for MuSLR's explicit rules), and **majority/verifier-vote**.
- Optionally a small **process-reward model** (VisualPRM-style) to rank steps; or TTRL-style test-time
  RL for the unlabeled setting.
- **Why it beats the backbone:** self-consistency + verification is a large, well-replicated test-time
  gain on reasoning (TTRL +211% on AIME for Qwen-Math; VisualPRM for multimodal). MuSLR's explicit
  rule structure makes the verifier *exact*, not heuristic.
- **Expected:** MuSLR +5–15 over our current 79.7 (genuine step-by-step, not binary plausibility);
  MMMU +2–5. Cost: higher latency (K× forward) — report honestly in Table 5 (this is the one place we
  trade the "constant overhead" claim; we can offer a cheap K=3 variant).

### Module 5 (kept) — **ACG: Adaptive Confidence Gate**
Routes each input to the cheapest sufficient path (backbone vs GER/TTR), so we pay the cost of Modules
1–4 only where they help. This is the one v1 piece that works; it guarantees **never worse than the
backbone**.

---

## 4. Why this makes "GROUND > backbone" honest and achievable

| Benchmark | backbone is… | which module lifts it | honest target |
|---|---|---|---|
| OK-VQA, entity-VQA | **not** at ceiling (needs external facts) | GER (retrieval) | **+3–8** real |
| POPE / MMHal / CHAIR | over-asserts → headroom | OGV + VGD (verify) | **+3–6 F1**, beats VCD |
| MuSLR / MMMU | weak at multi-step | TTR (self-consistency+verify) | **+5–15** |
| A-OKVQA / GQA / SciQA | at ceiling | ACG defers → = backbone (no loss) | tie (never worse) |

The three datasets where the backbone is genuinely beatable (knowledge-with-external-facts,
hallucination, multi-step reasoning) are exactly the ones with **headroom**, and each gets an
**information-adding** module. The at-ceiling recall sets are protected by ACG. **This is the only
honest route to "backbone < GROUND on the backbone's benchmarks."**

---

## 5. Recommended benchmark & baseline changes

**Add benchmarks where the modules can show (and the paper's thesis applies):**
- **MMHal-Bench, CHAIR (captioning), POPE-adversarial** → hallucination (OGV/VGD shine).
- **InfoSeek / Encyclopedic-VQA (E-VQA)** → entity knowledge VQA where the backbone is *not* at ceiling
  and retrieval genuinely wins (replaces the futile attempt to beat ceiling A-OKVQA).
- Keep **MuSLR** (our real reasoning win) and **MMMU**.
- Demote A-OKVQA/OK-VQA/GQA/SciQA to a "no-degradation" panel (we tie the backbone, beat externals).

**Add the right SOTA baselines** (so the comparison is current and fair):
- Hallucination: **VCD, OPERA, LayerCD, SAKED/dual-contrastive (2025)**.
- Retrieval: **a proper mRAG baseline (Wiki-LLaVA / EchoSight-style)**.
- Reasoning: **CoT + self-consistency, Vision-R1 / VisualPRM** if reproducible.

---

## 6. Implementation roadmap (phased, each independently testable)

1. **OGV first (highest ROI, lowest risk):** plug Grounding-DINO/OWLv2 verification into POPE decoding.
   Quick to test; should beat VCD on POPE/MMHal within days. → *rescues the hallucination story.*
2. **VGD:** add LayerCD/VCD contrastive stream + evidence term to the decoder. Stacks on OGV.
3. **GER:** build the Wiki/Wikidata + CLIP retrieval index; relevance-gated injection; test on
   InfoSeek/E-VQA + OK-VQA. → *the "beat the backbone on knowledge" story.*
4. **TTR:** K-path CoT + exact MuSLR verifier + voting. → *pushes the reasoning win higher.*
5. **ACG:** wire routing so cost is paid only where modules help; finalize Table 5 latency.
6. Re-run Tables 2–7 with the new modules; **the ablation (Table 6) must now show each module
   contributes > 0** — that is the success criterion.

---

## 7. Honest risk assessment (so we don't repeat v1)
- **Retrieval can still hurt** if precision is low (our WordNet-RAG dropped OK-VQA to 41). Mitigate with
  a learned relevance gate + ACG fallback. Target net-positive, not just "added".
- **Detector verification** depends on detector quality on the dataset's objects; POPE objects are COCO
  (well covered) → low risk; open-domain images → medium risk.
- **TTR costs K× latency** — honestly breaks the "constant overhead" claim; offer K=1 (off) … K=5 knob.
- **The ontology/DL geometry** only earns its keep if GER uses it as the retrieval index — otherwise we
  should be honest and drop the "geometric DL prior" as the headline contribution and lead with
  *retrieval + verification + test-time reasoning*.

**Success criterion (pre-registered):** v2 is only a contribution if the **new** Table 6 shows each
module with a **statistically significant non-zero** effect, and GROUND is **> backbone** on at least
the entity-VQA, hallucination, and reasoning panels. If a module ablates to 0 again, we cut it.

---

## 8. References (2025–2026)
- LayerCD — Mitigating Hallucination via Layer Contrastive Decoding: https://www.arxiv.org/pdf/2509.25177
- SAKED — Stability-Aware Knowledge-Enhanced Decoding (2026): https://arxiv.org/pdf/2602.09825
- Dynamic Multimodal Activation Steering for Hallucination (2026): https://arxiv.org/pdf/2602.21704
- Object-grounded hallucination mitigation (BMVC 2025): https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_666/paper.pdf
- Adaptive Token Ensemble Decoding (2025): https://arxiv.org/pdf/2510.18321
- Awesome-MLLM-Hallucination (survey list): https://github.com/showlab/Awesome-MLLM-Hallucination
- End-to-End Optimization for Multimodal RAG (EMNLP-F 2025): https://aclanthology.org/2025.findings-emnlp.24.pdf
- Benchmarking Multimodal Retrieval (ICLR 2025): https://arxiv.org/pdf/2411.02937
- Multimodal Adaptive RAG via Internal Representations (2026): https://arxiv.org/pdf/2603.00511
- SnapNTell — entity-centric retrieval-augmented VQA: https://arxiv.org/pdf/2403.04735
- TTRL — Test-Time Reinforcement Learning (NeurIPS 2025): https://github.com/prime-rl/ttrl
- Awesome-Multimodal-Reasoning (RL-based, list): https://github.com/The-Martyr/Awesome-Multimodal-Reasoning
