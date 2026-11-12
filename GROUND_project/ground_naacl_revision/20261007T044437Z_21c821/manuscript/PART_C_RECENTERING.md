# Part C — re-centring the title, abstract, contributions and Figure 1 on what the evidence supports

## What the final evidence supports (all numbers from tables/ and experiments/)
S1. Object-presence discrimination: deployed GROUND is the best same-backbone method on all three POPE partitions
    (acc +2.38 pp [1.42, 3.33] vs backbone, Holm-significant; adversarial F1 +1.91 [0.44, 3.42], not significant after Holm).
S2. The POPE gain is produced by matched visual calibration — cached visual-token evidence fused with the LM margin at the
    answer position — and is reproduced by the evidence-only control without any T-Box reasoning (89.8 vs 90.0 acc); it is a
    recall gain (yes-rate 46.6% vs 41.0%).
S3. The ontology is causally live in the span-decoding path (removing a concept's parent edges changes 61.6% of captions vs a
    13.7% nondeterminism floor, −4.1 pp mentions of the deleted ancestor) but inert in the binary path (1/315 flips); it does
    not improve caption hallucination (CHAIR within noise) and lowers COCO object recall (68.5 → 60.8).
S4. Ontology consistency: strict OCR-in 70.2 (best), lowest opportunity-normalised held-out disjointness violation rate on
    captions (1.14% vs 1.41% backbone, 1.23% KG-RAG); exact box fidelity 0.954 (subsumption 95.5%, disjointness 100%,
    role surrogate 93.5%); HermiT-verified consistency of T_train and of all 30,000 named concepts; 875/828/2,423 genuinely
    unseen held-out axioms.
S5. Cost: deployed path 29.4 ms/token vs 25.1 (backbone), prefill +73% for the ABox lens; a nonzero POES step would cost 3.8×.
S6. Not supported / withdrawn: "best on all seven hallucination measures"; "highest on six reasoning benchmarks" (= backbone;
    MR-MKG leads); cross-backbone transfer (LLaVA: no gain); oracle-routing conclusions (inert rows); certification as a
    guarantee (P_joint = 0, linker never abstains); contribution of the hyperbolic factor (identical fits); POES (deployed η = 0;
    nonzero steering worsens CHAIR).

## Proposed title
"GROUND: Entity-Grounded Visual Evidence and Ontology-Constrained Decoding for Multimodal Generation — What the Ontology Does
and Does Not Change"  (or keep the acronym with a neutral subtitle; the current title's "Geometric Region-constrained
Ontological Understanding" over-promises the geometric contribution).

## Proposed abstract (≤ 200 words)
Multimodal LLMs assert objects that are not in the image and types that are mutually incompatible. GROUND attaches a
Description-Logic T-Box to a frozen MLLM through an image-specific entity ABox built from visual-token evidence, a lexically
anchored abstaining router, span-level consistency-regularised decoding, and a binary claim-fusion rule; the T-Box is compiled
into Euclidean boxes (exact fidelity 0.954, HermiT-verified consistency) and remains the symbolic authority for closure and
verification. We evaluate on Qwen2.5-VL-7B with five training seeds, same-backbone baselines and matched controls. GROUND
obtains the best POPE F1 on all three partitions (accuracy +2.4 pp over the backbone, significant after Holm correction) and
the lowest opportunity-normalised violation rate of held-out disjointness axioms in captions, with reasoning accuracy equal to
the backbone. Controlled interventions show where the ontology acts: evidence-only fusion without any ontology reproduces the
POPE gain, so this gain is matched visual calibration; deleting a concept's hierarchy edges measurably changes span decoding
but not binary answers; caption hallucination is unchanged while object recall falls; the gain does not replicate on
LLaVA-1.5. We release the ontology ledger, checker fixtures and reasoner audits, and we report the certificate coverage,
timing and the negative results that bound the mechanism's contribution.

## Contributions (replacement)
1. An entity-grounded interface from a symbolic T-Box to a frozen MLLM (ABox from visual tokens, abstaining router, span CRD,
   binary claim fusion) with an exactly audited geometric compilation (per-type fidelity, reasoner-verified consistency,
   genuinely unseen held-out axioms).
2. A controlled evaluation protocol — matched calibration/adaptation controls, fixed-geometry axiom interventions with
   verified closure changes, defined oracles, paired image-clustered statistics — that separates visual calibration from
   ontology reasoning and locates the ontology's causal effect in span decoding.
3. Honest measurement of the limits: recall/coverage cost of consistency decoding, certificate coverage, cost, and
   non-replication on a second backbone.

## Figure 1
Use figures/fig1_overview.pdf: the deployed path with η = 0, binary-only fusion, cached ABox, S-CRD on open generation,
post-hoc audit; annotate the two measured causal channels (fusion = visual calibration; S-CRD = ontology-live).
