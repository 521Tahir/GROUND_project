# Human annotation guidelines (blinded) — HUMAN_REVIEW_REQUIRED

No human annotation has been returned for any packet. Nothing in `annotations/returned_labels/` exists yet;
no table in this revision may cite a human-validation number until labels are returned and adjudicated.
Annotators must be independent of the authors, qualified in English and basic ontology reading, and must not
see model identities. Two LLM outputs are NOT two human annotators; any model-assisted screening must be labelled
as such and does not satisfy these requirements.

## Packet A — ontology validity (`packets/ontology_audit_pack_300.json`; 100 ⊑ / 100 ⊥ / 100 role axioms, stratified by subject depth; glosses included)
For each axiom choose exactly one: CORRECT (holds for every instance under the given senses), TYPICAL (usually but
not universally true — this is a REJECTION for a hard axiom), WRONG, UNSURE. Disjointness: "the same individual can
never be both"; sibling status or rarity of co-occurrence is not a justification. Existential: "every instance of C
has some r-successor in D"; typicality is not sufficient. Record a one-line reason for WRONG/UNSURE.
Two annotators per item; disagreements adjudicated by a third; report per-type precision with Wilson 95% CIs,
coverage (items/population), raw agreement and Cohen's κ. The sample estimates the acceptance precision of the
automated filters; it does not certify every axiom.

## Packet B — captions (`packets/human_eval_pack_200/human_eval_items.csv`; 200 items, two responses per item, identities sealed in `human_eval_key_SEALED.csv` — do not open before labels are returned)
Per response, label (1) each object mention as SUPPORTED / UNSUPPORTED / UNCERTAIN against the image (COCO gold is
incomplete: judge the image, not the annotation list), (2) omissions of salient objects (list), (3) informativeness
1–5, (4) any same-entity contradiction (an object described with incompatible types). Per item, choose the
preferred response or TIE. Report per-method supported-object precision/recall with CIs, preference rate,
agreement; weight by stratum if stratified sampling is used.

## Packet C — assertion extraction, entity linking and checker outputs (to be generated from E57/E3 predictions)
For a sample of 300 extracted assertions (`experiments/*/predictions.jsonl` once E3/E57 traces are exported): is the
extracted concept actually asserted positively of one entity in the text (yes/no)? Is the linked entity the one the
text refers to (yes/no/undecidable)? For each flagged contradiction: is it a real same-entity contradiction, a
different-entity coexistence mislabelled as a conflict, or a checker error? Report precision/recall per type.

## Sizing
A 300–500 image budget is a starting estimate from the DEV pilot (E5 object-recall SD ≈ 0.6 pp over seeds); it is
not a power guarantee. Natural outputs and enriched challenge cases (E3) must be sampled and reported separately.
