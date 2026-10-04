# G07 — Cross-entity support/conflict in the existence claim (Figure 7)

**Status: RESOLVED** (verified, fixed, tested, DEV-selected, documented; Figure 7 regenerated from the same-entity
records; all config-A benchmark cells recomputed under the same-entity rule, E55, 16 cells, 0 failures).

## 1. Finding

Figure 7 showed, for the claim ∃e.car(e), "car ⊓ tree ⊑ ⊥ on e10 (tree)". That is the conflict of asserting *car*
on a *tree* entity, i.e. an entity that is not the witness of the claim. Tracing the deployed claim score
(v4.1.7–4.2.6 "image" rule, `claim_score` mode="image", METHODOLOGY Eq. 22):

    s = ê(C) − λ_c · min_k conflict(C, e_k)

- ê(C) = max(entity-lifted evidence, top-8-cell pooled evidence). In 842 of the 961 POPE claims of E24 the
  queried concept has **no ABox entity**, so its evidence is the spatially unbound pooled fallback.
- The conflict term is the minimum over **all** entities, so whenever it fires it is the conflict of some entity
  chosen by the minimum, not of a witness. In E24 (corrected conflict, seed 0) the term fired 20 times; in 18 of
  them the evidence was pooled and the conflict belonged to an unrelated entity (banana vs *trunk*, person vs
  *road*, orange vs *yellow*, …). On the 600 presence-dev questions it fired 31 times, 31 of them cross-entity.
- Figure 7 additionally listed, for every row, the per-entity conflict of typing *each* entity as C and printed
  the largest one — in 786 of 961 rows an entity of a different concept — as the claim's "conflict".

The paper's Eq. (14), s∃(C) = max_k [q(C|e_k) − λ_c conflict_t(C,e_k)] with the empty-entity case 0, is
same-entity by construction and was **not** the deployed computation. The sentence "It does not combine evidence
from one entity with the conflict score of another" was therefore not true of the released implementation.

## 2. Fix

- `claim_score_detail` (ground/modules/scrd.py) now records the witness e* = argmax_k q(C|e_k), the evidence
  source (entity / pooled), the conflict **on the witness**, a `same_entity` flag (false whenever a conflict is
  combined with evidence that does not come from the same entity, including pooled evidence) and the conflicts of
  all other entities (`cross_entity_conflicts`, recorded, never used). New mode `entity_strict` implements paper
  Eq. (14) verbatim. The DEV fitting script uses the same function.
- Pre-registered selection (ADR-009) on 600 presence-dev questions, corrected Eq. 7 conflict, 2-fold CV:

| rule | conflict fired | cross-entity term used | fused acc at λ_c = 0 / 0.5 / 1 |
|---|---:|---:|---|
| image (deployed before) | 31 | 31 | 94.50 / 94.33 / 94.33 |
| entity (E33) | 189 | 136 | 94.33 / 93.67 / 93.67 |
| entity_strict (Eq. 14) | 189 | 0 | 94.00 / 93.50 / 93.50 |

  entity_strict is 0.50 pp below the deployed rule at the best λ_c, within the pre-registered margin, and is
  adopted (METHODOLOGY 4.2.7, `ground_gx23s`, `gx23s_frozen_config_A.env`: GROUND_CLAIM_MODE=entity_strict,
  GROUND_FUSION=0.7005,0.8221,1.1399, λ_c = 1 by the 4.1.7 convention). Config-B (S-CRD) cells are unaffected.
- Tests (`tests/test_claim_entity.py`): a conflict on a different entity does not reduce the witness score
  (entity / entity_strict) and is flagged in image mode; a conflict on the witness itself reduces the score; the
  image-mode minimum from a non-witness entity is flagged `same_entity=False`; pooled evidence without a witness
  carries no conflict term under Eq. 14 (score 0 with no entity); the Figure-7 annotation names the witness,
  its own conflict, and marks other-entity conflicts "not used". Full suite: 113 passed.
- Figure 7: blue solid box = witness entity, support and conflict read on it only; grey dashed boxes = other
  entities whose conflict is shown for reference and marked "not used"; rows with pooled evidence say so.
  Regenerated from `E24/E24_gx23s_pope_analysis_s0` (same-entity rule, live re-run outcomes): 961 claims, the
  conflict term fires 68 times, **0 cross-entity uses** (the entity whose conflict is subtracted equals the entity
  whose evidence is used in all 961 rows; `reports/G06_record_audit.json`). Outcomes: corrected 48, broken 15, both
  wrong 81, both right 817 (image rule, same conflict: 32 / 6 / 97 / 826); 25 of 961 answers differ from the image
  rule. The panels also expose the ABox-quality limitation honestly: the entity that realises Eq. (14) is often a
  lens entity with a non-object label (e.g. "a", "height", "cream"), which is the known weak point of the
  lexical lens (Limitations).

## 3. Regenerated / pending

Regenerated: claim-score provenance, DEV fits, Figure 7 (`E24/E24_gx23s_pope_analysis_s0`), and E55
(`ground_gx23s`, 5 seeds unless stated; Table XXX row 4; `reports/manuscript_tables.txt`):

| rule | POPE-rand F1 | POPE-pop F1 | POPE-adv F1 | POPE acc | AMBER-d F1 | MME-hal acc (3) | HallusionBench acc (3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| image rule, Eq. 7 conflict (v4.2.6) | 89.6 ± 1.8 | 88.3 ± 1.1 | 88.0 ± 2.4 | 89.3 ± 0.5 | 87.6 ± 0.5 | — | — |
| **Eq. 14 same-entity (v4.2.7, deployed)** | 91.1 ± 1.5 | 89.5 ± 1.3 | 88.3 ± 2.2 | 90.0 ± 0.7 | 87.1 ± 0.6 | 92.5 | 66.3 ± 0.1 |

POPE improves on every partition; AMBER-d F1 falls by 0.5 (within one seed std; backbone 87.4); HallusionBench
returns to the backbone level (66.4). Config-B cells (captions, AMBER-g, MMHal) and the certificate are unchanged
(`ground_gx23c8` / `ground_gx23c`, Table XXX). Remaining manuscript work: apply items 9–12 of
`docs/G06_manuscript_patch.md`.
