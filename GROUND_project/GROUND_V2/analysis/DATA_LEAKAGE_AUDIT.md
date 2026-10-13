# Data leakage, label validity and TEST-use audit — GROUND V2

Sources:

- `analysis/leakage_v2.json`, from `code/evaluation/v2_leakage.py`;
- `analysis/gold_check_v2.json`, from `code/evaluation/v2_gold_check.py`;
- the V1 audit, `GROUND_V1/analysis/DATA_LEAKAGE_AUDIT.md`, still valid for the historical data;
- `experiments/manifests/CONFIRMATORY_PROTOCOL.md`, including its errata.

## 1. Confirmatory images (fresh COCO val2014)

| Check | Result |
|---|---|
| Fresh images (DEV/TEST) | 600 (200/400) |
| DEV ∩ TEST | 0 |
| ∩ CHAIR samples (seeds 0–4) and POPE images (2,906 val2014 ids) | 0 |
| ∩ any historical OntoControl split (train2014) | 0 |
| ∩ V1 LVIS split (val2017, which keeps the 2014 ids) | **5** → dropped from every analysis (1 DEV, 4 TEST; `lvis_overlap_ids.json`) |
| ∩ images used to fit the A4-plain calibrator (historical DEV) | 0 |
| Trained GROUND component in the confirmatory evidence | none (plain Qwen2.5-VL-7B margin + OWLv2) |

The LVIS overlap was found during this audit. At that point the fresh-evidence job was still running and no fresh model output had been read. The fix (dropping the images) applies to every method and is logged as a protocol erratum.

## 2. Structural independence of the new benchmarks

| Check | Result |
|---|---|
| Bool-V2 DEV templates | T1–T3 |
| Bool-V2 TEST templates | T4–T8 (no overlap with DEV) |
| Bool-V2 DEV ∩ TEST concepts | 0 |
| Bool-V2 operands | o2 user concepts, WordNet categories and COCO leaves. 26 operand *names* coincide with o1 names; **none** of them has the o1 definition. 21 are o2 definitions, and the 5 shared o2/WordNet names use the o2 definition after the fix in §3. |
| Retail concepts and names | Taken verbatim from the Google Product Taxonomy; the mapping to COCO uses LVIS synonyms, with no model and no hand-written alias |
| Retail versions 2015/2019/2021 | Identical on the groundable subtrees, so they are **not** counted as three ontologies |

## 3. Label validity

- **Gold = compiled ontology under exhaustive labels**, verified for every question of every benchmark (`gold_check_v2.json`):

| Benchmark | Questions | Mismatches |
|---|---|---|
| Retail | 1,894 | 0 |
| Bool-V2 | 3,978 | 0 |
| o1 | 4,911 | 0 |
| o2 | 4,719 | 0 |
| WordNet | 4,826 | 0 |
| Open Images | 2,422 | 0 |
| o1-misleading | 4,911 | 0 |
| o2-misleading | 4,719 | 0 |
| o1-neutral | 4,911 | 0 |
| o1-Bool | 2,990 | 0 |

- **Bug found by this check.** The first Bool-V2 build shipped WordNet definitions for 5 names whose gold used o2 definitions. Under that file, 294 of the 3,978 questions had a gold label that contradicted the stated definitions. It was fixed before any job read the file (HARNESS_CHANGELOG, 2026-10-13).
- **Source of gold.** Gold labels come from COCO's exhaustive instance annotations. COCO label noise affects all methods equally. We did not re-annotate, and no annotation in this work is described as an independent human annotation.
- **Human-authored user ontologies.** Writing new ontologies by real users requires human participants and is **BLOCKED** (see REVIEWER_WEAKNESS_V2, M5). The Retail taxonomy is human-authored by its publisher, but it is not a user-written task ontology made for this study.

## 4. TEST-use discipline

- **Historical TESTs** (o1, o2, WordNet, Open Images, LVIS, o1-Bool, renamings) were examined during V1 and are reported as *historical*. Nothing in V2 is selected on them: the V2 band, U-policy and calibrator are selected on DEV.
- **Fresh TEST.** It is used only by `v2_heldout.py`, exactly as frozen in the protocol, which was committed before any fresh output existed.
  - Every band, threshold, policy and template is chosen on fresh DEV, or on historical DEV for the calibrator.
  - The errata (counting slip, LVIS overlap, Bool-V2 definitions, and the added CHiLS/H3/Holm code) were all committed before the first fresh output was read.
  - The first exposure to any fresh-TEST number was a single aggregate edit-stream accuracy, printed while partial evidence was still being written. It is logged in the protocol, and no analysis choice was made after it.

## 5. Residual risks

1. COCO images may appear in the pre-training data of Qwen2.5-VL and OWLv2. The detection data used to train OWL-ViT-family detectors may include Visual Genome, which shares about 50k images with COCO. This cannot be checked from public information and affects every method that uses the same evidence equally. The in-context baselines use the same backbone.
2. The OK-VQA overlap of 41 historical images is analysed in V1 (sensitivity ≤ 0.6 points) and does not concern the fresh images, because the confirmatory evidence has no GROUND component.
