# Reproducibility audit — GROUND V2 (M11)

## What a third party receives
`ground_v2_artifact.tar.gz` is built by `code/build_artifact.py`. Its build report is `/ceph_data/tahirahmad/GROUND_v2/artifact/ARTIFACT_BUILD_REPORT.json`, which records the file count, size, SHA-256, anonymity check and self-test.

| Component | Included | How it is verified |
|---|---|---|
| Reference implementation and 15 property tests | yes | `pytest` inside the self-test copy |
| Every analysis script (one JSON per analysis) | yes | the self-test re-runs the gold check and M3, whose outputs are compared byte-for-byte with the repository |
| Ontologies, questions, edit streams (historical and fresh) | yes | `v2_gold_check.py`: gold equals the compiled ontology for every question |
| Cached leaf evidence (MLLM margins, OWLv2) and stored model outputs (baselines, compilers, direct CoT) | yes | all CPU analyses run from these |
| Result JSON and generated documents | yes | `analysis/RESULTS_HASHES.json` (SHA-256 of every results JSON) |
| GPU job scripts and the harness changelog | yes | re-running them requires the public models and COCO images |
| COCO annotations and images | no (public) | URL and SHA-256 recorded in `MANIFEST.json` |
| Model weights | no (public HF checkpoints) | model ids are in the scripts |
| Trained GROUND checkpoints | no (large; not needed for any GROUND-ONTO V2 number) | listed as not bundled |

## Automated verification of the manuscript
`code/verify_v2_numbers.py` exits 0 only if all of the following hold:
1. Regenerating `v1_numbers.tex`, `v2_numbers.tex` and every generated table from the JSON reproduces the committed files byte-for-byte. This catches stale and hand-edited values.
2. Every macro used in the paper is defined, and none is TBD.
3. No numeric literal appears in the prose, except reviewed design constants and paragraphs marked with a `% SOURCE:` comment.
4. The full-length master contains no `\appendix`.

It also writes the results hash manifest.

## Anonymization
Absolute paths, the user name and the e-mail address are rewritten. The build fails if any identifying string remains in any path or text file.

## Public release
**BLOCKED, owner action needed.** An anonymous public URL (e.g. Anonymous GitHub mirroring a repository) has to be created from the authors' account. No link is inserted into either PDF, and the paper says the artifact is not yet public.

## Determinism
- All generation is greedy.
- Bootstraps use fixed seeds.
- DEV/TEST splits come from fixed seed strings and id hashes.
- Model inference on GPU can differ in the last digits across hardware and library versions. The CPU analyses are deterministic given the stored evidence.
