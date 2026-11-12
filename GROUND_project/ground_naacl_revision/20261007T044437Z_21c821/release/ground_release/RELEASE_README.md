# GROUND — anonymised reviewable package (local, not published)
Code at worktree commit 66eb65e8e9424602df5a01be6184cd3f7ae4deb1 (branch naacl-revision). Datasets and checkpoints are NOT included (licenses/size);
their identities and hashes are in revision/inputs/input_manifest.json and revision/audit/protocol_lock.json.
Benchmarks: POPE (lmms-lab/POPE), COCO val2014 captions (CHAIR), AMBER, MMHal-Bench, GQA testdev-balanced, A-OKVQA, OK-VQA,
ScienceQA-IMG, MMMU, MuSLR — obtain from their original distributions under their licenses.
Ontology sources: WordNet 3.0 (nltk), Visual Genome v1.4 objects/attributes/relationships, ConceptNet 5.7 assertions.
Rebuild the T-Box: python -m ground.ontology.build --out <dir> --src-dir <sources> --n-concepts 30000 --theta-dj 0.02 --seed 0
Tables/figures: see revision/REPRODUCE.md. Human annotation: none returned (HUMAN_REVIEW_REQUIRED).
Generated 2026-10-08T07:30:53Z.
