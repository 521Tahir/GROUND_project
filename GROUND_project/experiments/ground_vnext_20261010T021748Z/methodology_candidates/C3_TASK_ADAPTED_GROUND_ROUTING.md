# C3 — Prompt-form routing between a task-adapted GROUND (LoRA r=64 + modules) and the released GROUND

**Owner: the concurrent Cursor campaign** (experiments/router_dev/DECISION.md, RTCONFIRM). Not re-run here.
DEV decision (accepted): short-answer/multiple-choice prompts → ground_tl, yes/no and captions → gx23; pooled DEV accuracy +4.8 pp [+4.2, +5.4].
Test (RTCONFIRM, 5 seeds): A-OKVQA 87.5, OK-VQA 75.1, GQA 63.5, ScienceQA-IMG 93.6, MMMU 54.3, MuSLR 67.0.
Fairness: MR-MKG has the same LoRA r=64 / targets / 1 epoch / lr 2e-5 / data (+KG prompts) — capacity-matched comparison.
Novelty: none as a mechanism (routing by prompt form + more trainable capacity); it removes the reasoning deficit but must be reported as task adaptation, not ontology.
