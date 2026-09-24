# Reproducing Tables III–XII (GROUND-X v2.3)

Environment: `source scripts/env.sh` (paths on Ceph via the space-free symlink), GPUs 5–8,
`pytest tests/ -q` green. All commands go through `scripts/gpu_queue.py submit` and write a
`run_manifest.json` per run; `scripts/verify_results.py` must exit 0 before rendering.

1. **Ontology (E01, T-Box v2.3c)** — `python -m ground.ontology.build --out $GROUND_DATA/ontology_v23c --src-dir $GROUND_DATA/ontology_sources --n-concepts 30000 --theta-dj 0.02 --holdout-frac 0.2 --seed 0`
   (uses `data/coco_wordnet_map.json`). Checks: `scripts/diag/tbox_visual_check.py`,
   `scripts/diag/reasoner_check.py --tbox .../tbox_train.json`.
2. **Geometry (stage 1)** per seed s∈0..4 — `python -m ground.train.stage1_geometry --tbox $GROUND_DATA/ontology_v23c/tbox_train.json --out $GROUND_CKPT/geometry_v23_s$s --seed $s --steps 100000`
   (hard gate fidelity ≥ 0.95; pruning protects benchmark chains).
3. **Grounding data** — `GROUND_TBOX=$GROUND_CKPT/geometry_v23_s0/tbox_train_pruned.json GROUND_GROUNDING_DIR=grounding_v23 python scripts/build_coco_grounding.py`, then
   `scripts/build_hyper_presence.py`, `scripts/build_presence_dev_adv.py` (same env).
4. **Router (zero-shot lens)** — `GROUND_TBOX=... GROUND_GROUNDING_DIR=grounding_v23 python scripts/diag/lens_calibrate.py --layer 27 --n-dev 600 --out $GROUND_CKPT/region_router_v23`.
5. **Stage 2** per seed — `GROUND_GROUNDING_DIR=grounding_v23 python -m ground.train.stage2_mllm --anchor-router --align --no-lora --mention-stoplist --mention-member --steer pullback --agca-layers 25,26 --sig-rank 64 --sig-iters 1500 --ontology-mode real --geometry $GROUND_CKPT/geometry_v23_s$s --tbox $GROUND_CKPT/geometry_v23_s$s/tbox_train_pruned.json --out $GROUND_CKPT/gx23_s$s --seed $s --epochs 1`
   (shuffled control: `--ontology-mode shuffled --out $GROUND_CKPT/gx23_shuffled_s$s`).
6. **Fusion fit (DEV only)** — `GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt python scripts/diag/claim_fusion.py gx23_s0 --n 600 --benchmarks presence_dev,presence_dev_adv --out $GROUND_RESULTS/GXDEV/GXDEV_gx23_claim_fusion_adv_s0`
   → λ=1 parameters (0.535, 0.875, 0.077).
7. **Frozen inference config** (all seeds). Config A (QA: POPE, AMBER-d, GQA, MMMU, MuSLR,
   A-OKVQA, OK-VQA, ScienceQA, certify, calibrate):
   `GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0`;
   config B (generative: captions/CHAIR, AMBER-g, MMHal) = A + `GROUND_SCRD=0.3,2,1`.
   The inference path is the η = 0 identity fast path, level 2 (METHODOLOGY 4.2.3; default,
   `GROUND_OMP_FASTPATH=0` restores the original path — outputs are identical, only cost differs).
8. **Evaluations** (exp E19, method `ground_gx23`, seeds 0..4) with the env above:
   `python -m ground.eval.harness --benchmark {pope,aokvqa,okvqa,gqa,scienceqa,mmmu,muslr} --n 1000`,
   `python -m ground.eval.captions --n 500`, `python -m ground.eval.amber --task d --n 3000`,
   `--task g --n 500`, `python -m ground.eval.mmhal --phase gen && ... --phase judge`,
   `python -m ground.eval.certify --n 200`, `python -m ground.eval.calibrate --concepts --n 200`,
   `python -m ground.eval.calibrate --benchmark {aokvqa,mmmu,scienceqa} --n 500 --exp CAL`.
   Baselines: same commands with `--model {qwen2_5_vl_7b,vcd,opera,spin,mrmkg:<ckpt>,kg_rag,posthoc_verifier}`
   (SPIN: `GROUND_SPIN_LAYERS=20 GROUND_SPIN_SMALL=0.001` for yes/no tasks, `=16 / =0.0` otherwise).
9. **Tables and statistics** — `bash scripts/table3_final.sh` (verify → render → `analyze.py`
   per baseline → `reports/analysis_gx23/`), `python scripts/render_results.py`,
   `python scripts/make_figures.py`.

## Tables VI–XII

10. **Table VII — ablations (E21, seeds 0–2) and controls (E07, 5 seeds).** Ablations reuse the
    gx23 checkpoints with one switch each: no fusion (`GROUND_FUSION` unset), POES on
    (`GROUND_POES_ETA=1`), AGCA off (`GROUND_EVAL_LAMBDA=0`), no S-CRD (`GROUND_SCRD` unset on
    captions); method names `ground_gx23_{nofusion,poeson,agcaoff,noscrd}`. Shuffled control:
    the `gx23_shuffled_s$s` checkpoints (step 5) evaluated under config A/B as
    `ground_gx23_shuffled`; random-geometry control: the real `gx23_s$s` checkpoints with
    `GROUND_ONTOLOGY_MODE=random`, method `ground_gx23_random`. Statistics:
    `python scripts/analyze.py --exp E07 --exp-a E19 --exp-b E07 --method-a ground_gx23 --method-b ground_gx23_{shuffled,random} --benchmarks pope gqa mmmu`
    (`reports/stats/e07/`).
11. **Table VIII/IX — geometry and T-Box variants (E08/E09; stage-1 at 3 seeds, downstream seed 0).**
    Stage 1: `python -m ground.train.stage1_geometry --tbox $GROUND_DATA/ontology_v23c/tbox_train.json --out $GROUND_CKPT/e08v23_<variant>_s$s --seed $s --steps 100000 --variant {box_only,cone_only,single_space,fixed_curvature,v1_product_disj}`
    and `--tbox $GROUND_DATA/ontology_v23c/tbox_train_{cov25,cov50,cov75,cor10,cor20}.json --out $GROUND_CKPT/e09v23_<v>_s$s`
    (subsets from `scripts/make_tbox_subsets.py`). Variants failing the fidelity gate get no
    stage 2 (reported as `gate`). Stage 2 (seed 0) as in step 5 with `--geometry $GROUND_CKPT/e0{8,9}v23_<v>_s0 --out $GROUND_CKPT/gx_e0{8,9}v23_<v>_s0`;
    evaluations under config A/B, method `ground_e0{8,9}v23_<v>`, exp E08/E09:
    POPE, GQA, MuSLR, MMMU (`--n 1000`), certify (`--n 200`), captions (`--n 500`).
12. **Table VI — LLaVA-1.5-7B.** Lens: `python scripts/diag/lens_calibrate.py --backbone llava_1_5_7b --layer L --out $GROUND_CKPT/region_router_v23_llava_L$L`
    for L∈{16,20,24,28}; the DEV-best layer (28) is used. Stage 2 as step 5 with
    `--backbone llava_1_5_7b --out $GROUND_CKPT/llava_gx23_s$s`. Fusion refit:
    `GROUND_ABOX=$GROUND_CKPT/region_router_v23_llava_L28/region_router.pt python scripts/diag/claim_fusion.py llava_gx23_s0 --n 600 --benchmarks presence_dev,presence_dev_adv --out $GROUND_RESULTS/GXDEV/GXDEV_llava_gx23_claim_fusion_s0`
    → λ=1 parameters (0.713, 1.516, 0.004). Evaluations (exp E06, method `ground_llava_gx23`,
    seeds 0–4): POPE, GQA, MMMU under config A with the LLaVA lens/fusion; captions under B.
13. **Table XI — cost (E11).** `python -m ground.eval.profile_cost --model {qwen2_5_vl_7b,vcd,opera,spin,posthoc_verifier,ground:$GROUND_CKPT/gx23_s0} --method-name <m>_r{1,2,3} --exp E11`
    (idle card required; GROUND under config B; SPIN with `GROUND_SPIN_LAYERS=16 GROUND_SPIN_SMALL=0.0`).
    Attribution rows: `GROUND_OMP_FASTPATH={0,1}` and `GROUND_EVAL_DISABLE={crd,"crd,omp"}`.
    Output-equivalence evidence for every inference-path change: `scripts/diag/cmp_preds.py`
    on paired GXDEV runs (`reports/stats/e11/`).
14. **Table XII — AGCA scaling (E12).** `python -m ground.eval.scale_bench --exp E12` (rank-64
    signatures vs dense κ over ontology sizes; dense OOMs at ≥10k concepts and is reported so).
