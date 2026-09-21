# Reproducing Tables III–V (GROUND-X v2.3)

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
7. **Frozen inference config** (all seeds): `GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 GROUND_SCRD=0.3,2,1`.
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
