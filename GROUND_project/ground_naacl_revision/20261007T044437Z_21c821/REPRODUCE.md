# REPRODUCE — exact commands (run from CODE = RUN_ROOT/code/GROUND_project; `source scripts/env.sh` first)

export RUN_ROOT=/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821
export CODE=$RUN_ROOT/code/GROUND_project; cd $CODE; source scripts/env.sh; export GROUND_ROOT=$CODE

## Audits (CPU)
python -m ground.ontology.build_ledger --out $RUN_ROOT/experiments/E1_ontology_ledger --src-dir $GROUND_DATA/ontology_sources --reference $GROUND_DATA/ontology_v23c/tbox_full.json   # Table 1 ledger
python scripts/naacl/t11_fidelity.py            # Table 11 (per-type fidelity, 5 fits)
python scripts/naacl/t07b_heldact_rescore.py    # E36b: activated held-out constraints for caption runs lacking E36 records
python scripts/naacl/t07_activated.py           # Table 7 (both conventions)
python scripts/naacl/t05b_tradeoff_rescore.py && python scripts/naacl/t05_tradeoff_table.py   # E5 (E42b + table)
python scripts/naacl/evidence_map.py            # audit/evidence_map.{csv,md}
python scripts/naacl/render_revision_tables.py  # tables/table{2,3,5,8,9,10,12a,12b}
python scripts/table14_report.py > $RUN_ROOT/tables/table14/table14.txt
python scripts/naacl/e8_reasoner_entailment.py  # HermiT (owlready2 + $GROUND_CEPH/tools/jdk-21*) consistency + T_new
python -m pytest tests/naacl -q                  # checker fixtures (10) + geometry coupling (3)
E39_GROUND=ground_gx23s python scripts/naacl/e39b_stats.py   # image-clustered paired bootstrap for the deployed identity
python scripts/naacl/master_results.py          # regenerate MASTER_RESULTS.{md,csv,json}

## Queue (GPU; one job per card; proctitle Tahir_Code)
GROUND_ROOT=$CODE GROUND_GPUS="9,6,5,7,8" nohup python scripts/gpu_queue.py run --daemon --poll 30 > $GROUND_LOGS/queue_daemon4.log 2>&1 &
# frozen config A / B env prefixes: $RUN_ROOT/inputs/frozen_config_{A,B}.env
# PILOT: python -m ground.eval.harness --model ground:$GROUND_CKPT/gx23_s0 --benchmark presence_dev --n 200 --seed 0 --exp PILOT --method-name ground_gx23s_dev
# E3: <config A env> python scripts/naacl/e3_axiom_intervention.py gx23_s0 --seed 0 --n 40 --exp E3 --method-name ground_gx23s
# E2 fits: <base env> GROUND_ABOX_NOLIFT=1 GROUND_CLAIM=0,0,0.5 python scripts/diag/claim_fusion.py gx23_s$s --n 600 --out $GROUND_RESULTS/E2/E2_fit_notbox_v427_s$s
#          <base env> GROUND_CLAIM=0,1,0.5 python scripts/diag/claim_fusion.py e35_writeback_s$s --n 600 --out $GROUND_RESULTS/E2/E2_fit_writeback_v427_s$s
# E2 evals: python scripts/naacl/e2_submit_from_fits.py   (POPE n1000 + AMBER-d n3000 per finished fit)
# E4 train-off: GROUND_GROUNDING_DIR=grounding_v23 python -m ground.train.stage2_mllm --anchor-router --align --no-lora --mention-stoplist --mention-member --steer pullback --poes-train-off --agca-layers 25,26 --sig-rank 64 --sig-iters 1500 --geometry $GROUND_CKPT/geometry_v23_s$s --tbox $GROUND_CKPT/geometry_v23_s$s/tbox_train_pruned.json --seed $s --epochs 1 --ontology-mode real --out $GROUND_CKPT/e4_poesoff_s$s
# E6 oracle: <config A env> GROUND_ROUTER_MODE=oracle GROUND_ORACLE_ABOX=$GROUND_CKPT/oracle_abox_coco_val2014.json GROUND_ORACLE_CONCEPTS_FROM_ABOX=1 [GROUND_ORACLE_ABOX_DISABLE=1] python -m ground.eval.harness --model ground:$GROUND_CKPT/gx23_s$s --benchmark pope --n 1000 --seed $s --exp E6 --method-name ground_gx23s_oracle_{concepts|abox|both}
# E9 LLaVA: <base env> GROUND_ABOX=$GROUND_CKPT/region_router_v23_llava_L28/region_router.pt GROUND_CLAIM=0,1,0.5 python scripts/diag/claim_fusion.py llava_gx23_s$s --n 600 --benchmarks presence_dev,presence_dev_adv --out $GROUND_RESULTS/E9/E9_fit_llava_v427_s$s ; then e2_submit_from_fits.py

## Figures
FIG_OUT=$RUN_ROOT/figures python -c "import sys; sys.path.insert(0,'scripts/naacl/figures'); import fig_results as F; [getattr(F,f)() for f in ('fig_runtime','fig_scaling','fig_coverage','fig_geometry','fig_forest','fig_sweeps')]"
