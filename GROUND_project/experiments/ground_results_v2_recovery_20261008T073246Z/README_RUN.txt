GROUND Results V2 recovery run — 2026-10-08T07:58:35Z
OUT        = /home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z
CODE       = /home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project   (git worktree, branch v2-recovery, from naacl-revision 66eb65e; repo root /home/tahirahmad)
Prompt     = /home/tahirahmad/GROUND_project/GROUND_Results_V2_Recovery_Claude_Code_Prompt.txt
Previous   = /home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821 (MASTER_RESULTS.json = raw numbers behind the anchors)
GPUs       = physical 5,6,7,8,9 only (CUDA_VISIBLE_DEVICES=<id> -> cuda:0 inside); shared with the user's tahir_Ont-code jobs (never touched)
Proctitle  = 'Tahir_Code' (scripts/gpu_queue.py:21 setproctitle) — the queue daemon; jobs distinguished by run id / log, not by title
Queue      = $GROUND_QUEUE/{pending,running,done,failed}; daemon log $GROUND_LOGS/queue_daemon4.log; submit via /home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project/scripts/recovery/submit.sh <exp> <seed> <prio> "<env>" "<python cmd>"
Results    = /home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/<exp>/<variant>/metrics.json (+ predictions/trace jsonl); never written into the published tables
Splits     = /home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/splits/image_splits.json (dev_pool 2704 / conf_pool 2296; SPLITS_README.json); split-restricted presence rows under splits/grounding_dev|conf
Resume     = cd /home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project && source scripts/env.sh && python scripts/gpu_queue.py status ; then rerun only registry rows not COMPLETE (experiment_registry.csv); results dirs with metrics.json are complete
Daemon     = pid whose /proc/<pid>/fd/1 -> queue_daemon4.log (currently 1210042). It must be running for pending jobs to start.

STATE 2026-10-09T01:44:14Z: all registered compute COMPLETE except idle-card runtime (blocked). Resume = nothing to rerun; to add runtime when a card is idle: cd code/GROUND_project && source scripts/env.sh && CUDA_VISIBLE_DEVICES=<idle id> GROUND_ROOT=$PWD <config B env + GROUND_SCRD=0.3,0,8 GROUND_SCRD_V2=... GROUND_CRD_RESET=1> python -m ground.eval.profile_cost --model ground:$GROUND_CKPT/gx23_s0 --method-name ground_v428_confonly --n 20 --exp R2RT (and the same for the backbone and the released config B on the same card).
