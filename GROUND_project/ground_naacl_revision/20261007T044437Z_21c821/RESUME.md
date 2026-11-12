# RESUME — state for continuation (written 2026-10-07T04:54:54Z)
RUN_ROOT: /home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821
CODE (git worktree, branch naacl-revision): /home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/code/GROUND_project  (repo root is /home/tahirahmad; project subdir GROUND_project)
Source commit: 587cc7c76e5a787bc613827180e0100b214a967b
Queue daemon: NOT running at session start (last log 2026-10-06 11:04); 5 stale running/*.json with dead pids. Start with
  source scripts/env.sh; GROUND_ROOT=$CODE GROUND_GPUS="9,6,5,7,8" nohup python scripts/gpu_queue.py run --daemon > $GROUND_LOGS/queue_daemon4.log 2>&1 &
Foreign tenants (never touch): GPU5 plangen 22.9GB, GPU7/8 ollama 26-28GB (ycyoon), GPU8 tahir_Ont-code (user's other project). Free: 6, 9.
Background CPU jobs: build_ledger (E1/T01) -> /home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/experiments/E1_ontology_ledger/
Next: evidence map -> table recompute (T06/T07/T11/T12) -> protocol_lock.json -> timing pilot -> E2/E3/E5/E8 -> E4/E6/E7/E9 -> figures/theory/manuscript patches.

## Update 2026-10-07 ~05:40Z
- Worktree commits: e1faa89, 380b3f8, a68b802 (branch naacl-revision). Daemon pid in $GROUND_LOGS/queue_daemon4.log (started from CODE, GPU order 9,6,5,7,8).
- Done: T01 ledger (tables/table1), T06, T07 (+E36b), T11, evidence map, protocol_lock, PILOT, E8 (HermiT = closure; T_new 875/828/2423), E1 fixtures (10 pass), E5 table (tables/tableE5), Tables 2/3/5/8/9/10/12 rendered (tables/table*).
- Queued/running: E3ai s0 (axiom intervention, GPU); E2fnb0-4 / E2fwb0-2 (DEV fusion fits for no-T-Box and write-back controls, v4.2.7); E4poff0-2 (POES train-off retrainings, heavy, P1); E9fll0-4 (LLaVA fits).
- Next after fits land: read $GROUND_RESULTS/E2/E2_fit_*_v427_s*/claim_fusion.json -> fused_full_fit (a,b,c) per seed -> submit POPE n1000 + AMBER-d n3000 evals with GROUND_FUSION=a,b,c (notbox: + GROUND_ABOX_NOLIFT=1 GROUND_CLAIM=0,0,0.5; writeback: GROUND_CLAIM=0,1,0.5), method names ground_gx23s_notbox_v427 / ground_e35_writeback_v427; same for LLaVA (ground_llava_gx23s). E4: after trainings, eval e4_poesoff_s* with GROUND_POES_ETA=0 (infer-off) and DEV-selected eta (infer-on; DEV sweep first).
- Pending CPU work: E7 coupling test, E6 oracle diagnosis (ground_vlm.py:1139 router modes), theory docs, figures, manuscript patches, release package.

## Update ~06:10Z
- New: E2 table (precision/recall/yes-rate from predictions; experiments/E2_matched_controls), E6 table script, E4 submitter (dev/test modes), fig3_scrd_support (E5b), fig1_overview, fig_coverage error bars, Table 13 script (E39b when ready), packet C generator, release packager v0, RESULTS_TEXT_DRAFT.md, REPLACEMENT_PATCHES Part A final + B.6-B.8.
- Running: E3 (waiter b0xw215vf prints results + runs e3_collect), E39b stats (CPU), packet C (CPU), E2 POPE/AMBER evals on GPUs 6/9, E2 writeback fit s1, E9 llava fit s0.
- Held (hold_eta): E6oc/oa/ob (9) + E9fll1-4; release them after E4 trainings have started: mv $GROUND_QUEUE/hold_eta/E6*.json $GROUND_QUEUE/hold_eta/E9*.json $GROUND_QUEUE/pending/
- Then: python scripts/naacl/e2_submit_from_fits.py (writeback/llava evals); when e4_poesoff_s* exist: python scripts/naacl/e4_submit.py dev → test; e6_table.py; e2_table.py; t13_paired.py; fig_forest; make_release.py; master_results.py; final report.

## Update ~13:20Z
- Done since last note: E11b, E3 (both configs), E6, E9, E2 (test), E39b (v2 running with E2 controls), Table 8 re-rendered, fig_e3, Part C re-centring, final_report.py, e4_table.py, e9_table.py, e6_table.py.
- Pending: E4 chain (waiter b6lxwk3lc submits test evals after 15 DEV results; then run `python scripts/naacl/e4_table.py`), E2 write-back AMBER-d s1 (collector brqcvdcxx prints E2), E3ai1 (seed-1 claims) → `e3_collect.py`.
- Finish: `bash scripts/naacl/finalize.sh` then `RUN_ROOT=... python scripts/naacl/final_report.py`; read FINAL_REPORT.md.

## Final 2026-10-07T22:19:18Z
All jobs finished; queue empty of revision jobs. To regenerate everything: RUN_ROOT=/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821 bash code/GROUND_project/scripts/naacl/finalize.sh && RUN_ROOT=/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821 python code/GROUND_project/scripts/naacl/final_report.py. Daemon still running (kill the pid whose fd/1 is queue_daemon4.log when no longer needed). Human review: annotations/GUIDELINES.md.

## Final (round 2) 2026-10-08T07:13:48Z
All jobs finished. Round-2 additions: E3b, E6 caption oracles + abstention audit, E9 captions/cost, FW perturbations, T04 medical, E12b, T14 LoRA-only. Finalize: RUN_ROOT=/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821 bash code/GROUND_project/scripts/naacl/finalize.sh && python code/GROUND_project/scripts/naacl/final_report.py. Daemon pid: fd/1 -> queue_daemon4.log (stop when no longer needed).
