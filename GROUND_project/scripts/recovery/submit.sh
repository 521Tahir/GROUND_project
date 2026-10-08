#!/bin/bash
# usage: submit.sh <exp> <seed> <priority> "<env assignments>" "<python command>"   (runs inside the V2 worktree)
CODE=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project
OUT=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z
exp=$1; seed=$2; prio=$3; envs=$4; pycmd=$5; marker=${6:-}
cd $CODE && source scripts/env.sh
cmd="${marker}cd $CODE && export GROUND_ROOT=$CODE R2_OUT=$OUT PYTHONPATH=$CODE && $envs $pycmd"
python scripts/gpu_queue.py submit --config configs/e03_ground_train_s0.yaml --exp "$exp" --seeds "$seed" --priority "$prio" --cmd "$cmd"
