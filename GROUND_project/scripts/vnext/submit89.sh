#!/bin/bash
# usage: submit.sh <exp> <seed> <prio> "<env>" "<python cmd>"   (vNext worktree; results under /home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/runs and $GROUND_RESULTS)
CODE=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; W=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z
exp=$1; seed=$2; prio=$3; envs=$4; pycmd=$5
cd $CODE && source scripts/env.sh && export GROUND_QUEUE=/ceph_data/tahirahmad/GROUND_v2/queue_vn89 GROUND_GPUS=8,9
cmd="cd $CODE && export GROUND_ROOT=$CODE VNEXT_W=$W PYTHONPATH=$CODE OMP_NUM_THREADS=4 && $envs $pycmd"
python scripts/gpu_queue.py submit --config configs/e03_ground_train_s0.yaml --exp "$exp" --seeds "$seed" --priority "$prio" --cmd "$cmd"
