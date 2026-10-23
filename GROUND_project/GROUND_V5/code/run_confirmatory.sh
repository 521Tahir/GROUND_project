#!/bin/bash
# Run the GROUND V5 confirmatory analysis EXACTLY ONCE: refuses if a result already exists; requires the input check to pass; archives stdout,
# the git heads and the result's sha256 under GROUND_V5/results/stdout/.
set -e
ROOT=/home/tahirahmad/GROUND_project; cd $ROOT; OUT=$ROOT/GROUND_V5/results; L=/ceph_data/tahirahmad/GROUND_v2/logs/v5
[ -f $OUT/v5_confirmatory.json ] && { echo "REFUSED: $OUT/v5_confirmatory.json exists (the confirmatory analysis runs once)"; exit 1; }
python3 GROUND_V5/code/v5_check_inputs.py || { echo "REFUSED: inputs incomplete"; exit 1; }
mkdir -p $OUT/stdout
# a partial stdout of an earlier attempt that produced no result file is kept as an archive (never overwritten)
if [ -f $OUT/stdout/confirmatory_v5_stdout.txt ]; then n=1; while [ -f $OUT/stdout/confirmatory_v5_stdout_attempt$n.txt ]; do n=$((n+1)); done; mv $OUT/stdout/confirmatory_v5_stdout.txt $OUT/stdout/confirmatory_v5_stdout_attempt$n.txt; echo "archived earlier partial stdout as attempt$n"; fi
{ echo "main $(git rev-parse HEAD)"; echo "worktree $(git -C experiments/ground_vnext_20261010T021748Z/code/GROUND_project rev-parse HEAD)"; echo "lock $(cat experiments/ground_vnext_20261010T021748Z/ontocontrol/v5/LOCKED)"; date -u; } > $OUT/stdout/confirmatory_v5_stdout.txt
(time OC_V5_NB=10000 python3 GROUND_V5/code/v5_confirmatory.py) >> $OUT/stdout/confirmatory_v5_stdout.txt 2>&1
echo "EXIT $?" >> $OUT/stdout/confirmatory_v5_stdout.txt
sha256sum $OUT/v5_confirmatory.json > $OUT/stdout/v5_confirmatory.sha256
echo "[$(date -u +%FT%TZ)] CONFIRMATORY RUN DONE $(cat $OUT/stdout/v5_confirmatory.sha256)" >> $L/chain.log
tail -3 $OUT/stdout/confirmatory_v5_stdout.txt
