#!/bin/bash
until [ -f /home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/runs/A1_ancestor_bound/metrics.json ]; do sleep 30; done
/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext/submit.sh VNA2 0 P0 "GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=\$GROUND_CKPT/region_router_v23/region_router.pt GROUND_POES_ETA=0 GROUND_CRD_RESET=1" "python scripts/vnext/a2_sibling_repair.py"
