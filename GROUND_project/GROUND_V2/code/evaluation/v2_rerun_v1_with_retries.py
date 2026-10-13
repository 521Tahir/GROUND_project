"""Recompute the three V1 tables that depend on the completed VL-32B direct-CoT retries (compute_matched, name_intervention, cost_model) with
the UNCHANGED V1 code, writing to GROUND_V2/results/TABLE_DATA/v1_recomputed/ so the V1 artifacts stay untouched."""
import os, re
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; OUTD = "/home/tahirahmad/GROUND_project/GROUND_V2/results/TABLE_DATA/v1_recomputed"
for f in ("v1_compute_matched.py", "v1_name_intervention.py", "v1_cost_model.py"):
    src = open(f"{V1}/code/{f}").read()
    for name in ("compute_matched.json", "name_intervention.json", "cost_model.json", "cost_curves.json"):
        src = src.replace(f'V1 + "/results/TABLE_DATA/{name}"', f'"{OUTD}/{name}"').replace(f'V1 + "/results/FIGURE_DATA/{name}"', f'"{OUTD}/{name}"')
    print("==", f, flush=True); exec(compile(src, f, "exec"), {"__name__": "__main__"})
