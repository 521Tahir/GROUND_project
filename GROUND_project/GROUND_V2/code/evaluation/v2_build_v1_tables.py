"""Regenerate the V1 (historical) LaTeX tables and macros for the V2 paper with the UNCHANGED V1 generator, reading the V1 JSON except for
the three tables that depend on the completed VL-32B direct-CoT retries, which are read from GROUND_V2/results/TABLE_DATA/v1_recomputed/.
Writes GROUND_V2/paper/tables/v1/*.tex and GROUND_V2/paper/v1_numbers.tex. GROUND_V1/paper is not touched."""
import os, shutil, tempfile
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"
TD = tempfile.mkdtemp(prefix="v1td_")
for f in os.listdir(V1 + "/results/TABLE_DATA"): shutil.copy2(f"{V1}/results/TABLE_DATA/{f}", TD)
for f in ("compute_matched.json", "name_intervention.json", "cost_model.json"): shutil.copy2(f"{V2}/results/TABLE_DATA/v1_recomputed/{f}", TD)
src = open(V1 + "/code/v1_build_tables.py").read()
src = src.replace('TD = V1 + "/results/TABLE_DATA"; TB = V1 + "/paper/tables"', f'TD = "{TD}"; TB = "{V2}/paper/tables/v1"')
src = src.replace('open(V1 + "/paper/v1_numbers.tex", "w")', f'open("{V2}/paper/v1_numbers.tex", "w")')
assert f'TB = "{V2}/paper/tables/v1"' in src and f'"{V2}/paper/v1_numbers.tex"' in src
exec(compile(src, "v1_build_tables.py", "exec"), {"__name__": "__main__"})
shutil.rmtree(TD); print("ok")
