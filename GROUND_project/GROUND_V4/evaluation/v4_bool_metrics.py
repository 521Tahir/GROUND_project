"""Descriptive companion to the locked confirmatory run: the locked script records only GROUND-V4's accuracy on Bool-V4 (OUT["bool_v4"]),
so T1's macro-recall, coverage and unjustified-NO cells for that row had no source. This recomputes GROUND-V4's Bool-V4 TEST predictions at
the confirmatory operating point (threshold t read from the confirmatory JSON, never re-selected) and scores them with the same metrics3 used
for every other row. Checks that its accuracy equals the confirmatory value. Writes GROUND_V4/results/v4_bool_metrics.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_confirmatory as vc
CONF = json.load(open(os.environ.get("OC_V4_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json")))
p = vc.P(); ctx = {"p": p, "thr": vc.crc_per_leaf(p, vc.ALPHA), "iv": vc.va_per_leaf(p)}
pred = vc.run_bool(ctx, CONF["bool_v4"]["t"]); Tb = vc.qs("bool_v4", "test")
m = vc.metrics3(pred, ["YES" if q["gold"] else "NO" for q in Tb])
assert abs(m["acc"] - CONF["bool_v4"]["acc"]) < 1e-9, (m["acc"], CONF["bool_v4"]["acc"])
m["t"] = CONF["bool_v4"]["t"]
json.dump(m, open("/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_bool_metrics.json", "w"), indent=1); print(m)
