"""Export GROUND-V4's certified-tier COCO leaf decisions (calibrator on CAL-FIT, Mondrian CRC on CAL-CONF at the pre-registered alpha) for every
V4 image -> ontocontrol/v4/leaf_decisions_v4.json. This is the visual evidence given, as text, to the reasoning-only baselines, so their
perception is identical to GROUND-V4's and only the reasoning differs."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation.v4_confirmatory as A
p = A.P(); thr = A.crc_per_leaf(p, A.ALPHA)
dec = {str(i): {c: A.leaf_decision(p(i, c), thr[c]) for c in A.COCO} for i in A.DEV + A.TEST}
json.dump({"alpha": A.ALPHA, "sources": list(A.SOURCES_FULL), "decisions": dec}, open(f"{A.OV}/leaf_decisions_v4.json", "w"))
print(len(dec), "images exported")
