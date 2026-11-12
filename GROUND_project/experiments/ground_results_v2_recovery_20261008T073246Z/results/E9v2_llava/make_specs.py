import json,glob,os
R=os.environ["GROUND_RESULTS"]; O="/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/E9v2_llava"
def runs(p): return sorted(x for x in glob.glob(f"{R}/{p}/predictions.jsonl") if "_superseded" not in x)
cap={"metric_family":"captions","target":{"label":"LLaVA-1.5 + GROUND v4.2.8-rc1 (fixed port, locked variant)","runs":runs("R2VAL/R2VAL_ground_llava_v428_confonly_captions_n500_s[0-2]")},
 "baselines":[{"label":"LLaVA-1.5-7B backbone","runs":runs("E03/E03_llava_1_5_7b_captions_n500_s[0-2]"),"matching":"same images/eval seeds (seed-paired)"},
              {"label":"LLaVA + GROUND released (port defect: constraint inert)","runs":runs("E06/E06_ground_llava_gx23_captions_n500_s[0-2]"),"matching":"same checkpoints, seed-paired"},
              {"label":"LLaVA + fixed port + LEGACY S-CRD (fix-only control)","runs":runs("R2VAL/R2VAL_ground_llava_fixtok_legacy_scrd_captions_n500_s[0-2]"),"matching":"same checkpoints, seed-paired"}]}
json.dump(cap,open(O+"/spec_llava_captions.json","w"))
pope={"metric_family":"binary","target":{"label":"LLaVA-1.5 + GROUND v4.2.8-rc1 (fixed port), POPE","runs":runs("R2VAL/R2VAL_ground_llava_v428_pope_n1000_s[0-2]")},
 "baselines":[{"label":"LLaVA-1.5-7B backbone","runs":runs("E0[23]/E0[23]_llava_1_5_7b_pope_n1000_s[0-2]"),"matching":"same POPE items, seed-paired"},
              {"label":"LLaVA + GROUND v4.2.7 claim rule (released port)","runs":runs("E9/E9_ground_llava_gx23s_pope_n1000_s[0-2]"),"matching":"same checkpoints/fusion, seed-paired"}],"append":True}
json.dump(pope,open(O+"/spec_llava_pope.json","w"))
print("captions target",len(cap["target"]["runs"]),[len(b["runs"]) for b in cap["baselines"]],"| pope target",len(pope["target"]["runs"]),[len(b["runs"]) for b in pope["baselines"]])
