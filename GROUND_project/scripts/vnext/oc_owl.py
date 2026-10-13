"""OntoControl with an open-vocabulary DETECTOR as the evidence source (pre-registered 2026-10-12; reviewer request).
OWLv2 (google/owlv2-base-patch16-ensemble), per image: score(text) = max over predicted boxes of the sigmoid objectness-conditioned class logit for
the text query "a photo of a <text>". Queries: every COCO leaf (80) and every category NAME of every OntoControl-COCO ontology (o1, o2, WordNet, lexical
variants). Methods built from these scores (analysis script): Det-B0 = score of the category name (name prior, no definition); Det-LLM = max over the
LLM-compiled members; Det-ONTO = max over the reasoner-compiled members (GROUND-ONTO interface with detector evidence). Output: ontocontrol/owl_scores.jsonl"""
import json, os, sys, time, zipfile
from io import BytesIO
import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]; t0 = time.time()
mid = "google/owlv2-base-patch16-ensemble"; proc = Owlv2Processor.from_pretrained(mid); model = Owlv2ForObjectDetection.from_pretrained(mid).to("cuda:0").eval()
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
names = set()
for f in ("user_ontology.json", "user_ontology_o2.json", "user_ontology_wn.json", "control_ontology_wn.json", "user_ontology_lex.json", "user_ontology_o2_lex.json", "control_ontology.json", "control_ontology_o2.json"):
    if os.path.exists(f"{O}/{f}"): names |= set(json.load(open(f"{O}/{f}")))
queries = sorted(set(COCO) | names); print(len(queries), "queries", flush=True)
imgs = {}
ZN = os.environ.get("OC_ZIP", "train2014")      # V2: other COCO split / image list
if os.environ.get("OC_IMAGES"):
    _J = json.load(open(os.environ["OC_IMAGES"])); imgs = {i: _J["file"][str(i)] for sp in ("dev", "test") for i in _J[sp]}
else:
    for sfx in ("", "_o2"):
        for split in ("dev", "test"):
            for l in open(f"{O}/{split}_user{sfx}.jsonl"): q = json.loads(l); imgs[q["image_id"]] = q["file"]
zimg = zipfile.ZipFile(f"{D}/coco/{ZN}.zip"); out_p = os.environ.get("OC_OUT") or f"{O}/owl_scores.jsonl"
done = {json.loads(l)["image_id"] for l in open(out_p)} if os.path.exists(out_p) else set()
texts = [f"a photo of a {q}" for q in queries]
with open(out_p, "a") as f, torch.inference_mode():
    for k, (iid, fn) in enumerate(sorted(imgs.items())):
        if iid in done: continue
        img = Image.open(BytesIO(zimg.read(f"{ZN}/{fn}"))).convert("RGB"); sc = {}
        for i in range(0, len(texts), 64):
            inp = proc(text=[texts[i:i + 64]], images=img, return_tensors="pt").to("cuda:0")
            logits = model(**inp).logits[0]               # (num_boxes, num_queries)
            s = torch.sigmoid(logits).max(0).values.float().cpu().tolist()
            sc.update(dict(zip(queries[i:i + 64], s)))
        f.write(json.dumps({"image_id": iid, "s": sc}) + "\n"); f.flush()
        if (k + 1) % 50 == 0: print(f"{k+1}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
