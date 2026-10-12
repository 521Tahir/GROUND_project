"""OntoControl-OpenImages (V1, pre-registered 2026-10-12): an EXTERNAL, independently authored ontology.
Source: Open Images V4 bounding-box label hierarchy (bbox_labels_600_hierarchy.json, Google, CC BY 4.0), downloaded unmodified.
Groundable vocabulary V = the 80 COCO classes; an Open Images leaf/node is mapped to a COCO class only by exact (case-insensitive) display-name
match or a fixed, documented alias list. Categories = Open Images hierarchy nodes (excluding the root and nodes that are themselves COCO classes)
whose descendants map to >= 2 COCO classes; members = those COCO classes (the restriction of the external hierarchy to the groundable vocabulary).
No category, member or edge is invented. Gold = exhaustive COCO instances on the SAME DEV(150)/TEST(300) images as OntoControl-COCO.
Per image up to 6 yes + 6 no questions. Writes ontocontrol/user_ontology_oi.json, control_ontology_oi.json (= same, standard semantics),
{dev,test}_{user,control}_oi.jsonl, OI_REPORT.json."""
import json, os, random, zipfile, collections, csv
D = os.environ["GROUND_DATA"]; W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
OI = "/ceph_data/tahirahmad/GROUND_v2/data/openimages"
names = {r[0]: r[1] for r in csv.reader(open(f"{OI}/class-descriptions-boxable.csv"))}
H = json.load(open(f"{OI}/bbox_labels_600_hierarchy.json"))
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
ALIAS = {"motorcycle": "Motorcycle", "airplane": "Airplane", "tv": "Television", "couch": "Couch", "potted plant": "Houseplant", "dining table": "Table",
         "cell phone": "Mobile phone", "laptop": "Laptop", "mouse": "Computer mouse", "remote": "Remote control", "keyboard": "Computer keyboard",
         "microwave": "Microwave oven", "refrigerator": "Refrigerator", "hair drier": "Hair dryer", "sports ball": "Ball", "wine glass": "Wine glass",
         "donut": "Doughnut", "hot dog": "Hot dog", "teddy bear": "Teddy bear", "traffic light": "Traffic light", "fire hydrant": "Fire hydrant",
         "stop sign": "Stop sign", "parking meter": "Parking meter", "baseball bat": "Baseball bat", "baseball glove": "Baseball glove",
         "tennis racket": "Tennis racket", "skis": "Ski", "tie": "Tie", "orange": "Orange", "cup": "Coffee cup", "bench": "Bench"}
lower = {v.lower(): k for k, v in names.items()}
coco_of = {}
for c in COCO:
    n = ALIAS.get(c, c)
    if n.lower() in lower: coco_of[lower[n.lower()]] = c
desc = collections.defaultdict(set); parent_names = {}
def walk(node, ancestors):
    mid = node["LabelName"]
    if mid in coco_of:
        for a in ancestors: desc[a].add(coco_of[mid])
    for ch in node.get("Subcategory", []): walk(ch, ancestors + [mid])
walk(H, [])
cats = {}
for mid, m in desc.items():
    if mid not in names: continue                      # root (/m/0bl9f) has no display name
    nm = names[mid].lower()
    if nm in COCO or len(m) < 2: continue
    cats[nm] = {"family": "OI", "oi_id": mid, "rules": [{"type": "union", "of": sorted(m), "note": "Open Images hierarchy descendants"}], "members": sorted(m)}
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; gold = collections.defaultdict(set)
for a in inst["annotations"]: gold[a["image_id"]].add(cn[a["category_id"]])
rep = {"source": "Open Images V4 bbox_labels_600_hierarchy.json (CC BY 4.0)", "coco_mapped": len(coco_of), "coco_unmapped": sorted(set(COCO) - set(coco_of.values())),
       "n_categories": len(cats), "categories": {k: v["members"] for k, v in sorted(cats.items())}}
for split in ("dev", "test"):
    imgs = {}
    for l in open(f"{O}/{split}_user.jsonl"): q = json.loads(l); imgs[q["image_id"]] = q["file"]
    out = []
    for iid, fn in sorted(imgs.items()):
        rr = random.Random(iid); P = gold[iid]; ys, ns = [], []
        for k, d in cats.items():
            g = bool(set(d["members"]) & P)
            (ys if g else ns).append({"image_id": iid, "file": fn, "category": k, "family": "OI", "gold": g, "conflict": False, "members_present": sorted(set(d["members"]) & P)})
        rr.shuffle(ys); rr.shuffle(ns); k_ = min(6, len(ys), len(ns)); out += ys[:k_] + ns[:k_]
    for kind in ("user", "control"):
        with open(f"{O}/{split}_{kind}_oi.jsonl", "w") as f:
            for x in (out if kind == "user" else []): f.write(json.dumps(x) + "\n")
    rep[split] = {"n_q": len(out), "yes": sum(x["gold"] for x in out), "images": len({x["image_id"] for x in out})}
json.dump(cats, open(f"{O}/user_ontology_oi.json", "w"), indent=1); json.dump({}, open(f"{O}/control_ontology_oi.json", "w"))
json.dump(rep, open(f"{O}/OI_REPORT.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "categories"}, indent=1)); print(list(rep["categories"].items())[:12])
