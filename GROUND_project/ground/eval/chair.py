"""CHAIR — Caption Hallucination Assessment (Rohrbach et al., 2018).

CHAIR_s = fraction of captions containing ≥1 hallucinated COCO object.
CHAIR_i = hallucinated object mentions / all object mentions.

Protocol: generate a caption ("Please describe this image in detail.") for N
COCO val2014 images; extract MSCOCO-80 object mentions with the standard
synonym table; compare with the union of instance + caption-mentioned gold
objects (per the original paper's setup).
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Set

# standard CHAIR synonym mapping (Rohrbach et al. release, condensed)
COCO_SYNONYMS: Dict[str, List[str]] = {
    "person": ["person", "girl", "boy", "man", "woman", "kid", "child",
               "chef", "baker", "people", "adult", "rider", "children",
               "baby", "worker", "passenger", "sister", "brother", "biker",
               "policeman", "cop", "officer", "lady", "cowboy", "bride",
               "groom", "male", "female", "guy", "traveler", "mother",
               "father", "gentleman", "pitcher", "player", "skier",
               "snowboarder", "skater", "skateboarder", "surfer", "guys",
               "adults", "pedestrian", "pedestrians"],
    "bicycle": ["bicycle", "bike", "unicycle", "minibike", "trike"],
    "car": ["car", "automobile", "van", "minivan", "sedan", "suv", "hatchback",
            "cab", "jeep", "coupe", "taxicab", "limo", "taxi"],
    "motorcycle": ["motorcycle", "scooter", "motorbike", "moped"],
    "airplane": ["airplane", "jetliner", "plane", "airbus", "jet", "aircraft"],
    "bus": ["bus", "minibus", "trolley"],
    "train": ["train", "locomotive", "tramway", "caboose"],
    "truck": ["truck", "pickup", "lorry", "hauler", "firetruck"],
    "boat": ["boat", "ship", "liner", "sailboat", "motorboat", "dinghy",
             "powerboat", "speedboat", "canoe", "kayak", "yacht", "catamaran",
             "gondola", "ferry", "houseboat", "vessel"],
    "traffic light": ["traffic light", "street light", "streetlight",
                      "stop light", "stoplight"],
    "fire hydrant": ["fire hydrant", "hydrant"],
    "stop sign": ["stop sign"],
    "parking meter": ["parking meter"],
    "bench": ["bench", "pew"],
    "bird": ["bird", "ostrich", "owl", "seagull", "goose", "duck", "parakeet",
             "falcon", "robin", "pelican", "waterfowl", "heron", "hummingbird",
             "mallard", "finch", "pigeon", "sparrow", "seabird", "osprey",
             "blackbird", "fowl", "shorebird", "woodpecker", "egret",
             "chickadee", "quail", "bluebird", "kingfisher", "buzzard",
             "willet", "gull", "swan", "bluejay", "flamingo", "cormorant",
             "parrot", "loon", "gosling", "waterbird", "pheasant", "rooster",
             "sandpiper", "puffin", "condor", "vulture", "macaw", "peacock",
             "eagle", "hawk", "chicken", "cock", "crow", "raven", "dove"],
    "cat": ["cat", "kitten", "feline", "tabby"],
    "dog": ["dog", "puppy", "beagle", "pup", "chihuahua", "schnauzer",
            "dachshund", "rottweiler", "canine", "pitbull", "collie", "pug",
            "terrier", "poodle", "labrador", "doggie", "doberman", "mutt",
            "doggy", "spaniel", "bulldog", "sheepdog", "weimaraner",
            "corgi", "cocker", "greyhound", "retriever", "brindle", "hound",
            "whippet", "husky"],
    "horse": ["horse", "colt", "pony", "racehorse", "stallion", "equine",
              "mare", "foal", "palomino", "mustang", "clydesdale", "bronc",
              "bronco"],
    "sheep": ["sheep", "lamb", "ram", "goat", "ewe"],
    "cow": ["cow", "cattle", "oxen", "ox", "calf", "holstein", "heifer",
            "buffalo", "bull", "zebu", "bison"],
    "elephant": ["elephant"],
    "bear": ["bear", "panda"],
    "zebra": ["zebra"],
    "giraffe": ["giraffe"],
    "backpack": ["backpack", "knapsack"],
    "umbrella": ["umbrella"],
    "handbag": ["handbag", "wallet", "purse", "briefcase"],
    "tie": ["tie", "bow", "bow tie"],
    "suitcase": ["suitcase", "suit case", "luggage"],
    "frisbee": ["frisbee"],
    "skis": ["skis", "ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["sports ball", "ball"],
    "kite": ["kite"],
    "baseball bat": ["baseball bat"],
    "baseball glove": ["baseball glove"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard", "longboard", "skimboard", "shortboard",
                  "wakeboard"],
    "tennis racket": ["tennis racket", "racket", "racquet"],
    "bottle": ["bottle"],
    "wine glass": ["wine glass"],
    "cup": ["cup", "mug"],
    "fork": ["fork"],
    "knife": ["knife", "pocketknife", "knives"],
    "spoon": ["spoon"],
    "bowl": ["bowl", "container"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich", "burger", "sub", "cheeseburger", "hamburger"],
    "orange": ["orange"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot"],
    "hot dog": ["hot dog"],
    "pizza": ["pizza"],
    "donut": ["donut", "doughnut", "bagel"],
    "cake": ["cake", "cheesecake", "cupcake", "shortcake", "coffeecake",
             "pancake"],
    "chair": ["chair", "seat", "stool"],
    "couch": ["couch", "sofa", "recliner", "futon", "loveseat", "settee"],
    "potted plant": ["potted plant", "houseplant"],
    "bed": ["bed"],
    "dining table": ["dining table", "table"],
    "toilet": ["toilet", "urinal", "commode", "lavatory", "potty"],
    "tv": ["tv", "television", "monitor", "televisions", "screen"],
    "laptop": ["laptop", "computer", "notebook", "netbook", "macbook"],
    "mouse": ["mouse"],
    "remote": ["remote"],
    "keyboard": ["keyboard"],
    "cell phone": ["cell phone", "mobile phone", "phone", "cellphone",
                   "telephone", "iphone", "smartphone"],
    "microwave": ["microwave"],
    "oven": ["oven", "stovetop", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink"],
    "refrigerator": ["refrigerator", "fridge", "freezer"],
    "book": ["book"],
    "clock": ["clock"],
    "vase": ["vase"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "teddybear"],
    "hair drier": ["hair drier", "hairdryer"],
    "toothbrush": ["toothbrush"],
}

_SYN2OBJ: Dict[str, str] = {}
for obj, syns in COCO_SYNONYMS.items():
    for s in syns:
        _SYN2OBJ[s] = obj
_MAX_SYN_WORDS = max(len(s.split()) for s in _SYN2OBJ)


def extract_coco_objects(text: str) -> Set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    found: Set[str] = set()
    i = 0
    while i < len(words):
        hit = None
        for L in range(min(_MAX_SYN_WORDS, len(words) - i), 0, -1):
            cand = " ".join(words[i:i + L])
            sing = cand[:-1] if cand.endswith("s") and cand[:-1] in _SYN2OBJ \
                else cand
            if cand in _SYN2OBJ:
                hit = (_SYN2OBJ[cand], L)
                break
            if sing in _SYN2OBJ:
                hit = (_SYN2OBJ[sing], L)
                break
        if hit:
            found.add(hit[0])
            i += hit[1]
        else:
            i += 1
    return found


def load_chair_annotations(coco_dir: Path, n: int = 500, seed: int = 0,
                           split: str = "val"):
    """→ list of {image_path, gold_objects} from val2014 instances+captions.

    split="dev" (v4.0, HARNESS_CHANGELOG 2026-09-18): the same construction on
    the 5,000 held-out COCO-TRAIN images of the grounding DEV split
    ($GROUND_DATA/grounding/coco_dev_regions.jsonl). Used for selecting
    GROUND-X thresholds; the val protocol is untouched."""
    import random
    ann_zip = coco_dir / "annotations_trainval2014.zip"
    tag = "train" if split == "dev" else "val"
    with zipfile.ZipFile(ann_zip) as z:
        inst = json.loads(z.read(f"annotations/instances_{tag}2014.json"))
        caps = json.loads(z.read(f"annotations/captions_{tag}2014.json"))
    keep = None
    if split == "dev":
        import os
        dev_f = Path(os.environ["GROUND_DATA"]) / "grounding" / "coco_dev_regions.jsonl"
        keep = {json.loads(l)["image_id"] for l in open(dev_f)}
    cat_name = {c["id"]: c["name"] for c in inst["categories"]}
    gold: Dict[int, Set[str]] = {}
    for a in inst["annotations"]:
        gold.setdefault(a["image_id"], set()).add(cat_name[a["category_id"]])
    for c in caps["annotations"]:
        gold.setdefault(c["image_id"], set()).update(
            extract_coco_objects(c["caption"]))
    files = {i["id"]: i["file_name"] for i in inst["images"]}
    ids = sorted(gold if keep is None else (set(gold) & keep))
    random.Random(seed).shuffle(ids)
    out = []
    for i in ids[:n]:
        out.append({"image_id": i,
                    "file_name": files[i],
                    "gold_objects": gold[i]})
    return out


def chair_scores(captions: List[str], golds: List[Set[str]]) -> Dict[str, float]:
    n_cap_h, n_obj, n_obj_h = 0, 0, 0
    for cap, gold in zip(captions, golds):
        objs = extract_coco_objects(cap)
        halluc = {o for o in objs if o not in gold}
        n_cap_h += bool(halluc)
        n_obj += len(objs)
        n_obj_h += len(halluc)
    n = max(len(captions), 1)
    return {"chair_s": n_cap_h / n, "chair_i": n_obj_h / max(n_obj, 1),
            "objects_per_caption": n_obj / n, "n": len(captions)}
