"""Two policy ontologies written for this study in natural language, each with a formal version in the supported fragment.
Vocabulary: the 80 COCO classes. Written following public workplace-safety and retail-inventory practice (OSHA/ANSI-style hazard
categories; resale/returns exclusions). They are NOT end-user-authored: the natural-language and formal versions were produced together
for this benchmark and must be reviewed by a second (human) author before being described as human-checked (see V4_PROGRESS.md).

Each object category: (natural-language definition, formal rules, open?). Open categories carry an external name "other kinds of <X> not
listed". Each scene rule: (natural-language rule, formal formula over categories/leaves)."""

SAFETY_OBJECTS = {
    "sharp tools": ("Sharp tools are knives and scissors.", ["knife", "scissors"], False),
    "ignition sources": ("Ignition sources include ovens, microwaves and toasters, and also other heat-producing appliances that are not listed here.",
                         ["oven", "microwave", "toaster"], True),
    "powered vehicles": ("Powered vehicles include cars, trucks, buses, motorcycles and trains, and also other powered vehicles that are not listed here.",
                         ["car", "truck", "bus", "motorcycle", "train"], True),
    "animals": ("Animals are dogs, cats, birds, horses, sheep, cows, elephants, bears, zebras and giraffes.",
                ["dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"], False),
    "food": ("Food includes bananas, apples, sandwiches, oranges, broccoli, carrots, hot dogs, pizza, donuts and cakes, and also other food that is not listed here.",
             ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"], True),
    "tripping hazards": ("Tripping hazards include backpacks, handbags, suitcases and balls, and also other loose objects on the floor that are not listed here.",
                         ["backpack", "handbag", "suitcase", "sports ball"], True),
    "electrical devices": ("Electrical devices include televisions, laptops, mobile phones, keyboards, remotes, computer mice and hair driers, and also other electrical devices that are not listed here.",
                           ["tv", "laptop", "cell phone", "keyboard", "remote", "mouse", "hair drier"], True),
    "water fixtures": ("Water fixtures are sinks and toilets.", ["sink", "toilet"], False),
    "seating": ("Seating is chairs, couches and benches.", ["chair", "couch", "bench"], False),
    "people": ("People means persons.", ["person"], False),
    "glassware": ("Glassware is wine glasses and bottles.", ["wine glass", "bottle"], False),
    "sports equipment": ("Sports equipment includes skis, snowboards, surfboards, skateboards, tennis rackets, baseball bats and baseball gloves, and also other sports equipment that is not listed here.",
                         ["skis", "snowboard", "surfboard", "skateboard", "tennis racket", "baseball bat", "baseball glove"], True),
}
H = lambda x: {"has": x}; N = lambda f: {"not": f}; A = lambda *a: {"and": list(a)}; O = lambda *a: {"or": list(a)}
SAFETY_RULES = {
    "food hygiene violation": ("A scene is a food hygiene violation if it contains food and an animal.", A(H("food"), H("animals"))),
    "unattended cooking": ("A scene shows unattended cooking if it contains an ignition source and no person.", A(H("ignition sources"), N(H("people")))),
    "unattended sharp tools": ("Sharp tools are left unattended if a sharp tool is visible and no person is present.", A(H("sharp tools"), N(H("people")))),
    "electrical hazard near water": ("There is an electrical hazard near water if an electrical device and a water fixture are both present.", A(H("electrical devices"), H("water fixtures"))),
    "pedestrian vehicle conflict": ("There is a pedestrian-vehicle conflict if a person and a powered vehicle are both present.", A(H("people"), H("powered vehicles"))),
    "clear walkway": ("A walkway is clear if it contains no tripping hazard.", N(H("tripping hazards"))),
    "safe dining area": ("A dining area is safe if it contains seating and food and contains no sharp tool.", A(H("seating"), H("food"), N(H("sharp tools")))),
    "animal in kitchen": ("An animal is in a kitchen area if an animal is present together with an ignition source or a water fixture.", A(H("animals"), O(H("ignition sources"), H("water fixtures")))),
    "glass near sports": ("Glassware is at risk if glassware and sports equipment are both present.", A(H("glassware"), H("sports equipment"))),
    "supervised sports": ("A sports scene is supervised if sports equipment is present and a person is present.", A(H("sports equipment"), H("people"))),
    "unsupervised sports equipment": ("Sports equipment is unsupervised if sports equipment is present and no person is present.", A(H("sports equipment"), N(H("people")))),
    "food near electronics": ("Food is near electronics if food and an electrical device are both present.", A(H("food"), H("electrical devices"))),
    "vehicle area without pedestrians": ("A vehicle area is free of pedestrians if a powered vehicle is present and no person is present.", A(H("powered vehicles"), N(H("people")))),
    "kitchen hazard": ("A kitchen hazard is present if an ignition source is present together with a sharp tool or glassware.", A(H("ignition sources"), O(H("sharp tools"), H("glassware")))),
    "pet-free food area": ("A food area is pet-free if food is present and no animal is present.", A(H("food"), N(H("animals")))),
    "cluttered seating area": ("A seating area is cluttered if seating and a tripping hazard are both present.", A(H("seating"), H("tripping hazards"))),
    "bathroom electrical risk": ("There is a bathroom electrical risk if a toilet is present and an electrical device is present.", A(H("toilet"), H("electrical devices"))),
    "livestock near road": ("Livestock is near a road if a horse, a cow or a sheep is present together with a powered vehicle.", A(O(H("horse"), H("cow"), H("sheep")), H("powered vehicles"))),
    "empty kitchen": ("A kitchen is empty if a water fixture or an ignition source is present and no person and no animal is present.", A(O(H("water fixtures"), H("ignition sources")), N(H("people")), N(H("animals")))),
    "hazard-free room": ("A room is hazard-free if it contains no sharp tool, no ignition source and no tripping hazard.", A(N(H("sharp tools")), N(H("ignition sources")), N(H("tripping hazards")))),
    "unsafe workspace": ("A workspace is unsafe if it contains a sharp tool or an ignition source, unless a person is present.", A(O(H("sharp tools"), H("ignition sources")), N(H("people")))),
    "food storage breach": ("Food storage is breached if food is present together with a toilet or a tripping hazard.", A(H("food"), O(H("toilet"), H("tripping hazards")))),
    "wildlife encounter": ("There is a wildlife encounter if an elephant, a bear, a zebra or a giraffe is present together with a person.", A(O(H("elephant"), H("bear"), H("zebra"), H("giraffe")), H("people"))),
    "electronics without seating": ("Electronics are set up without seating if an electrical device is present and no seating is present.", A(H("electrical devices"), N(H("seating")))),
    "safe play area": ("A play area is safe if sports equipment is present and there is no powered vehicle and no sharp tool.", A(H("sports equipment"), N(H("powered vehicles")), N(H("sharp tools")))),
    "mixed hazard": ("A mixed hazard exists if there is an animal and either a powered vehicle or an ignition source, but no person.", A(H("animals"), O(H("powered vehicles"), H("ignition sources")), N(H("people")))),
}

INVENTORY_OBJECTS = {
    "resale furniture": ("Resale furniture covers chairs, couches, beds, dining tables and benches, except benches, which are not resold.",
                         {"of": ["chair", "couch", "bed", "dining table", "bench"], "remove": ["bench"]}, False),
    "small electronics": ("Small electronics include mobile phones, remotes, computer mice and keyboards, and also other small electronics that are not listed here; laptops are not small electronics.",
                          {"of": ["cell phone", "remote", "mouse", "keyboard", "laptop"], "remove": ["laptop"]}, True),
    "resale kitchenware": ("Resale kitchenware covers bowls, cups, forks, spoons, wine glasses and bottles, and also vases; knives are never resold.",
                           {"of": ["bowl", "cup", "fork", "spoon", "wine glass", "bottle", "knife"], "remove": ["knife"], "add": ["vase"]}, False),
    "sporting goods": ("Sporting goods include balls, baseball bats, baseball gloves, tennis rackets, skateboards, surfboards, skis, snowboards, frisbees and kites, and also other sporting goods that are not listed here.",
                       {"of": ["sports ball", "baseball bat", "baseball glove", "tennis racket", "skateboard", "surfboard", "skis", "snowboard", "frisbee", "kite"]}, True),
    "luggage": ("Luggage is backpacks, handbags and suitcases.", {"of": ["backpack", "handbag", "suitcase"]}, False),
    "perishables": ("Perishables include bananas, apples, sandwiches, oranges, broccoli, carrots, hot dogs, pizza, donuts and cakes, and also other perishable goods that are not listed here.",
                    {"of": ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"]}, True),
    "large appliances": ("Large appliances are ovens, refrigerators and sinks; microwaves and toasters are not large appliances.", {"of": ["oven", "refrigerator", "sink"]}, False),
    "home decor": ("Home decor includes clocks, vases and potted plants, and also other decor that is not listed here.", {"of": ["clock", "vase", "potted plant"]}, True),
}
INVENTORY_RULES = {
    "mixed lot needing inspection": ("A lot needs inspection if it contains resale kitchenware and small electronics.", A(H("resale kitchenware"), H("small electronics"))),
    "furniture-only lot": ("A lot is furniture-only if it contains resale furniture and no small electronics and no perishables.", A(H("resale furniture"), N(H("small electronics")), N(H("perishables")))),
    "perishables with luggage": ("Perishables are packed with luggage if perishables and luggage are both present.", A(H("perishables"), H("luggage"))),
    "sports bundle": ("A lot is a sports bundle if it contains sporting goods and luggage.", A(H("sporting goods"), H("luggage"))),
    "decor or kitchen lot": ("A lot is a decor or kitchen lot if it contains home decor or resale kitchenware, and no large appliance.", A(O(H("home decor"), H("resale kitchenware")), N(H("large appliances")))),
    "electronics without accessories": ("A lot has electronics without bags if small electronics are present and no luggage is present.", A(H("small electronics"), N(H("luggage")))),
    "appliance lot": ("A lot is an appliance lot if it contains a large appliance and no perishables.", A(H("large appliances"), N(H("perishables")))),
    "non-food lot": ("A lot is non-food if it contains no perishables.", N(H("perishables"))),
    "living room set": ("A lot is a living room set if it contains a couch and a television, or resale furniture and home decor.", O(A(H("couch"), H("tv")), A(H("resale furniture"), H("home decor")))),
    "kitchen starter set": ("A lot is a kitchen starter set if it contains resale kitchenware and either a large appliance or a dining table.", A(H("resale kitchenware"), O(H("large appliances"), H("dining table")))),
    "travel bundle": ("A lot is a travel bundle if it contains luggage and small electronics but no sporting goods.", A(H("luggage"), H("small electronics"), N(H("sporting goods")))),
    "clearance lot": ("A lot is a clearance lot if it contains home decor and no resale furniture.", A(H("home decor"), N(H("resale furniture")))),
}

def formal(objects, rules):
    """formal ontology in the V3 JSON format (object concepts with union/remove/add; scene concepts with formulas)."""
    out = {}
    for name, (nl, spec, is_open) in objects.items():
        spec = {"of": spec} if isinstance(spec, list) else spec
        of = list(spec["of"]) + ([f"other kinds of {name} not listed"] if is_open else [])
        r = [{"type": "union", "of": of}]
        if spec.get("remove"): r.append({"type": "remove", "of": spec["remove"]})
        if spec.get("add"): r.append({"type": "add", "of": spec["add"]})
        out[name] = {"family": "POLICY-OBJ", "nl": nl, "rules": r, "declared": "open" if is_open else "closed"}
    for name, (nl, f) in rules.items():
        out[name] = {"family": "POLICY-RULE", "nl": nl, "formula": f, "scene": True}
    return out
