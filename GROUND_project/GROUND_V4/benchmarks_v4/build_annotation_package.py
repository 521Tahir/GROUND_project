"""C6.1 human-validation package: stratified sample of >= 600 PartialMix-H TEST questions (200 per formal gold state) and 300 Bool-V4 TEST
questions; a static HTML interface (one item per page: image, the definitions in plain English, buttons YES / NO / CANNOT BE DECIDED FROM
THE DEFINITIONS AND THE IMAGE, free-text reason; answers saved to the browser and exported as JSON); annotator instructions; a 50-item pilot.
The same items and instructions are used for the 3-family VLM panel (a labelled stand-in, never reported as human agreement).
Writes GROUND_V4/benchmarks_v4/annotation/{items.json, pilot.json, instructions.md, index.html}."""
import json, os, random, collections, sys, base64, zipfile, io
OV = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4"; OUT = "/home/tahirahmad/GROUND_project/GROUND_V4/benchmarks_v4/annotation"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext")
import v4_prompts as VP
def definitions(onto, names, k):
    """plain-English definitions: exactly the text every baseline sees (v4_prompts.definitions: the concept's formula rendering or NL text,
    and, recursively, every category it uses, including its removals and additions)."""
    disp = (names.get(k) or [k])[0] if isinstance(names.get(k), (list, tuple)) else (names.get(k) or k)
    _, d = VP.definitions(onto, {**names, k: [disp]}, k)
    return d, disp
def sample(bench, n_per, key):
    onto_all = json.load(open(f"{OV}/ontology_{bench}.json")); onto, names = onto_all["ontology"], onto_all["names"]
    qs = [json.loads(l) for l in open(f"{OV}/test_{bench}.jsonl")]; by = collections.defaultdict(list)
    for q in qs: by[key(q)].append(q)
    r = random.Random(f"v4annot|{bench}"); items = []
    for g in sorted(by):
        pool = by[g]; r.shuffle(pool)
        for q in pool[:n_per]:
            d, disp = definitions(onto, names, q["category"])
            items.append({"item_id": f"{bench}|{q['image_id']}|{q['category']}", "bench": bench, "image_id": q["image_id"], "file": q["file"], "zip": q["zip"],
                          "question": VP.question(onto, q["category"], disp),
                          "definitions": d, "formal_gold": key(q), "name_cond": q.get("name_cond")})
    return items
items = sample("partialmix_h", 200, lambda q: q["gold3"]) + sample("bool_v4", 150, lambda q: "YES" if q["gold"] else "NO")
random.Random("v4annot|order").shuffle(items)
json.dump(items, open(f"{OUT}/items.json", "w"), indent=1)
pilot = random.Random("v4annot|pilot").sample(items, 50); json.dump(pilot, open(f"{OUT}/pilot.json", "w"), indent=1)
open(f"{OUT}/instructions.md", "w").write("""# Annotation instructions (GROUND-V4 human validation)

You will see an image, one question, and the definitions that apply to this task. **Answer according to the definitions, not according to
what the words usually mean.** A name may be unfamiliar or even misleading; only the written definition counts.

Choose one answer:
- **YES** — the image, read with these definitions, clearly satisfies the definition.
- **NO** — the image, read with these definitions, clearly does not satisfy it.
- **CANNOT BE DECIDED FROM THE DEFINITIONS AND THE IMAGE** — some definition includes kinds of things that are "not listed", and whether
  the answer is YES or NO depends on whether such an unlisted thing is present, which the definitions do not let you check.

Treat each object type in the image as visible or not visible as best you can; if you are unsure whether an object is in the image, answer as
you think most likely, and say so in the reason box. Write a short reason for every answer. There is no time limit; items are independent.

Consent and data: annotation is voluntary; no personal data are collected; you may stop at any time. Your answers are stored only in your
browser until you press *Export*.
""")
html = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GROUND-V4 annotation</title>
<style>:root{--bg:#fff;--ink:#111;--muted:#555;--line:#ddd}body{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:980px;padding:16px}
img{max-width:100%;max-height:60vh;border:1px solid var(--line)}button{font-size:16px;margin:6px 6px 6px 0;padding:10px 14px}textarea{width:100%;min-height:60px}
.defs li{margin:4px 0}.muted{color:var(--muted)}</style></head><body>
<h1>GROUND-V4 annotation</h1><p class="muted">Item <span id="pos"></span> of <span id="tot"></span>. Read the definitions; answer by them.</p>
<div id="item"></div><textarea id="reason" placeholder="Reason (required)"></textarea><div>
<button onclick="ans('YES')">YES</button><button onclick="ans('NO')">NO</button><button onclick="ans('CANNOT_DECIDE')">CANNOT BE DECIDED FROM THE DEFINITIONS AND THE IMAGE</button></div>
<p><button onclick="prev()">Previous</button><button onclick="exportJSON()">Export answers (JSON)</button></p>
<script>
const ITEMS = __ITEMS__; let i = 0; let A = {}; try { A = JSON.parse(localStorage.getItem('v4ann') || '{}'); } catch (e) {}
function show(){ const it = ITEMS[i]; document.getElementById('pos').textContent = i + 1; document.getElementById('tot').textContent = ITEMS.length;
 document.getElementById('item').innerHTML = `<p><img src="images/${it.file}" alt="image"></p><h2>${it.question}</h2><ul class="defs">${it.definitions.map(d => `<li>${d}</li>`).join('')}</ul>`;
 document.getElementById('reason').value = (A[it.item_id] || {}).reason || ''; }
function ans(a){ const r = document.getElementById('reason').value.trim(); if(!r){ alert('Please write a short reason.'); return; }
 A[ITEMS[i].item_id] = {answer: a, reason: r, t: new Date().toISOString()}; try { localStorage.setItem('v4ann', JSON.stringify(A)); } catch (e) {} if (i < ITEMS.length - 1) { i++; show(); } }
function prev(){ if (i > 0) { i--; show(); } }
function exportJSON(){ const b = new Blob([JSON.stringify(A, null, 1)], {type: 'application/json'}); const u = URL.createObjectURL(b); const l = document.createElement('a'); l.href = u; l.download = 'annotations.json'; l.click(); }
show();
</script></body></html>"""
for nm, its in (("index.html", items), ("pilot.html", pilot)):
    open(f"{OUT}/{nm}", "w").write(html.replace("__ITEMS__", json.dumps([{k: v for k, v in it.items() if k not in ("formal_gold",)} for it in its])))
# images for the package (copied from the COCO zips; small)
os.makedirs(f"{OUT}/images", exist_ok=True); zs = {}
for it in items:
    zn = it["zip"]
    if zn not in zs: zs[zn] = zipfile.ZipFile(f"/ceph_data/tahirahmad/GROUND_v2/data/coco/{zn}.zip")
    p = f"{OUT}/images/{it['file']}"
    if not os.path.exists(p): open(p, "wb").write(zs[zn].read(f"{zn}/{it['file']}"))
print(len(items), "items;", collections.Counter(it["formal_gold"] for it in items), "pilot", len(pilot))
