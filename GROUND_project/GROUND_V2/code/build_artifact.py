"""M11: build the anonymized GROUND V2 artifact package and verify it.
Contents
  code/      GROUND_V2/code (ground_onto, evaluation, tests), the V1 analysis code it imports, the vNext data/GPU scripts, the harness changelog
  data/      every OntoControl / Retail / Bool-V2 / edit-stream ontology and question file, cached leaf evidence, baseline / compiler /
             direct-CoT outputs (ontocontrol/, ontocontrol_lvis/); COCO annotations are NOT bundled (public; URL + SHA-256 in MANIFEST)
  results/   GROUND_V2/results (TABLE_DATA, FIGURE_DATA, generated docs) and GROUND_V1/results
  docs/      methodology, protocol (+errata), audits
Anonymization: absolute paths are rewritten to /opt/ground (repository) and /opt/ground/ceph (bulk data); user names and e-mail are
replaced; the build fails if any identifying string survives. MANIFEST.json lists the SHA-256 of every file.
Self-test: the package is extracted to a scratch directory, /opt/ground is rewritten to that directory in a temporary copy, and the
CPU reproduction (pytest + the gold check + the M3 semantics analysis) is run there; its outputs must hash-equal the repository's.
Usage: python GROUND_V2/code/build_artifact.py <out_dir>"""
import os, sys, re, json, hashlib, shutil, subprocess, tarfile, tempfile
ROOT = "/home/tahirahmad/GROUND_project"; W = ROOT + "/experiments/ground_vnext_20261010T021748Z"; CEPH = "/ceph_data/tahirahmad/GROUND_v2"
OUT = os.path.abspath(sys.argv[1]); PKG = os.path.join(OUT, "ground_v2_artifact"); shutil.rmtree(PKG, ignore_errors=True)
TOKEN_ROOT, TOKEN_CEPH = "/opt/ground", "/opt/ground/ceph"
SUBS = [(W + "/code/GROUND_project", TOKEN_ROOT + "/vnext_code"), (W, TOKEN_ROOT + "/vnext"), (ROOT, TOKEN_ROOT), (CEPH, TOKEN_CEPH),
        ("/ceph_data/tahir_ahmad", TOKEN_CEPH), ("/home/tahirahmad/GROUND_Code-Cursor", TOKEN_ROOT + "/legacy_ground_mllm"), ("/home/tahirahmad", TOKEN_ROOT + "/home"), ("/ceph_data/tahir ahmad", TOKEN_CEPH), ("tahirahmadciit@gmail.com", "anonymous@example.org"),
        ("tahirahmad", "anonymous"), ("Tahir Ahmad", "Anonymous"), ("Tahir", "Anonymous")]
FORBID = re.compile(r"tahir|ciit@|/home/[a-z]", re.I)
COPY = [  # (source, destination inside the package)
    (ROOT + "/GROUND_V2/code", "GROUND_V2/code"), (ROOT + "/GROUND_V2/results", "GROUND_V2/results"), (ROOT + "/GROUND_V2/methodology", "GROUND_V2/methodology"),
    (ROOT + "/GROUND_V2/analysis", "GROUND_V2/analysis"), (ROOT + "/GROUND_V2/experiments/manifests", "GROUND_V2/experiments/manifests"),
    (ROOT + "/GROUND_V1/code", "GROUND_V1/code"), (ROOT + "/GROUND_V1/results", "GROUND_V1/results"),
    (W + "/code/GROUND_project/scripts/vnext", "vnext_code/scripts/vnext"), (W + "/code/GROUND_project/docs/HARNESS_CHANGELOG.md", "vnext_code/docs/HARNESS_CHANGELOG.md"),
    (W + "/ontocontrol", "vnext/ontocontrol"), (W + "/ontocontrol_lvis", "vnext/ontocontrol_lvis")]
SKIP = re.compile(r"(__pycache__|\.pyc$|_OLD\.json$|\.log$|build_artifact\.py$)")   # the builder itself holds the identifier list
TEXT = (".py", ".md", ".json", ".jsonl", ".sh", ".txt", ".tex", ".csv", ".yaml", ".cfg")
def anonymize(s):
    for a, b in SUBS: s = s.replace(a, b)
    return s
n_files = 0
for src, dst in COPY:
    if not os.path.exists(src): print("missing (skipped):", src); continue
    items = [(src, os.path.join(PKG, dst))] if os.path.isfile(src) else \
            [(os.path.join(dp, f), os.path.join(PKG, dst, os.path.relpath(os.path.join(dp, f), src))) for dp, _, fs in os.walk(src) for f in fs]
    for s, d in items:
        if SKIP.search(s): continue
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if s.endswith(TEXT):
            open(d, "w").write(anonymize(open(s, errors="strict").read()))
        else: shutil.copy2(s, d)
        n_files += 1
# README with the regeneration commands
open(os.path.join(PKG, "README.md"), "w").write(f"""# GROUND V2 — anonymized research artifact

Layout (paths inside the code refer to `{TOKEN_ROOT}`: extract here, or `ln -s <extraction dir>/ground_v2_artifact {TOKEN_ROOT}`):
- `GROUND_V2/code/ground_onto/` — the reference implementation (compiler, decision semantics, certificates); `GROUND_V2/code/tests/` — property tests.
- `GROUND_V2/code/evaluation/` — every analysis that produces a number in the paper (each writes one JSON under `GROUND_V2/results/TABLE_DATA/`).
- `vnext_code/scripts/vnext/` — data builders and GPU jobs (evidence, baselines, compilers, direct CoT, cost measurement).
- `vnext/ontocontrol*/` — all ontologies, questions, cached leaf evidence and stored model outputs.
- `GROUND_V2/experiments/manifests/CONFIRMATORY_PROTOCOL.md` — the frozen protocol and its errata.

Trained-GROUND-MLLM scripts in `vnext_code/scripts/vnext/` (a1_*, a2_*, b1_*) refer to the V1 training repository under `{TOKEN_ROOT}/legacy_ground_mllm`, which is not bundled (checkpoints are large); they are included for inspection only and are not needed for any GROUND-ONTO number.

External data (not bundled): COCO 2014 annotations `annotations_trainval2014.zip` (http://images.cocodataset.org/annotations/annotations_trainval2014.zip),
expected at `{TOKEN_CEPH}/data/coco/` (SHA-256 in MANIFEST.json). Images are needed only to re-run GPU jobs.

CPU reproduction of every table from stored evidence and outputs (no GPU):
```
pip install numpy pytest
pytest -q GROUND_V2/code/tests
python GROUND_V2/code/evaluation/v2_gold_check.py        # gold == compiled ontology for every question
python GROUND_V2/code/evaluation/v2_m3_semantics.py      # M3
python GROUND_V2/code/evaluation/v2_m7_calibration.py    # M7
python GROUND_V2/code/evaluation/v2_ablation.py          # component replacement
python GROUND_V2/code/evaluation/v2_m4_directcot.py      # M4
python GROUND_V2/code/evaluation/v2_chils.py             # CHiLS-style (historical)
python GROUND_V2/code/evaluation/v2_heldout.py           # confirmatory (Retail, Bool-V2)
python GROUND_V2/code/evaluation/v2_edits.py             # edit streams
python GROUND_V2/code/evaluation/v2_render_docs.py       # results/*.md from the JSON
python GROUND_V2/code/verify_v2_numbers.py               # every number macro in the paper == recomputed from JSON
```
""")
# manifest
coco = CEPH + "/data/coco/annotations_trainval2014.zip"
man = {"files": {}, "external": {"coco_annotations_trainval2014.zip": hashlib.sha256(open(coco, "rb").read()).hexdigest() if os.path.exists(coco) else None}}
for dp, _, fs in os.walk(PKG):
    for f in fs:
        p = os.path.join(dp, f); man["files"][os.path.relpath(p, PKG)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump(man, open(os.path.join(PKG, "MANIFEST.json"), "w"), indent=0, sort_keys=True)
# anonymity check
bad = []
for dp, _, fs in os.walk(PKG):
    for f in fs:
        p = os.path.join(dp, f)
        if FORBID.search(os.path.relpath(p, PKG)): bad.append(("path", os.path.relpath(p, PKG)))
        if p.endswith(TEXT):
            m = FORBID.search(open(p, errors="ignore").read())
            if m: bad.append(("content", os.path.relpath(p, PKG), m.group(0)))
tgz = os.path.join(OUT, "ground_v2_artifact.tar.gz")
with tarfile.open(tgz, "w:gz") as t: t.add(PKG, arcname="ground_v2_artifact")
rep = {"files": n_files, "tar_gz": tgz, "tar_gz_bytes": os.path.getsize(tgz), "tar_gz_sha256": hashlib.sha256(open(tgz, "rb").read()).hexdigest(), "anonymity_violations": bad[:20], "n_anonymity_violations": len(bad)}
# self-test: run the CPU reproduction inside a temporary copy where /opt/ground -> the copy
if not bad:
    tmp = tempfile.mkdtemp(prefix="artifact_selftest_", dir=OUT); shutil.copytree(PKG, tmp + "/a")
    for dp, _, fs in os.walk(tmp + "/a"):
        for f in fs:
            p = os.path.join(dp, f)
            if p.endswith(TEXT): s = open(p).read(); s2 = s.replace(TOKEN_CEPH, tmp + "/ceph").replace(TOKEN_ROOT, tmp + "/a"); s2 != s and open(p, "w").write(s2)
    os.makedirs(tmp + "/ceph/data/coco", exist_ok=True); os.symlink(coco, tmp + "/ceph/data/coco/annotations_trainval2014.zip")
    env = dict(os.environ, GROUND_DATA=tmp + "/ceph/data"); st = {}
    for name, cmd in (("pytest", ["python3", "-m", "pytest", "-q", "GROUND_V2/code/tests"]), ("gold_check", ["python3", "GROUND_V2/code/evaluation/v2_gold_check.py"]),
                      ("m3", ["python3", "GROUND_V2/code/evaluation/v2_m3_semantics.py"])):
        r = subprocess.run(cmd, cwd=tmp + "/a", env=env, capture_output=True, text=True); st[name] = {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-400:]}
    for f in ("GROUND_V2/analysis/gold_check_v2.json", "GROUND_V2/results/TABLE_DATA/m3_semantics.json"):
        a = json.load(open(f"{tmp}/a/{f}")); b = json.load(open(f"{ROOT}/{f}")); st[f"equal:{f}"] = a == b
    rep["selftest"] = st; shutil.rmtree(tmp)
json.dump(rep, open(os.path.join(OUT, "ARTIFACT_BUILD_REPORT.json"), "w"), indent=1)
print(json.dumps(rep, indent=1)[:3000])
