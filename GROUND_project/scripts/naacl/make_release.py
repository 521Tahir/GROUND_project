"""Anonymised LOCAL release package (not uploaded anywhere): code at the worktree HEAD (git archive of GROUND_project),
configs, ontology/split MANIFESTS (hashes, not data), checker code, tables, theory, reproduction scripts.
User-specific absolute paths and the author's user name are replaced by placeholders."""
import os, subprocess, tarfile, io, re, json, time, shutil
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); CODE = Path(os.environ["GROUND_ROOT"]); out = RUN_ROOT / "release"; out.mkdir(exist_ok=True)
stage = out / "ground_release"; shutil.rmtree(stage, ignore_errors=True); stage.mkdir()
sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True).stdout.strip()
arch = subprocess.run(["git", "archive", "--format=tar", "HEAD", "."], cwd=CODE, capture_output=True).stdout
SKIP = re.compile(r"(^|/)(chair_audit|outputs|paper_figures|legacy_src|reports|files|tools|GROUND_V1\.pdf|.*\.docx|.*\.pdf|Suggestion.*\.txt|Reviwer.*\.txt|GROUND_Claude_Code_Complete_Revision_Prompt\.txt)(/|$)")
ANON = [(re.compile(r"/home/tahirahmad"), "/home/<USER>"), (re.compile(r"/ceph_data/tahirahmad"), "/ceph_data/<USER>"), (re.compile(r"tahirahmad"), "<USER>"), (re.compile(r"Tahir Ahmad|Tahir|tahir\.ahmad@[\w.]+"), "<AUTHOR>"), (re.compile(r"ycyoon@[\w.]+|Yeo-Chan Yoon"), "<AUTHOR>")]
n = 0
with tarfile.open(fileobj=io.BytesIO(arch)) as tf:
    for m in tf.getmembers():
        if not m.isfile() or SKIP.search(m.name): continue
        data = tf.extractfile(m).read()
        if m.name.endswith((".py", ".md", ".sh", ".yaml", ".yml", ".txt", ".json", ".toml", ".cfg")):
            try:
                s = data.decode("utf-8")
                for rx, rep in ANON: s = rx.sub(rep, s)
                data = s.encode("utf-8")
            except UnicodeDecodeError: pass
        p = stage / m.name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data); n += 1
for d in ("tables", "theory", "audit", "inputs"):
    if (RUN_ROOT / d).exists(): shutil.copytree(RUN_ROOT / d, stage / "revision" / d, dirs_exist_ok=True)
for f in ("REPRODUCE.md", "MASTER_RESULTS.md", "ISSUE_STATUS.csv", "EXPERIMENT_PLAN.csv"):
    if (RUN_ROOT / f).exists(): shutil.copy(RUN_ROOT / f, stage / "revision" / f)
for p in (stage / "revision").rglob("*"):
    if p.is_file() and p.suffix in (".md", ".csv", ".json", ".txt", ".tex", ".py"):
        try:
            s = p.read_text()
            for rx, rep in ANON: s = rx.sub(rep, s)
            p.write_text(s)
        except UnicodeDecodeError: pass
(stage / "RELEASE_README.md").write_text(f"""# GROUND — anonymised reviewable package (local, not published)
Code at worktree commit {sha} (branch naacl-revision). Datasets and checkpoints are NOT included (licenses/size);
their identities and hashes are in revision/inputs/input_manifest.json and revision/audit/protocol_lock.json.
Benchmarks: POPE (lmms-lab/POPE), COCO val2014 captions (CHAIR), AMBER, MMHal-Bench, GQA testdev-balanced, A-OKVQA, OK-VQA,
ScienceQA-IMG, MMMU, MuSLR — obtain from their original distributions under their licenses.
Ontology sources: WordNet 3.0 (nltk), Visual Genome v1.4 objects/attributes/relationships, ConceptNet 5.7 assertions.
Rebuild the T-Box: python -m ground.ontology.build --out <dir> --src-dir <sources> --n-concepts 30000 --theta-dj 0.02 --seed 0
Tables/figures: see revision/REPRODUCE.md. Human annotation: none returned (HUMAN_REVIEW_REQUIRED).
Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.
""")
tgz = out / "ground_release.tar.gz"
with tarfile.open(tgz, "w:gz") as t: t.add(stage, arcname="ground_release")
print(f"release: {n} code files; {tgz} ({tgz.stat().st_size/1e6:.1f} MB)")
