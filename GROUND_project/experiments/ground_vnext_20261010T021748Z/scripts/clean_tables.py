"""paper_tables_final/: camera copies of paper_tables/*.tex with internal run identifiers removed from row labels (values untouched)."""
import glob, os, re
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; OUT = W + "/paper_tables_final"; os.makedirs(OUT, exist_ok=True)
REPL = [(r"GROUND released v4\.2\.7", "GROUND"), (r"GROUND deployed v4\.2\.7 config A \(binary path\)", "GROUND (short answers)"),
        (r"GROUND v4\.2\.7 config A \(binary path\)", "GROUND (short answers)"), (r"GROUND v4\.2\.7 config B \(captions, S-CRD\)", "GROUND (captions)"),
        (r"GROUND-TL \(task-LoRA, RTCONFIRM\)", "GROUND-TL (task LoRA)"), (r"GROUND-X v2\.3 legacy runtime", "GROUND, earlier runtime"),
        (r"GROUND-X v2\.3 legacy conflict", "GROUND, earlier runtime"), (r"GROUND-X v2\.3 deployed v4\.2\.7 config B", "GROUND (captions)"),
        (r"GROUND deployed v4\.2\.7", "GROUND"), (r"GROUND v4\.2\.7", "GROUND"), (r"\s*\((?:A=gx23s, B=gx23c8|ground\\_[a-z0-9\\_]+|ground_[a-z0-9_]+)\)", ""),
        (r",?\s*v4\.2\.5 inference-only", ", inference-only (earlier runtime)"), (r",?\s*v4\.2\.5 claim path", ", earlier runtime"), (r"\(v4\.2\.5,\s*", "("), (r",?\s*v4\.2\.5", ", earlier runtime"),
        (r",?\s*v4\.2\.7", ""), (r"\s*\(E\d+[a-z]?(;[^)]*)?\)", ""), (r"\(E2;\s*", "("), (r"GROUND medical variant `ground\\?_med\\?_x` \(E23\)", "GROUND (medical T-Box)"),
        (r"GROUND \(medical T-Box, locked ground\\_med\\_x\)", "GROUND (medical T-Box)"), (r"\(deployed checkpoints, seeds 0-2, earlier runtime\)", "(seeds 0-2)"),
        (r"\s+\(\)", ""), (r"\(\s*,\s*", "(")]
IDS = [("ground\\_gx23s\\_nofusion", "GROUND w/o claim fusion"), ("ground\\_gx23s\\_notbox", "GROUND w/o T-Box reasoning"), ("ground\\_gx23\\_notbox", "GROUND w/o T-Box (earlier runtime)"),
       ("ground\\_e35\\_lora\\_only", "LoRA-only control"), ("ground\\_e35\\_writeback\\_v427", "generic write-back"), ("ground\\_e35\\_writeback", "generic write-back (earlier runtime)"),
       ("ground\\_gx23c8", "GROUND (captions)"), ("ground\\_gx23s", "GROUND"), ("ground\\_gx23", "GROUND (earlier runtime)"), ("qwen2\\_5\\_vl\\_7b", "backbone"),
       ("posthoc\\_verifier", "post-hoc verifier"), ("kg\\_rag", "KG/Ontology-RAG"), ("mrmkg", "MR-MKG"), ("opera", "OPERA"), ("vcd", "VCD"), ("spin", "SPIN"), ("vti", "VTI"), ("aod", "ASD/AOD"),
       ("GROUND v4.2.7", "GROUND"), (" (GROUND (earlier runtime))", ""), ("deployed config B, ", ""), ("(GROUND (captions))", "(captions)"), ("f1\\_random", "F1 random"), ("f1\\_popular", "F1 popular"), ("f1\\_adversarial", "F1 adversarial")]
for p in glob.glob(W + "/paper_tables/*.tex"):
    out = []
    for line in open(p):
        if line.strip().endswith("\\\\") and not line.lstrip().startswith("%") and " & " in line:
            lab, rest = line.split(" & ", 1)
            for a, b in REPL: lab = re.sub(a, b, lab)
            line = lab + " & " + rest
        if not line.lstrip().startswith("%"):
            for a, b in IDS: line = line.replace(a, b)
        out.append(line)
    open(OUT + "/" + os.path.basename(p), "w").write("".join(out))
left = [p for p in glob.glob(OUT + "/*.tex") if re.search(r"gx23|v4\.2|RTCONFIRM|ground\\_", "".join(l for l in open(p) if not l.lstrip().startswith("%")))]
print("cleaned", len(glob.glob(OUT + "/*.tex")), "tables; remaining identifiers in:", [os.path.basename(x) for x in left])
