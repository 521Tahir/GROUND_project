"""AMBER + MMHal adapter tests (pure functions; no GPU, no downloads)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ground.eval.mmhal import parse_rating, TEMPLATE  # noqa: E402


def test_parse_rating_official_semantics():
    # unique rating found
    assert parse_rating("Some analysis.\nRating: 5, very informative") == 5
    assert parse_rating("rating: 0, not informative") == 0
    # absent → 0 (official fallback)
    assert parse_rating("no rating given at all") == 0
    # ambiguous (two distinct ratings mentioned) → 0
    assert parse_rating("Rating: 6 ... but maybe rating: 2") == 0
    # case-insensitive
    assert parse_rating("RATING: 4, somewhat informative") == 4


def test_mmhal_template_slots():
    filled = TEMPLATE.format("Cat, Dog", "What is shown?",
                             "A cat.", "A cat sits.")
    assert "### Image Contents\nCat, Dog" in filled
    assert "### LMM Response to Evaluate\nA cat sits." in filled
    # the 7-level scale must be intact (frozen template)
    for s in range(7):
        assert f"Rating: {s}," in TEMPLATE


def test_amber_scorer_output_parse():
    # official inference.py prints sections + "Name:\t value" lines;
    # replicate the regex path without running spaCy
    from ground.eval.amber import official_score
    import re
    sample = ("Generative Task:\nCHAIR:\t\t 7.8\nCover:\t\t 51.0\n"
              "Hal:\t\t 36.4\nCog:\t\t 4.2 \n\n"
              "Descriminative Task:\nAccuracy:\t 71.7\nPrecision:\t 93.3\n"
              "Recall:\t\t 63.4\nF1:\t\t 75.5 \n")
    # parse logic mirrored from official_score (subprocess part not invoked)
    metrics, section = {}, ""
    for line in sample.splitlines():
        line = line.strip()
        if line.endswith(":") and "\t" not in line:
            section = line[:-1].lower().replace(" ", "_")
            continue
        m = re.match(r"([A-Za-z1]+):\s+([\d.]+)", line)
        if m:
            key = m.group(1).lower()
            metrics[f"{section}_{key}" if section else key] = float(m.group(2))
    assert metrics["generative_task_chair"] == 7.8
    assert metrics["generative_task_cog"] == 4.2
    assert metrics["descriminative_task_f1"] == 75.5
    assert official_score is not None


def test_amber_discriminative_normalization():
    from ground.eval import answers as A
    # scorer string-matches exactly 'Yes'/'No'; our mapping must hit those
    for raw, want in [("Yes, there is.", True), ("no", False),
                      ("No, the image shows a cat.", False)]:
        assert A.parse_yes_no(raw) is want


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
