"""Parser tests for the frozen harness (rule R3): these encode the MMMU/MC
parsing contract that the v1 harness violated (sub-chance LLaVA scores)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground.eval import answers as A

OPTS = ["a red car", "a blue truck", "a green bus", "a yellow bike"]


class TestMC:
    def test_bare_letter(self):
        assert A.parse_mc("B", OPTS) == 1
        assert A.parse_mc(" (C) ", OPTS) == 2
        assert A.parse_mc("d.", OPTS) == 3

    def test_letter_with_text(self):
        assert A.parse_mc("B. a blue truck", OPTS) == 1
        assert A.parse_mc("The answer is C", OPTS) == 2
        assert A.parse_mc("Answer: A", OPTS) == 0
        assert A.parse_mc("Option D is correct because...", OPTS) == 3

    def test_option_text(self):
        assert A.parse_mc("a blue truck", OPTS) == 1
        assert A.parse_mc("A Blue Truck.", OPTS) == 1
        assert A.parse_mc("I think it shows a green bus here", OPTS) == 2

    def test_ambiguous_returns_none(self):
        assert A.parse_mc("a red car or a blue truck", OPTS) is None
        assert A.parse_mc("", OPTS) is None
        assert A.parse_mc("no idea", OPTS) is None

    def test_letter_not_confused_with_article(self):
        # "A" as an article inside text must not force option A
        assert A.parse_mc("It is a blue truck", OPTS) == 1

    def test_extended_letters(self):
        opts10 = [f"opt{i}" for i in range(10)]
        assert A.parse_mc("J", opts10) == 9

    def test_chance_floor_regression(self):
        """The v1 failure mode: verbose answers must not systematically
        parse to None. A verbose-but-clear style parses correctly."""
        styles = [f"The correct answer is {L}." for L in "ABCD"]
        got = [A.parse_mc(s, OPTS) for s in styles]
        assert got == [0, 1, 2, 3]


class TestYesNo:
    def test_basic(self):
        assert A.parse_yes_no("Yes") is True
        assert A.parse_yes_no("no.") is False
        assert A.parse_yes_no("Yes, there is a dog") is True
        assert A.parse_yes_no("No, I don't see one") is False

    def test_ambiguous(self):
        assert A.parse_yes_no("maybe") is None
        assert A.parse_yes_no("") is None


class TestOpen:
    def test_gqa_exact(self):
        assert A.score_exact("The dog", "dog") == 1.0
        assert A.score_exact("a large dog", "dog") == 0.0   # strict EM
        assert A.score_exact("Two", "2") == 1.0

    def test_vqa_soft(self):
        golds = ["dog"] * 5 + ["puppy"] * 5
        assert A.score_vqa_soft("dog", golds) == 1.0
        assert A.score_vqa_soft("cat", golds) == 0.0
        assert A.score_vqa_soft("puppy", golds[:1] + ["puppy"] * 2 + ["x"] * 7) \
            == 2 / 3

    def test_relaxed_muslr(self):
        assert A.score_open_relaxed("True.", "True") == 1.0
        assert A.score_open_relaxed("The argument is false", "False") == 1.0
