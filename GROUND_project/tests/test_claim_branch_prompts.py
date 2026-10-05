"""G08 — the existence-claim branch must be inert on open-ended prompts: the claim parser only fires on bare yes/no
existence questions, never on the caption prompt or other open-ended instructions."""
import pytest
from ground.modules.scrd import ClaimParser
from ground.eval.captions import PROMPT as CAP_PROMPT


class _Matcher:
    def __init__(self, names): self.names = names
    def find(self, words):
        return [(i, i + 1, self.names.index(w)) for i, w in enumerate(words) if w in self.names]

CONCEPTS = ["dog", "cat", "car", "person", "tree", "chair", "stop sign", "image", "picture"]


@pytest.fixture
def parser():
    return ClaimParser(_Matcher(CONCEPTS), CONCEPTS, stoplist=set())


@pytest.mark.parametrize("prompt", [CAP_PROMPT, "Please describe this image in detail.", "Describe the image.", "What is in this picture?",
                                    "Write a caption for the image.", "What objects are on the street?", "How many dogs are there?"])
def test_open_ended_prompts_do_not_trigger_the_claim_branch(parser, prompt):
    assert not (parser.is_yesno(prompt) and parser.concepts(prompt))


@pytest.mark.parametrize("prompt", ["Is there a dog in the image?", "Is there a chair in the image?", "Does the image contain a car?"])
def test_bare_existence_questions_trigger_the_claim_branch(parser, prompt):
    assert parser.is_yesno(prompt) and parser.concepts(prompt)
