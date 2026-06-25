from __future__ import annotations

from ground.metrics import exact_match, pope_metrics, relaxed_vqa_match


def test_answer_matching() -> None:
    assert exact_match("The cat!", "cat") == 1.0
    assert relaxed_vqa_match("a red apple", "apple") == 1.0


def test_pope_metrics() -> None:
    m = pope_metrics(["yes", "no"], ["yes", "yes"])
    assert 0.0 <= m["f1"] <= 1.0
