import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
from cegtr.parse import parse_bool, parse_fragment, program_to_formula
from ground_onto.exact_sat import equivalent
V = ["dog", "hot dog", "cat", "teddy bear", "bear", "car"]

def test_parse_bool_longest_match_and_precedence():
    f = parse_bool("reasoning...\nANSWER: hot dog | bear & !cat", V)
    assert equivalent(f, {"or": [{"leaf": "hot dog"}, {"and": [{"leaf": "bear"}, {"not": {"leaf": "cat"}}]}]})
    assert parse_bool("ANSWER: (dog | car) & teddy bear", V) is not None
    assert parse_bool("ANSWER: dog | unicorn", V) is None
    assert parse_bool("ANSWER: (dog | car", V) is None
    assert equivalent(parse_bool("ANSWER: NOT dog AND car", V), {"and": [{"not": {"leaf": "dog"}}, {"leaf": "car"}]})

def test_parse_fragment():
    assert parse_fragment('ok ANSWER: {"count": "dish", "op": ">=", "k": 2}') == {"count": "dish", "op": ">=", "k": 2}
    assert parse_fragment('ANSWER: {"count": "dish", "op": ">", "k": 2}') is None
    assert parse_fragment('ANSWER: {"and": [{"has": "a"}, {"has_attr": "b", "attr": "red"}]}') is not None
    assert parse_fragment("ANSWER: nope") is None

def test_program_to_formula():
    src = "```python\ndef shows(exists):\n    if exists('dog'):\n        return not exists('cat')\n    return exists('car') and exists('hot dog')\n```"
    f = program_to_formula(src, V)
    ref = {"or": [{"and": [{"leaf": "dog"}, {"not": {"leaf": "cat"}}]}, {"and": [{"not": {"leaf": "dog"}}, {"leaf": "car"}, {"leaf": "hot dog"}]}]}
    assert equivalent(f, ref)
    assert program_to_formula("```python\nimport os\ndef shows(exists): return True\n```", V) is None
    assert program_to_formula("```python\ndef shows(exists): return exists('unicorn')\n```", V) is None
    assert program_to_formula("```python\ndef shows(exists):\n    return any(exists(x) for x in ['dog', 'bear'])\n```", V) is not None
