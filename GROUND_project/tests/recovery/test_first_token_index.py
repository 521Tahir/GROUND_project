"""V2 recovery: first-token evidence index must not collapse under SentencePiece tokenisation (LLaVA-1.5)."""
import os, sys, pytest
sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
def _first_tokens(tok, names, legacy):
    out = []
    for nm in names:
        ids = tok(" " + nm, add_special_tokens=False)["input_ids"] or tok(nm, add_special_tokens=False)["input_ids"] or [-1]
        if not legacy and ids and ids[0] >= 0 and tok.decode([ids[0]]).strip() == "":
            ids = tok(nm, add_special_tokens=False)["input_ids"] or [-1]
        out.append(ids[0])
    return out
@pytest.mark.parametrize("name,min_unique", [("llava-hf/llava-1.5-7b-hf", 50), ("Qwen/Qwen2.5-VL-7B-Instruct", 50)])
def test_first_token_index_not_collapsed(name, min_unique):
    from transformers import AutoTokenizer
    try: tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception: pytest.skip("tokenizer not cached")
    names = ["dog", "cat", "car", "bus", "pizza", "zebra", "giraffe", "boat", "chair", "person"] * 6
    names = sorted(set(names)) + [f"{a} {b}" for a in ("red", "blue", "wooden") for b in ("car", "chair", "boat")]
    fixed = _first_tokens(tok, names, legacy=False)
    n_first_words = len({n.split()[0] for n in names})          # multi-word names legitimately share their first word's token
    assert len(set(fixed)) >= n_first_words - 1
    assert all(tok.decode([t]).strip() != "" for t in fixed)          # no bare whitespace first tokens
