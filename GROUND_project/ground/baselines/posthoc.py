"""Post-hoc DL verifier baseline (Table III/IV/V row [14]).

Generate with the unmodified backbone, then verify against the SAME frozen
training T-Box the in-network methods use: sentences containing a detected
disjointness violation are removed from the output. This is the classic
generate-then-filter pipeline the paper contrasts with in-network grounding:
it can only delete content (never repair it), costs a second pass, and
cannot influence token probabilities. For short-answer QA there is nothing
to redact — the verifier passes answers through, which is precisely the
documented limitation.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))


class PosthocVerifierQwen:
    def __init__(self, device: str = "cuda:0"):
        from ..models.wrapper import VLM
        from ..eval.extractor import ConsistencyChecker
        from ..ontology.store import TBox
        self.base = VLM("qwen2_5_vl_7b", device=device)
        import os as _os   # 2026-09-25: GROUND_BASELINE_TBOX swaps in a domain T-Box (Table XVII)
        tb = TBox.load(_os.environ.get("GROUND_BASELINE_TBOX", str(DATA / "ontology" / "tbox_train.json")))
        self.checker = ConsistencyChecker(tb)

    def _redact(self, text: str) -> str:
        sents = re.split(r"(?<=[.!?])\s+", text)
        kept = []
        for s in sents:
            if self.checker.check(s)["violations"] == 0:
                kept.append(s)
        return " ".join(kept) if kept else text  # never emit empty

    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        out = self.base.generate(image, prompt,
                                 max_new_tokens=max_new_tokens)
        if max_new_tokens <= 64:
            return out           # short answers: nothing to redact
        return self._redact(out)
