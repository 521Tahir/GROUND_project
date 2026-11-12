"""MR-MKG (Lee et al., ACL 2024, [12]) — adapted baseline.

The published system grounds multimodal reasoning in a multimodal KG via
a trained graph encoder + cross-modal alignment adapters over their KGs.
A byte-faithful reproduction (their MKGs + RGAT weights) is not available;
this study's adaptation keeps the method's substance — KG-retrieved
knowledge injected through TRAINED adaptation rather than pure prompting —
realized as LoRA finetuning of the backbone on KG-augmented prompts
(retriever identical to the KG/Ontology-RAG row; knowledge source = the
study T-Box). Labelled "MR-MKG (adapted)" in the manuscript; the
KG-RAG row isolates the same knowledge without training.

Train:  python -m ground.train.stage2_mllm --kg-prompts \
            --no-omp --no-agca --no-crd ... --out $CKPT/mrmkg_sN
Eval :  --model mrmkg:$CKPT/mrmkg_sN
"""
from __future__ import annotations


class MrMkgQwen:
    """Harness-compatible: generate(image, prompt, max_new_tokens)."""

    def __init__(self, ckpt_dir: str, device: str = "cuda:0"):
        from peft import PeftModel
        from .kgrag import KgRagQwen
        # KG retrieval + base model come from the KgRag wrapper; the
        # trained LoRA adapter is applied on top of its backbone.
        self.inner = KgRagQwen(device=device)
        self.inner.base.model = PeftModel.from_pretrained(
            self.inner.base.model, f"{ckpt_dir}/lora").eval()
        self.tok = self.inner.tok
        self.device = device

    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        return self.inner.generate(image, prompt,
                                   max_new_tokens=max_new_tokens)
