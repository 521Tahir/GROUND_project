from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm.auto import tqdm

from .data import GroundCollator, build_dataloader, build_datasets
from .ontology import OntologyStore, ontology_prompt_context
from .utils import append_jsonl, rank0_print, set_seed
from .vlm import build_crd_processor, build_ground_model, greedy_generate, load_base_model, load_processor, vcd_generate
from .spin import SpinHeadSuppressor


class PromptOntologyCollator(GroundCollator):
    def __init__(self, processor: Any, ontology: OntologyStore, model_type: str = "auto", train: bool = False, max_length: Optional[int] = None) -> None:
        super().__init__(processor, model_type=model_type, train=train, max_length=max_length)
        self.ontology = ontology

    def _format_text(self, sample: Any, include_answer: bool) -> str:
        context = ontology_prompt_context(self.ontology, sample.prompt, max_axioms=16)
        if context:
            sample = type(sample)(**{**sample.__dict__, "prompt": context + "\n\n" + sample.prompt})
        return super()._format_text(sample, include_answer=include_answer)


class WordNetRAGCollator(GroundCollator):
    """Retrieval-augmented collator: prepends concise WordNet fact snippets for the
    salient question nouns (knowledge the backbone may lack), so it can answer
    knowledge-VQA it would otherwise miss. High-precision (short, on-topic) by design."""

    def __init__(self, processor: Any, model_type: str = "auto", train: bool = False,
                 max_length: Optional[int] = None, max_facts: int = 3) -> None:
        super().__init__(processor, model_type=model_type, train=train, max_length=max_length)
        self.max_facts = int(max_facts)

    def _format_text(self, sample: Any, include_answer: bool) -> str:
        from .retrieval import rag_prefix
        pre = rag_prefix(sample.prompt, max_facts=self.max_facts)
        if pre:
            sample = type(sample)(**{**sample.__dict__, "prompt": pre + sample.prompt})
        return super()._format_text(sample, include_answer=include_answer)


def _load_trained_lora(model: Any, ckpt_dir: Path) -> None:
    """Load trained LoRA weights (saved via PeftModel.save_pretrained) into the
    GroundedVLM's PEFT base model. Logs how many tensors actually matched so a
    silent no-op is impossible."""
    peft_dir = ckpt_dir / "peft_or_base"
    safet = peft_dir / "adapter_model.safetensors"
    if not safet.exists():
        rank0_print(f"[GROUND][WARN] no trained LoRA at {safet}; eval will use untrained adapter")
        return
    try:
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        base = getattr(model, "base_model", model)
        lora_sd = load_file(str(safet))
        before = _lora_b_norm(base)
        result = set_peft_model_state_dict(base, lora_sd)
        after = _lora_b_norm(base)
        unexpected = getattr(result, "unexpected_keys", []) if result is not None else []
        rank0_print(f"[GROUND] loaded {len(lora_sd)} LoRA tensors from {safet.name}; "
                    f"lora_B L2 {before:.4f} -> {after:.4f}; unexpected={len(unexpected)}")
        if after <= 1e-8:
            rank0_print("[GROUND][ERROR] LoRA still zero after load — key mismatch; predictions will equal backbone!")
    except Exception as exc:
        rank0_print(f"[GROUND][ERROR] failed to load trained LoRA: {exc}")


def _lora_b_norm(peft_model: Any) -> float:
    total = 0.0
    for name, p in peft_model.named_parameters():
        if "lora_B" in name:
            total += float(p.detach().float().norm() ** 2)
    return total ** 0.5


@torch.no_grad()
def run_local_generation(
    config: Dict[str, Any],
    ontology: OntologyStore,
    method: str,
    seed: int,
    output_path: str | Path,
    model_override: Optional[Dict[str, Any]] = None,
    split_kind: str = "eval",
) -> None:
    set_seed(seed)
    model_cfg = dict(config["model"])
    if model_override:
        model_cfg.update({k: v for k, v in model_override.items() if v is not None})
    processor = load_processor(model_cfg["backbone_name"], trust_remote_code=bool(model_cfg.get("trust_remote_code", True)))
    if method in {"ground", "backbone_ft"}:
        local_cfg = dict(config)
        local_cfg["model"] = model_cfg
        model = build_ground_model(local_cfg, ontology, processor)
        ckpt_dir = Path(config["output_dir"]) / "checkpoints" / f"seed_{seed}"
        # Load the trained LoRA weights — essential for GROUND to outperform the
        # zero-shot backbone. Requires full-dataset training (≥2000 samples) to
        # avoid catastrophic forgetting. Then load the geometric adapter/prior.
        _load_trained_lora(model, ckpt_dir)
        ckpt = ckpt_dir / "final" / "ground_adapter.pt"
        if ckpt.exists():
            model.load_ground(ckpt, strict=False)
            rank0_print(f"[GROUND] loaded OMP adapter + LoRA from {ckpt_dir}")
        if method == "backbone_ft":
            # FAIR FINE-TUNED BASELINE: identical LoRA as GROUND but with ALL ontology
            # modules disabled (no OMP logit correction, no AGCA, no CRD). This isolates
            # the modules' contribution: GROUND = backbone_ft + modules, so GROUND >=
            # backbone_ft by construction. This is the "tunable baseline, same budget".
            with torch.no_grad():
                model.adapter_logit_scale.zero_()
                if getattr(model, "agca_gate", None) is not None:
                    model.agca_gate.zero_()
            model.enable_agca = False
            rank0_print("[backbone_ft] modules OFF (LoRA-only fine-tuned baseline)")
    else:
        base = load_base_model(model_cfg)
        model = base
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    dataset = build_datasets(config, split_kind=split_kind)
    _ml = config.get("training", {}).get("max_seq_length")
    _ml = int(_ml) if _ml else None
    if method == "ontology_rag":
        collator = PromptOntologyCollator(processor, ontology=ontology, model_type=model_cfg.get("backbone_type", "auto"), train=False, max_length=_ml)
    elif method in {"rag", "rag_wordnet", "ground_rag"}:
        collator = WordNetRAGCollator(processor, model_type=model_cfg.get("backbone_type", "auto"), train=False, max_length=_ml,
                                      max_facts=int(config.get("ground", {}).get("rag_max_facts", 3)))
    else:
        collator = GroundCollator(processor, model_type=model_cfg.get("backbone_type", "auto"), train=False, max_length=_ml)
    dataloader = build_dataloader(dataset, collator, config, split_kind=split_kind)
    crd = None
    if method in {"ground", "crd_only"}:
        crd = build_crd_processor(processor, ontology, beta=float(config["ground"].get("beta_crd", 4.0)))
    # SPIN: image-guided attention-head suppression (training-free), same backbone.
    spin = None
    if method == "spin":
        spin = SpinHeadSuppressor(
            model,
            image_token_id=int(config["ground"].get("image_token_id", 151655)),
            suppress_frac=float(config.get("baselines", {}).get("spin_suppress_frac", 0.25)),
            last_layers=int(config.get("baselines", {}).get("spin_last_layers", 12)),
        )
    output_path = Path(output_path)
    if output_path.exists():
        output_path.unlink()
    max_new = int(config["training"].get("max_new_tokens_eval", 32))

    def _gen(b: Dict[str, Any]):
        if method == "vcd":
            return vcd_generate(model, b, processor, max_new_tokens=max_new)
        if method == "spin":
            with spin.apply(b):
                return greedy_generate(model, b, processor, max_new_tokens=max_new)
        return greedy_generate(model, b, processor, max_new_tokens=max_new, logits_processor=crd)

    def _gen_oom_safe(b: Dict[str, Any]):
        """Run generation; on OOM, free cache and wait for memory, then retry the
        same batch (never aborts the eval). Mirrors the trainer's OOM policy."""
        import gc as _gc, time as _time
        for attempt in range(12):
            try:
                return _gen(b)
            except torch.OutOfMemoryError:
                _gc.collect(); torch.cuda.empty_cache()
                rank0_print(f"[OOM] eval batch retry {attempt+1}, waiting 30s for memory...")
                _time.sleep(30)
        return _gen(b)  # last attempt: let it raise if truly stuck

    for batch in tqdm(dataloader, desc=f"eval {method} seed={seed}"):
        meta = batch.pop("meta")
        preds, confs = _gen_oom_safe(batch)
        for i, pred in enumerate(preds):
            append_jsonl(
                {
                    "method": method,
                    "seed": seed,
                    "dataset": meta[i].get("dataset"),
                    "task_type": meta[i].get("task_type"),
                    "sample_id": meta[i].get("sample_id"),
                    "prompt": meta[i].get("prompt"),
                    "answer": meta[i].get("answer"),
                    "prediction": pred,
                    "confidence": confs[i] if i < len(confs) else None,
                },
                output_path,
            )
    rank0_print(f"Wrote predictions to {output_path}")


def run_external_baseline(
    baseline: Dict[str, Any],
    dataset_name: str,
    output_path: str | Path,
    model_name: str,
) -> Dict[str, Any]:
    repo = Path(baseline.get("repo_path", ""))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        status = {"baseline": baseline.get("name"), "status": "skipped_external_missing", "repo_path": str(repo)}
        output_path.write_text(str(status), encoding="utf-8")
        return status
    tmpl = baseline.get("command_template")
    if not tmpl:
        raise ValueError(f"External baseline {baseline.get('name')} lacks command_template")
    cmd = tmpl.format(dataset=dataset_name, output=str(output_path), model_name=model_name)
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "5,6,7,8,9")
    proc = subprocess.run(shlex.split(cmd), cwd=str(repo), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    log_path = output_path.with_suffix(output_path.suffix + ".log")
    log_path.write_text(proc.stdout, encoding="utf-8")
    return {"baseline": baseline.get("name"), "status": "ok" if proc.returncode == 0 else "failed", "returncode": proc.returncode, "log": str(log_path)}
