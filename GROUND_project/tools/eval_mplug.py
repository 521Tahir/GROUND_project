#!/usr/bin/env python
"""Run mPLUG-Owl3 as a Table-2 baseline via its native init_processor + generate API.
Reuses our standardized datasets/prompts/scoring. Greedy = deterministic."""
import argparse, sys, time
from pathlib import Path
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--model", default="mPLUG/mPLUG-Owl3-7B-241101")
    ap.add_argument("--method", default="mplug_owl3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-root", dest="out_root",
                    default="outputs/table2_full/results")
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    # Compat shim: mPLUG-Owl3 remote code imports Qwen2FlashAttention2 /
    # Qwen2SdpaAttention, removed in newer transformers. Alias to the unified
    # Qwen2Attention (we load with attn_implementation="sdpa").
    import transformers.models.qwen2.modeling_qwen2 as _q2
    for _name in ("Qwen2FlashAttention2", "Qwen2SdpaAttention"):
        if not hasattr(_q2, _name):
            setattr(_q2, _name, _q2.Qwen2Attention)
    from transformers import AutoModel, AutoTokenizer
    from ground.config import load_yaml
    from ground.data import build_datasets
    from ground.ontology import OntologyStore
    from ground.metrics import aggregate_predictions
    from ground.utils import append_jsonl, read_jsonl, write_json

    cfg = load_yaml(args.config)
    ont = OntologyStore.load(cfg["ontology_path"])
    # Compat: newer transformers Qwen2 reads config.layer_types (absent in the
    # old mPLUG-Owl3 config) — fill with full_attention for all layers.
    from transformers import AutoConfig
    _cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    for _c in [_cfg, getattr(_cfg, "text_config", None),
               getattr(_cfg, "vision_config", None)]:
        if _c is None:
            continue
        # passing a custom config drops attn_implementation on sub-configs
        # (SigLIP tower reads config._attn_implementation → KeyError: None)
        _c._attn_implementation = "sdpa"
        _c.output_hidden_states = True   # newer transformers reads the config
                                         # flag, not the forward kwarg
        if not hasattr(_c, "layer_types"):
            try:
                _c.layer_types = ["full_attention"] * int(
                    getattr(_c, "num_hidden_layers", 28))
            except Exception:
                pass
    model = AutoModel.from_pretrained(args.model, config=_cfg,
                                      attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      trust_remote_code=True, low_cpu_mem_usage=True).eval().cuda()
    # Compat: new SigLIP forward never returns hidden_states; the mPLUG remote
    # code needs `.hidden_states[-2]` (output of the penultimate encoder
    # layer). Capture it with a forward hook and fake the tuple.
    from types import SimpleNamespace

    class _VisionShim:
        def __init__(self, tower):
            self._tower = tower
            self._cap = None
            enc = tower.vision_model.encoder if hasattr(tower, "vision_model") \
                else tower.encoder
            enc.layers[-2].register_forward_hook(self._hook)

        def _hook(self, mod, inp, out):
            self._cap = out[0] if isinstance(out, tuple) else out

        def __call__(self, pixel_values, **kw):
            self._tower(pixel_values)
            return SimpleNamespace(hidden_states=(None, self._cap, None))

        def __getattr__(self, name):
            return getattr(self._tower, name)

    object.__setattr__(model, "vision_model", _VisionShim(model.vision_model))
    # Compat: transformers>=4.50 moved generate() into GenerationMixin.
    from transformers.generation.utils import GenerationMixin
    from transformers import GenerationConfig
    _lm = model.language_model
    if not hasattr(_lm, "generate"):
        _LM = type(_lm)
        _lm.__class__ = type("Patched" + _LM.__name__, (_LM, GenerationMixin), {})
        print("[compat] injected GenerationMixin into", _LM.__name__, flush=True)
    if getattr(_lm, "generation_config", None) is None:
        _lm.generation_config = GenerationConfig.from_model_config(_lm.config)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    processor = model.init_processor(tok)
    ds = build_datasets(cfg, split_kind=args.split)
    mnt = int(cfg["training"].get("max_new_tokens_eval", 32))
    out_dir = Path(getattr(args, "out_root", "outputs/table2_full/results")) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"seed_{args.seed}_test.jsonl"
    if out.exists():
        out.unlink()
    print(f"[mplug] N={len(ds)} model={args.model}", flush=True)
    t0 = time.time()
    for i in range(len(ds)):
        s = ds[i]
        try:
            messages = [{"role": "user", "content": "<|image|>\n" + s.prompt},
                        {"role": "assistant", "content": ""}]
            inputs = processor(messages, images=[s.image.convert("RGB")], videos=None)
            inputs = inputs.to("cuda")
            inputs.update({"tokenizer": tok, "max_new_tokens": mnt, "decode_text": True})
            g = model.generate(**inputs)
            resp = g[0] if isinstance(g, (list, tuple)) else str(g)
        except Exception as e:
            resp = ""
            if i == 0:
                print("first-sample error:", str(e)[:300], flush=True)
        append_jsonl({"method": args.method, "seed": args.seed, "dataset": s.dataset,
                      "task_type": s.task_type, "sample_id": s.sample_id, "prompt": s.prompt,
                      "answer": s.answer, "prediction": str(resp).strip(), "confidence": None}, out)
        if i % 200 == 0:
            print(f"  {i}/{len(ds)} ({(time.time()-t0)/60:.1f} min)", flush=True)
    metrics = aggregate_predictions(read_jsonl(out), store=ont)
    write_json(metrics, out_dir / f"seed_{args.seed}_test_metrics.json")
    print(f"[mplug] done. overall_acc={metrics.get('overall_accuracy',0)*100:.1f}", flush=True)
    for d, m in metrics.get("datasets", {}).items():
        print(f"  {d:16s} acc={m.get('accuracy',0)*100:.1f} f1={m.get('f1',0)*100:.1f}", flush=True)


if __name__ == "__main__":
    main()
