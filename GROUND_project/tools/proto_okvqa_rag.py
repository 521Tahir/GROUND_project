#!/usr/bin/env python
"""Prototype gate: does wiki-retrieval (OMP-as-retrieval) actually help OK-VQA over the
backbone? Backbone vs backbone+wiki-RAG on a subset, 1 seed. If it helps, scale to Table 2."""
import argparse, sys, time
from pathlib import Path
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass


def _resolve_local_or_name(repo_id: str) -> str:
    """If HF_HUB_OFFLINE is set, resolve repo_id to its already-cached local
    snapshot directory instead of the bare repo id. This transformers version
    calls a network-bound is_base_mistral() check during tokenizer loading
    UNLESS the path is recognized as a local directory (the `_is_local`
    short-circuit) -- passing the bare repo id triggers that network call even
    when the weights are fully cached, crashing with OfflineModeIsEnabled."""
    import os
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        return repo_id
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    cache_name = "models--" + repo_id.replace("/", "--")
    snap_root = Path(hf_home) / "hub" / cache_name / "snapshots"
    if not snap_root.exists():
        print(f"[offline-resolve][WARN] no local snapshot for {repo_id} under {snap_root}")
        return repo_id
    candidates = [d for d in snap_root.iterdir() if (d / "config.json").exists()]
    if not candidates:
        print(f"[offline-resolve][WARN] snapshots exist but none have config.json under {snap_root}")
        return repo_id
    chosen = max(candidates, key=lambda d: d.stat().st_mtime)
    print(f"[offline-resolve] {repo_id} -> {chosen}")
    return str(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--dataset", default="okvqa")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--conf_thresh", type=float, default=0.55)
    ap.add_argument("--source", choices=["wiki", "wordnet"], default="wiki")
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    from ground.config import load_yaml
    from ground.data import build_datasets, GroundCollator
    from ground.vlm import load_base_model, load_processor, greedy_generate
    from ground.metrics import relaxed_vqa_match, resolve_choice_letter
    from ground.wiki_retrieval import wiki_rag_prefix

    cfg = load_yaml(args.config)
    cfg["data"]["datasets"] = [d for d in cfg["data"]["datasets"] if d["name"] == args.dataset]
    cfg["data"]["max_eval_samples_per_dataset"] = args.n
    backbone_path = _resolve_local_or_name(cfg["model"]["backbone_name"])
    proc = load_processor(backbone_path)
    model_cfg = dict(cfg["model"]); model_cfg["backbone_name"] = backbone_path
    model = load_base_model(model_cfg).to("cuda").eval()
    ds = build_datasets(cfg, "eval")
    samples = [ds[i] for i in range(len(ds))]
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=cfg["training"]["max_seq_length"])
    mnt = int(cfg["training"].get("max_new_tokens_eval", 32))
    print(f"[proto] {args.dataset} N={len(samples)} k={args.k} thr={args.threshold}", flush=True)

    def run(use_rag):
        from ground.data import VQASample
        correct = 0; n = 0; n_inj = 0; t0 = time.time()
        for i in range(0, len(samples), args.batch):
            chunk = samples[i:i + args.batch]
            if use_rag:
                new = []
                for s in chunk:
                    pre = wiki_rag_prefix(s.prompt, k=args.k, threshold=args.threshold)
                    if pre:
                        n_inj += 1
                    new.append(VQASample(**{**s.__dict__, "prompt": pre + s.prompt}))
                chunk = new
            batch = coll(chunk)
            preds, _ = greedy_generate(model, batch, proc, max_new_tokens=mnt)
            for s, p in zip(samples[i:i + args.batch], preds):
                pred = resolve_choice_letter(p, s.prompt)
                correct += int(relaxed_vqa_match(pred, s.answer) >= 1.0); n += 1
        return 100 * correct / n, n_inj, (time.time() - t0) / 60

    def run_gated(conf_thresh, k=1, threshold=0.60):
        from ground.data import VQASample
        t0 = time.time()
        base_preds, base_confs = [], []
        for i in range(0, len(samples), args.batch):
            chunk = samples[i:i + args.batch]
            batch = coll(chunk)
            preds, confs = greedy_generate(model, batch, proc, max_new_tokens=mnt)
            base_preds.extend(preds); base_confs.extend(confs)
        final_preds = list(base_preds)
        n_inj = 0
        low_idx = [i for i, c in enumerate(base_confs) if c < conf_thresh]
        for i in range(0, len(low_idx), args.batch):
            idxs = low_idx[i:i + args.batch]
            chunk = []
            for j in idxs:
                s = samples[j]
                if args.source == "wordnet":
                    from ground.retrieval import rag_prefix
                    pre = rag_prefix(s.prompt, max_facts=k)
                else:
                    pre = wiki_rag_prefix(s.prompt, k=k, threshold=threshold)
                if pre:
                    n_inj += 1
                chunk.append(VQASample(**{**s.__dict__, "prompt": pre + s.prompt}))
            batch = coll(chunk)
            preds, _ = greedy_generate(model, batch, proc, max_new_tokens=mnt)
            for j, p in zip(idxs, preds):
                final_preds[j] = p
        correct = 0
        for s, p in zip(samples, final_preds):
            pred = resolve_choice_letter(p, s.prompt)
            correct += int(relaxed_vqa_match(pred, s.answer) >= 1.0)
        return 100 * correct / len(samples), len(low_idx), n_inj, (time.time() - t0) / 60

    acc_b, _, tb = run(False)
    acc_r, inj, tr = run(True)
    print(f"\n===== {args.dataset} prototype =====")
    print(f"backbone           : {acc_b:.2f}  ({tb:.1f} min)")
    print(f"backbone + wiki-RAG: {acc_r:.2f}  (injected {inj}/{len(samples)}, {tr:.1f} min)")
    acc_g, n_low, n_inj_g, tg = run_gated(args.conf_thresh, k=args.k, threshold=args.threshold)
    print(f"backbone + gated RAG: {acc_g:.2f}  (n_low_conf={n_low}, injected={n_inj_g}, {tg:.1f} min)")
    gated_verdict = "HELPS" if acc_g > acc_b else "does NOT help"
    print(f"gated delta vs backbone = {acc_g - acc_b:+.2f}  -> gated retrieval " + gated_verdict)
    print(f"Δ = {acc_r - acc_b:+.2f}  -> retrieval {'HELPS' if acc_r>acc_b else 'does NOT help'}")


if __name__ == "__main__":
    main()
