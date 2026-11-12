# E12b — AGCA attention-bias scaling benchmark at the deployed dimension (d_E = d_H = 128)

Source JSON: `/ceph_data/tahirahmad/GROUND_v2/results/E12b/E12b_agca_scaling_s0/metrics.json` (run `E12bd128_b83203f4b5_s0`, GPU 6, shared card at run time; kernel microbenchmark, single process, bf16). Manifest: {"run_id": "E12b_agca_scaling_s0", "exp": "E12b", "model": "agca_bench"}

Resolves I28: the reviewed Figure 6 was produced at d=64 / 4 subtrees; this run uses the deployed d=128. `figures/fig_scaling.pdf` now reads this file (fig_results.py prefers E12b when present).

| |N_C| | dense N×N (ms / peak GB) | sparse top-k gather | rank-r signature |
|---|---|---|---|
| 1,000 | 177.93 ms / 11.21 GB | 80.05 ms / 5.88 GB | 0.55 ms / 0.01 GB |
| 10,000 | OOM | 81.96 ms / 5.90 GB | 0.32 ms / 0.03 GB |
| 30,000 | OOM | 81.29 ms / 5.94 GB | 0.32 ms / 0.07 GB |
| 100,000 | OOM | 81.19 ms / 6.07 GB | 0.55 ms / 0.20 GB |

Finding (as measured): the dense form runs only at 1k concepts and is OOM at 10k and above on a 48 GB A6000; the sparse gather is flat at roughly 80-82 ms and about 6 GB regardless of |N_C|; the rank-r signature is 0.3-0.55 ms with memory growing linearly (0.01 → 0.20 GB at 100k). The card was shared with another tenant's job during the run (exclusive marker removed), so absolute latencies carry an unquantified interference term; the ordering and the OOM boundary do not depend on it. Caption must disclose: d=128, kernel-only (not end-to-end decode), bf16, k_v/k_c as in the manifest, single seed (microbenchmark).
