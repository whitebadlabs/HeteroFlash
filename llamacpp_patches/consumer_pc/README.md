# Consumer-PC patch: expert budget for llama.cpp (base 9fcc40d)

`patches/0001-expert-budget-9fcc40d.diff` hooks `build_moe_ffn` in `src/llama-graph.cpp` and includes
`patches/hf_budget.inc` (copy it to `src/`). Everything is switched by environment variables (see the header of
`hf_budget.inc`):

| env | effect |
|---|---|
| `HF_K=<K>` | keep the top-K picks by gate weight, no renormalisation |
| `HF_SLICE=1` | really drop the other picks (speed runs); otherwise they are redirected to the token's rank-0 expert with weight 0 |
| `HF_UNION=<T>` | union-aware: also keep a weaker pick whose expert is a core pick of any token in its T-token window |
| `HF_RENORM=1` | rescale kept weights to sum 1 (the stock behaviour of an `expert_used_count` override) |
| `HF_MEAN=<file>` / `HF_CALIB=<file>` | mean-output stand-in for dropped picks / collect the per-expert mean table |

`scripts/`: `dk` (runs a command in the memory-capped CUDA container built from `docker/Dockerfile`), measurement
chains (`chain_q30_*` Qwen3-30B-A3B, `chain_oss_*` gpt-oss-120b), the server benchmark (`bench_server.py`: c=1 decode
and 2K TTFT), KL points (`kl_point.sh`, `kl_summary.py`), the decode-correctness check (`dcheck.*`, `dcompare.py`),
page-cache eviction between runs (`evict.py`) and the hot-expert coverage calculation (`hot_cover.py`).
Results: `results/2026-11-29-consumer-pc/`.
