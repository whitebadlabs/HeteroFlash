# Consumer PC: Qwen3-30B-A3B and gpt-oss-120b in llama.cpp on an 8 GB GPU (2026-11-29/30)

Hardware: 8 GB Turing GPU (PCIe 3.0 x16), 6-core AVX2 CPU, DDR4, one consumer NVMe drive. Every llama.cpp run is in a
container capped at 12 GB of RAM, with the model's pages evicted from the page cache before and after each run.
llama.cpp 9fcc40d with `code/llamacpp_patches/consumer_pc/`. Eval: 32 x 512-token chunks of a 7-domain mix (8,192 scored
tokens). Decode: Qwen median of 8 x 192 tokens, gpt-oss 4 x 64 tokens; c=1.

| model | setting | decode tok/s | 2K TTFT | KL | top-1 |
|---|---|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M | stock auto-fit | 30.6 | 3.8 s | 0.035 | 94.8% |
| | + per-expert GPU cache 5.5 GB, CPU computes 95% of misses | 36.7 | 3.6 s | 0.035 | 94.8% |
| | + top-6, no renormalisation | 43.9 | 3.2 s | 0.062 | 92.6% |
| | + top-4, no renormalisation | 70.6 | 2.8 s | 0.147 | 89.0% |
| | top-4 renormalised (stock `expert_used_count` override) | | | 0.256 | 84.2% |
| gpt-oss-120b MXFP4 | stock auto-fit | 1.78 | 165 s | 0 (ref) | 100% |
| | `-ub 2048` | 1.50 | 57.6 s | 0 | 100% |
| | auto-fit + top-2, no renormalisation | 3.73 | 125 s | 0.947 | 45.2% |

Qwen KL is against its BF16 weights (the 4-bit build alone costs 0.035). gpt-oss KL is against its own unmodified
output, carries a ~0.06 batch-layout numerics floor and is inflated on raw text, so compare its rows only with each other.

| path | content |
|---|---|
| `out/srv-*.json` | server benchmark points (`q30` Qwen, `oss` gpt-oss; suffix = setting) |
| `out/dc-*.json` | decode-correctness checks (greedy text vs the non-cache path) |
| `out/*.counts.csv` | per-expert pick counts used for the mean stand-in and hot-expert coverage |
| `logs/` | raw server, KL and chain logs |

The four headline rows match the README results table; the other rows come from the run notes of 2026-11-29/30.

Not included (size): `*.kld` reference logits (2.5-3.3 GB each) and the mean-table `*.bin` files (50 MB each).
