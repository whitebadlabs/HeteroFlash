
## Phase B window 3 — 2026-12-01 00:23 → ~03:0x UTC (coordinator: overlap + sync overhead, warmer RAM tier, top-K only on NVMe misses, TTFT 8K) [M]
`tmux -L dsv4` server. Stock binaries untouched in /data/dsv4/stock-bin; patched build /data/dsv4/llama.cpp/build/bin, everything env-gated.
New patch scripts: /data/dsv4/patch/apply_w3.py (overlap, RAM seed/admission, miss-only cut + widened bank view), apply_pregate.py
(src/models/deepseek4.cpp + moe cache). Benchmark now uses 8 different prompts (the first 4 are window 2's); "mean" = all 8, "last4" = prompts 5-8 (warm caches).
Base for every row: GPU expert cache 145,000 MiB (cs 0) + O_DIRECT miss fetch (8 thr) + O_DIRECT prefill (HF_CP_DIO) + -b/-ub 2048, both GPUs, c=1, 48-token answers.

### Results table
| setup | decode tok/s mean (8p) | last4 (warm) | 2K TTFT | KL / top-1 (own layout) | picks dropped | notes |
|---|---|---|---|---|---|---|
| window-2 best: + RAM tier 150 GiB | 3.94 | 4.11 | 50.3 s | 0 | 0 | re-baseline (first 4 prompts: 3.78; window 2: 3.71-3.74) |
| **+ overlap: upload each expert tensor as soon as its reads finish** (HF_MC_OVERLAP) | 4.71 (+19%) | 4.89 | 49.5 s | 0 | 0 | target 1 |
| + RAM tier 190 GiB | 4.93 | 5.10 | 49.5 s | 0 | 0 | RAM hit rate on GPU misses 30.5% |
| + seeded from the calibration trace (ranks 4,000+, 5,229 experts, 8.1 s at start) | 4.98 | 5.10 | 49.4 s | 0 | 0 | hit rate 32.9%; helps the cold start only |
| **+ frequency admission (only global rank < 12,000 enters RAM) = best lossless** | **5.10** | **5.27** | 49.5 s | 0 | 0 | hit rate 34.1%; 4.6x stock (1.10) |
| seeded RAM + pre-gate prefetch of the next layer (no admission) | 4.22 | 4.38 | 49.6 s | 0 | 0 | worse than 4.98; see below |
| best + plain top-4 (no renorm) | 7.83 | 8.17 | 46.8 s | 0.0705 / 93.2% (ub 8) | 33% | |
| **best + miss-only top-4** (drop rank 5-6 picks only when they would come from NVMe) | 7.16 | 7.42 | 49.1 s | **0.0149 / 97.1%** (ub 8) | 9.2% (KL run) / 11.3% (speed run) | 4.7x lower KL than plain top-4 |
| **best + miss-only top-3** | **8.78** | **8.91** | 48.8 s | **0.0233 / 96.5%** | 15.3% / 17.7% | faster AND better than plain top-4 |
| **best + miss-only top-2** | **10.73** | **11.16** | 48.7 s | 0.0455 / 94.8% | 23.5% / 26.5% | faster AND better than plain top-4 |
TTFT at 8K (best lossless, -c 12288): **195.6 s at -ub 2048, 105.6 s at -ub 4096** (2K: 49.5 s).
KL rows (target 3): the miss-only cut acts only on decode-size ubatches (≤ 8 tokens), so KL is measured in that regime. llama-perplexity
-c 512 --chunks 16 -b 512 -ub 8 on eval7 (8,192 tokens, 4,096 scored), same best config, each vs an all-picks reference made in the same ub-8
cache layout (PPL 2.3637). An expert is dropped only if it is neither in the GPU cache nor in the RAM tier AND no token in the ubatch has it among
its top-K picks (union-aware; exact for 1-token decode). Dropped picks read the zeroed bank slot: contribution 0, no renormalisation.
KL depends on the cache state, so it is a property of the policy, not of a fixed set of picks.

### Target 1: overlap and per-layer overhead
- Overlap of reads and H2D uploads inside a layer: +19% (4.71 vs 3.94). The rest of the layer still waits for its misses: the router of layer l
  is needed before its experts can be fetched.
- Pre-gate prefetch (next layer's router applied to this layer's FFN input → CPU custom op → background O_DIRECT reads into the RAM tier):
  - It predicts 51.5% of the next layer's GPU misses, and the RAM hit rate rises to 50.5%.
  - But it is a net LOSS (4.22 vs 4.98). The extra GPU→CPU split and sync per layer, 59k tensor reads issued for ~21k useful, and 14k waits
    on in-flight reads cost more than they save.
  - Fixing it would need the prediction without an extra split (e.g. in the same copy callback, reading a second small tensor) and fewer
    wasted reads (prefetch only top-2/3 predictions).
- CUDA graphs / launch overhead: see the w3c rows below (profile of the best config, and the same config with CUDA graphs disabled).
- CUDA graphs: the best config with GGML_CUDA_DISABLE_GRAPHS=1 gives 5.09 / 5.24 tok/s (mean / last4) vs 5.10 / 5.27 with graphs, i.e. no measurable
  effect. On these per-layer split graphs (61 host callbacks per token) graphs neither help nor hurt. The remaining GPU-side time is per-layer
  host sync + kernel time, not launch overhead that graphs could hide. Batching the callbacks is impossible: layer l+1's picks depend on layer l.
- Profile of the best lossless config on a long answer (prof_decode.py, 189 tokens):
  - **166 ms/token = 6.0 tok/s** (the 48-token bench means are lower because they include more cold-cache tokens).
  - NVMe 1.72 GB/token at 10.3 GB/s.
  - Miss fetch+upload in the callbacks: 84-99 ms/token. Everything else: ~70 ms/token. GPU SM 32% / 24%. CPU 1.3 cores.
  - Text identical to the stock-fetch run (first 300 chars).

### Target 2: RAM tier
150 → 190 GiB pinned (+5%), seeded from the routing trace (+1%, cold start only), frequency admission rank < 12,000 (+2.5%; it keeps one-off
experts from flushing the LRU). RAM hit rate on GPU misses rose from 12-15% (window 2, short runs) to 30-34% (8-prompt runs). Larger runs warm
it further: 38.5% over the 17-min ub-8 reference run.

### Where this leaves the 8-14 tok/s goal
- Lossless: 5.1-5.3 tok/s on the 48-token bench, 6.0 tok/s on a long answer (4.6-5.5x stock 1.10).
- Top-K applied only to NVMe misses reaches the goal at small KL: miss-only top-3 at 8.8-8.9 tok/s (KL 0.023, top-1 96.5%), miss-only top-2 at
  10.7-11.2 tok/s (KL 0.046, top-1 94.8%). Both beat plain top-4 (7.8 tok/s, KL 0.070) on both axes.
Next levers [E]:
  (a) put the prediction in the existing callback (no extra split), prefetch only high-confidence picks;
  (b) split the dense/attention part across both GPUs in parallel instead of the sequential layer split;
  (c) a miss-only cut that is weight-aware (drop by gate weight, not rank).
Files: logs/phaseb/{chainw3a,chainw3b,chainw3c}.log, srv-w3*.log, bench-w3*.log, kl-ub8*.log, prof-w3best.log, perf-w3best.txt;
out/srv-w3*.json, out/prof-w3best.json, out/kl-ub8ref.kld, out/w3best.env (the best lossless env).
