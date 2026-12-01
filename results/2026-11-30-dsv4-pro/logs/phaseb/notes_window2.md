
## Phase B window 2 — 2026-11-30 21:52 → 2026-12-01 ~00:2x UTC (coordinator: per-token breakdown, cheapest step to 8-14 tok/s, own-layout KL) [M]
now kills win..win5 + all dsv4 sessions), es_swap.sh v6 at the end, G0 re-warmed. Stock binaries: /data/dsv4/stock-bin (LD_LIBRARY_PATH);
patched: /data/dsv4/llama.cpp/build/bin. All new behaviour is env-gated (no env = upstream behaviour). Patches: /data/dsv4/patch/dsv4-hf.diff
(router cuts, window 1) + dsv4-mc.diff-style edits from apply_mc.py / apply_mc_dio.py / apply_mc_ram.py / fix_ram_sync.py / apply_cp_dio.py
(src/llama-moe-cache.cpp, src/llama-context.cpp).

### 1. Where decode time goes (scripts/prof_decode.py: 93 streamed tokens; md0 bytes, major faults, CPU, nvidia-smi, perf; + HF_MC_STAT callback timers)
| config (all lossless, all picks) | ms/token | NVMe read/token | md0 GB/s | CPU cores busy | top CPU symbol (perf) | GPU SM % (gpu0/gpu1) |
|---|---|---|---|---|---|---|
| B0 stock layer split, CPU computes 50 layers' experts from the mmap | 824 | 1.94 GB | 2.4 | 29.8 | **58% native_queued_spin_lock_slowpath** (page-cache xarray lock in __filemap_add_folio during mmap readahead) + 9.5% direct reclaim; 25% OpenMP spin; 4.8% MXFP4 dot | 1 / 3 |
| GPU expert cache 127 GiB (cs 0, misses uploaded), stock fetch | 598 | 2.87 GB | 4.8 | 0.7 (serial pageable cudaMemcpy from the mmap) | – | 7 / 8 |
| same + 16 / 32 threads copying misses from the mmap (HF_MC_PAR) | 623 / 595 | 2.5 GB | 4.1-4.2 | 10-16 | **69% / 79% the same page-cache spinlock** | 8 / 9 |
| same + **O_DIRECT pread, 16 / 8 threads, pinned staging** (HF_MC_DIO) | **259 / 257** | 2.96 GB | 11.4 | 0.7 | libcuda (sync wait) | 18 / 23 |
| O_DIRECT + cache 145,000 MiB | 238 | 2.70 GB | 11.3 | 0.7 | | 20 / 20 |
| O_DIRECT + pinned RAM LRU 150 GiB (HF_MC_RAM_GIB) | 225 | 2.27 GB | 10.1 | 0.7 | | 22 / 23 |
| **best: cache 145,000 + RAM 150 GiB + O_DIRECT** | **214** | 2.16 GB | 10.1 | 0.7 | | 27 / 20 |
Callback timers (per 10 decode tokens = 610 callbacks): stock fetch 3.8-5.8 s of 4.2-6.2 s wall in miss fetch+upload (≈90%); O_DIRECT 1.1-1.6 s of
2.0-2.7 s; best 0.8-1.2 s of 1.7-2.2 s. Waiting for the GPU inside the callback ≈ 0.01 s. GPU cache hit rate 76-84% of decode picks with 15% of
experts (CRF, dynamic). The RAM tier catches only 12-15% of the remaining misses in these short runs (cold start, 150 GiB ≈ 4,300 experts).
**Bottleneck verdict:**
- Stock llama.cpp is bound by kernel page-cache locking on the single 852 GB mmapped file, neither NVMe bandwidth (2.4 of ~22 GB/s) nor compute.
  More threads make it worse.
- O_DIRECT removes that.
- At the best config a token is ~45% miss fetch (2.2 GB from NVMe at ~22 GB/s ≈ 96 ms) and ~55% GPU side (~118 ms; SM 20-27% per GPU, layer
  split = sequential). The ideal dense+expert GPU time is ~25 ms, so the GPU-side remainder is mostly per-layer sync/launch overhead (61
  host callbacks per token, no CUDA graphs) [E].
- The trace's prediction (only ~10.6% of picks need NVMe) does not hold here: misses are 16-24% of picks. The GPU cache holds 15% of experts
  (not 18%), the RAM tier is cold, and K-cuts are off. NVMe/token is 2.2 GB, not the 1.45 GB assumed.

### 2. Static hot set vs dynamic cache (not built)
The upstream CRF cache hits 76-84% of decode picks with 15% of experts; the trace's static frequency set of that size covers ~35% held out
(10% → 28%, 18% → 40%). A GGUF split + static pinning would lose, so it was not built.

### 3. KL in its own layout (fixes the window-1 * caveat), eval7 32x512, -b/-ub 4096
| run | vs | KL | top-1 | PPL |
|---|---|---|---|---|
| cache layout, all picks (O_DIRECT) | layer-split ref (window 1) | 0.077 (layout floor) | 92.9% | 2.6475 |
| same, stock fetch (control) | layer-split ref | 0.077367 (bit-identical to O_DIRECT: PPL 2.647469 both) | 92.9% | 2.6475 |
| cache layout ref rerun | cache-layout ref | 0.000000 | 100% | 2.6475 |
| cache + top-4 slice | layer-split ref | 0.135 | 90.3% | 2.691 |
| **cache + top-4 slice** | **cache-layout ref (own layout)** | **0.131** | **90.0%** | 2.691 |
| cache + prefill O_DIRECT (HF_CP_DIO) | cache-layout ref | 0.000000 | 100% | |
The top-4 cost is the same in both layouts (0.131 vs 0.133). The 0.077 between the two all-picks layouts is a numerics floor (both layouts are
deterministic; this model's sparse indexer top-k amplifies tiny differences, cf. chunk-1 PPL 4.70 vs 4.79 at ub 1024 vs 4096 in window 1).

### 4. Results table (c=1, 48-token greedy answers, mean of 4 prompts; TTFT = 2,048-token prompt; same prompts as window 1)
| setup | decode tok/s (4p) | vs stock | 2K TTFT | KL / top-1 | VRAM | RAM | NVMe |
|---|---|---|---|---|---|---|---|
| stock B0 (window 1) | 1.10 | 1.0x | 383 s | 0 / 100% | 187.5 GB | page cache | mmap faults |
| window-1 best lossless: cache 127 GiB cs0 + ub 2048 | 1.28 | 1.2x | 124 s | 0.077 floor vs B0; 0 in own layout | 167.6 GB | page cache | mmap faults |
| + O_DIRECT miss fetch (8 thr) | **3.22** | 2.9x | 110 s | 0 (own layout) | 169 GB | — | O_DIRECT ~11 GB/s avg |
| + pinned RAM LRU 150 GiB | 3.59 | 3.3x | 157 s* | 0 | 169.6 GB | 150 GiB pinned | |
| + cache 145,000 MiB (= best decode) | **3.74** | 3.4x | 157 s* | 0 | 184.6 GB | 150 GiB pinned | |
| **+ prefill O_DIRECT (HF_CP_DIO, 16 thr) = best lossless** | **3.71** | 3.4x | **50.6 s** | 0 (control KL 0.000000) | 184.6 GB | 150 GiB pinned | |
| O_DIRECT + top-4 | 5.24 | 4.8x | 104 s | 0.131 / 90.0% (own layout) | 169 GB | — | |
| O_DIRECT + RAM 150 + top-4 | 5.70 | 5.2x | 154 s* | 0.131 | 169.7 GB | 150 GiB | |
| best decode + top-4 | **5.97** | 5.4x | 162 s* | 0.131 | 184.6 GB | 150 GiB | |
\* the pinned RAM tier takes page cache away from the (then still mmap) prefill path. With prefill O_DIRECT the TTFT is 50.6 s anyway.
Prefill pass in the KL runs (4,096 tokens): 107 s mmap → 52 s O_DIRECT. -ub 4096 instead of 2048: same 2K TTFT (50.6 s; one pass either way). Single-prompt profile at the best config: 214 ms/token = 4.67 tok/s.
All lossless cache variants (stock fetch, 16/32-thread mmap copy, O_DIRECT 8/16, +cache 145k, +RAM tier, best) decoded byte-identical text
on the profiling prompt.

### Notes / honesty
- RAM tier race: two GPUs share the RAM slots, and the host does not wait for GPU0's queued uploads before GPU1's callback may overwrite a slot.
  Fixed defensively (fix_ram_sync.py: synchronise the other device before evicting). The pre-fix run was NOT actually wrong: identical text.
  I misread a truncated log line; 224.97 vs 225.09 ms/token.
- TTFT with the RAM tier but without prefill O_DIRECT got worse (157 vs 110 s). Use both together.
- nvidia-smi dmon PCIe rx numbers were implausibly low against the measured upload bytes (0.2-0.9 GB/s vs ~10 GB/s), so they are left out.
- Not reached: 8-14 tok/s lossless. Next levers, in order:
  (a) cut the GPU-side ~118 ms/token: per-layer host callback + sync on 61 layers, sequential layer split.
      Options: overlap the next layer's miss fetch with this layer's compute, fewer callbacks, tensor split [E];
  (b) a warmer/larger RAM tier and smarter admission (current hit rate on misses only 12-15%);
  (c) top-K cuts on NVMe-tier picks only, instead of on all picks.
Files: logs/phaseb/{chainw2a..g, prof-*, perf-*, srv-prof-*, kl-mcall*, kl-mcref, kl-mcctl*, kl-mck4*}.log, out/prof-*.json(.perf/.dmon),
out/srv-{mcd8,mcd8k4,mcd8r150,mcd8r150k4,best,bestk4,bestcp,bestcp4k}.json, out/kl-mcref.kld.
