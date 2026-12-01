
## Phase B window 1 — 2026-11-30 17:19-21:43 UTC [M unless marked]
Window: es stopped 17:19 (no client connected; launch saved in /data/dsv4/logs/phaseb/es_launch_before.txt), dead-man timer
47201+47202 listening, same bin/cwd/args/env, prefaulted 175.3 GB in 92 s). Timer cancelled. Everything in /data/dsv4 (logs/phaseb, out/, scripts/).

### Step 1: GGUF (done before the window, while es was up)
- `--use-temp-file` writes EVERY tensor to the temp file, so the peak is ~2x the GGUF (≈1.70 TB of the 1.82 TB free). Too tight. Instead,
  local converter patch (scripts/patch_stream_experts.py on llama.cpp-conv a38695^, env DSV4_STREAM_EXPERTS=1): the routed-expert
  tensors become a deferred object that repacks and writes one expert at a time at write time. No temp file, RAM ≤20 GB.
  Proof: the 4-layer truncation converted both ways (stock eager + temp file vs. streamed) is byte-identical (cmp, 59.3 GB).
- Full conversion 17:01-17:18 (18 min, MemoryMax=20G, nice 19/ionice idle, disk guard 60 GB): /data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf,
  852,163,758,624 B, 1894 tensors. Routed experts 822.1 GB (61 x 384 x 3 x 11,698,176 B MXFP4), non-expert 30.0 GB (Q8_0 from FP8, BF16/F32 kept).
  scripts/verify_gguf.py: tensor count 1894, data end == file size, 5 expert slices (layers 0/30/45/60, incl. random ids) byte-equal to a fresh
  repack of the safetensors → VERIFY_GGUF OK. DSpark draft: `--dspark --target-model-dir <same dir>` → dsv4pro-0813-dspark.gguf, 42.1 GB.
- Interference: the conversion itself was capped, but my UNCAPPED `cmp` of the two 59 GB test GGUFs (~17:00, 118 GB read, ~47 GB free)
  most likely evicted es's idle G0 pages. G0 residency was 1.8 GB at 17:01, against ~175 GB earlier. The cmp explains ≤~70 GB of that;

### Bring-up + correctness
- Stock llama.cpp b80ec40 CUDA SM120, both GPUs (layer split), auto-fit (-fit on), mmap, -nr, -c 4096, -t 32.
  Load 135-156 s. First answer coherent ("We need answer user. Need explain difference food chain vs food web, with two concrete examples...").
- PPL gate (eval7, 2 chunks): 3.20. Reference over 32 x 512 chunks of eval7 (the consumer-PC study's 7-domain slices of q_eval_balanced_v1, 8,192 scored
  tokens; -b/-ub 4096): **PPL 2.6515**. Rerun of the same layout: KL 0.000000, top-1 100% → no numerics floor in these KL rows.
  (Layout matters: chunk 1 is 4.70 at ub 1024 vs 4.79 at ub 4096, so every KL row uses the identical -b/-ub 4096 layout.)
- One 4096-token prefill pass streams the host experts: 90 s/pass (≈8.5 min per KL point incl. load).

### Results table (c=1, 48-token greedy answers; "2p" = 2 prompts, "4p" = mean of 4 prompts; TTFT = 2,048-token prompt)
Cuts (top-K, union) apply to the 58 learned layers only (hash-layer ids are not weight-sorted; layers 0-2 keep 6 picks). KL/top-1 vs the
all-picks reference, teacher-forced, same layout. Memory: GGUF 852 GB = 30 GB non-expert + 822 GB experts (13.5 GB per layer).
| setup | decode tok/s | 2K TTFT | KL | top-1 | PPL | GPU (VRAM) | RAM | NVMe |
|---|---|---|---|---|---|---|---|---|
| B0 stock auto-fit (layer split, mmap) | 0.88/0.90 (2p); 1.10 (4p) | 383 s | 0 (ref) | 100% | 2.652 | 187.5 GB: 30 non-expert + ~11 layers' experts (~148 GB [E from VRAM]) | page cache ~230-245 GB of the ~674 GB mmapped host experts | rest (~430 GB) page-faulted |
| B0 + -b/-ub 2048 (batch the NVMe reads) | 0.90/0.93 | **141 s (-63%)** | all picks; KL not measured in this layout | | | 189.0 GB | same | same |
| top-5, no renorm | - | - | 0.093 | 92.2% | 2.642 | | | |
| top-4, no renorm (real slice) | 1.19/2.32; **1.71 (4p, +55%)** | 326 s | 0.133 | 90.0% | 2.691 | 187.5 GB | same | |
| top-4 union-aware T=4 (needs spec window) | - | - | 0.109 | 91.6% | 2.640 | | | |
| top-4 renormalised (= stock expert_used_count override) | - | - | **0.574** | 75.3% | 4.085 | | | |
| top-3, no renorm | 1.36/2.99; **2.14 (4p, +94%)** | 269 s | 0.199 | 87.3% | 2.856 | 187.6 GB | | |
| top-3 union-aware T=4 | - | - | 0.150 | 89.2% | 2.733 | | | |
| top-2, no renorm | - | - | 0.329 | 82.8% | 3.214 | | | |
| per-expert GPU cache 127 GiB (upstream --moe-cache-mib 130000, -cmoe), CPU computes 95% of misses | 0.68/0.85 | 449 s | all picks; KL not measured in this layout | | | 167.6 GB: 30 + 127 GiB cache | all 822 GB experts mmapped, ~240 GB cached | rest |
| same cache, misses uploaded (cpu-share 0) | 1.25/1.35 (+45% vs B0 2p) | 426 s | all picks; KL not measured in this layout | | | 167.6 GB | | |
| **cache cs0 + -ub 2048 (best lossless)** | 1.24/1.36/1.30/1.23 = **1.28 (4p)** | **124 s** | all picks; KL not measured in this layout | | | 167.6 GB | | |
| cache cs0.95 + top-4 | 1.22/1.67 | 377 s | 0.133* | 90.0%* | | 167.6 GB | | |
| **cache cs0 + top-4** | 2.13/2.93/2.60/2.13 = **2.45 (4p, 2.2x B0)** | 374 s | 0.133* | 90.0%* | | 167.6 GB | | |
| DSpark spec (draft 42 GB, 3 draft tokens; -fitt 20000, draft experts on CPU) | 0.42/0.51 | - | all picks; KL not measured in this layout | | | 164.1 GB | | |
| no-spec control at that placement (-fitt 20000) | 0.84/0.77 | - | all picks; KL not measured in this layout | | | 153.1 GB | | |
| DSpark + top-4 union T=4 | 0.44/0.80 (accept 0.70) | - | 0.109 (teacher-forced) | 91.6% | | 164.1 GB | | |
| DSpark + top-4 plain | 0.59/1.06 (accept 0.63) | - | ≥0.133 | | | 164.1 GB | | |
\* KL carried over from the layer-split top-4 run in mask (redirect) mode; the speed rows ran in slice mode (mask = slice was verified
bit-identical only on the consumer PC/Qwen build). DSpark rows: HF_K also cuts the draft's two MoE blocks, the draft's experts ran on CPU (-cmoed),
the union row is mask mode and the plain row slice mode.
Top-K here = keep the first K picks in the router's selection order (sqrtsoftplus score + bias, argsort_top_k). That differs from weight order
on 42% of learned-layer tokens, but the weight mass dropped at positions 5-6 is 20.4% vs 20.2% for a weight-sorted cut (scripts/order_check.py on
the calib trace), so the K rows are effectively weakest-by-weight cuts.
Notes: decode varies a lot by prompt/cache state (B0 4-prompt range 0.91-1.36), so compare 4p means where present. DSpark acceptance 0.69
overall (0.52 prose, 0.94 math). Speculative decoding is a net loss here (-40% at the same placement): the 4-token verify reads the union of
the window's experts from NVMe. Same finding as the consumer-PC study. (That cause is an explanation, not measured here.) Union top-K cuts that loss but stays below plain top-K without spec.
The per-expert cache only helps when misses are uploaded (cs 0); with the CPU computing misses from mmap pages it is slower than the layer split.
It does nothing for prefill; -ub 2048 is the prefill lever (3.1x with the cache).

### Full-depth routing trace (calibration text q_imatrix_calib.txt, 32 x 512 tokens, disjoint from eval7; all 61 layers)
Patch: HF_ROUTE_DUMP (ids + weights per layer per ubatch) + HF_CALIB counts (out/routes_calib.bin, out/calib.bin.counts.csv); scripts/trace_analyze.py
(ranked on chunks 0-15, scored on held-out 16-31; out/trace_analysis.json).
| learned layers 3-60 (mean, [min-max]) | value |
|---|---|
| static hot set by frequency: top 10 / 18 / 25 / 35 / 44 / 50% of experts → share of routes | 28 / **40 [30-53]** / 49 / 60 / **68 [62-78]** / 73% |
| GPU static 18% + RAM LRU 26% (reset per 512-token chunk): routes on GPU / RAM / NVMe | 40% / 49% / **10.6% [7.1-15.5]** |
| distinct experts per 4-token window (of 24 picks) | 16.5 [14.7-19.2] |
| pick reused from previous token / from last 8 tokens | 35% / 61% |
| routing-weight share by rank 1..6 | .32 .20 .15 .12 .11 .10 |
| by depth (cov18, LRU-NVMe): 3-12 / 13-22 / 23-32 / 33-42 / 43-52 / 53-60 | 42%,11.3% / 44%,8.8% / 40%,9.0% / 39%,10.5% / 37%,12.4% / 38%,12.2% |
Hash layers 0-2 on this text: cov18 41%, LRU NVMe 26%. Global tiering (experts ranked across all layers): GPU 150 GB (4,274 experts) + RAM 215 GB (6,127)
static → routes 40% / 28% / 31% GPU/RAM/NVMe. The Phase A estimate from layers 3-5 (LRU NVMe ~10.7%) holds at full depth. So a custom 3-tier
runtime would need ~1.45 GB/token from NVMe → ~66 ms at 22 GB/s O_DIRECT → the **~8-14 tok/s lossless [E]** estimate stands.

### What this says
- Stock llama.cpp runs full V4-Pro on 2 Max-Q + RAM + NVMe losslessly at ~1.1 tok/s, 383 s 2K TTFT. The cheap llama.cpp-level tricks give
  1.28 tok/s / 124 s lossless (GPU expert cache with uploads + ub 2048) and 2.45 tok/s at KL 0.133 (cache + top-4, no renorm).
- [E, not measured] The ceiling is probably llama.cpp's NVMe path (mmap page faults, ~2 GB/s) rather than compute. Caveat: during the first prompt
  llama-server sat at ~2990% CPU with IO pressure avg10 0.00, so a per-token I/O-vs-CPU breakdown is the FIRST item next window. Why I/O is suspected: measured O_DIRECT is ~22 GB/s and the trace says only ~11% of
  learned-layer picks need NVMe with an LRU RAM tier. The next step is the HeteroFlash expert tier (O_DIRECT/io_uring + RAM LRU + per-expert GPU
  residency) hooked into build_moe_ffn in deepseek4.cpp, as planned in Phase B step 4.
- V4-Pro is more sensitive to dropping picks than Qwen3-30B (top-5 of 6: KL 0.093; Qwen top-6 of 8: 0.036). Renormalising is far worse (4.3x
  at top-4). Union-aware routing helps less than on Qwen (union/plain 0.82 at top-4, 0.75 at top-3, vs 0.60-0.66): with 16.5 distinct experts per
  4 tokens there is less overlap to exploit.
- Next window first: per-token I/O-vs-CPU profile of B0 decode; a weight-sorted top-K cut as a control. (restore_es.sh FIXED 21:55 UTC: it only killed tmux
  session `win` (chains ran in win2-win5) and `pgrep -x llama-perplexity` never matches (16-char name; now uses the comm `llama-perplexi`).)
- Not done in this window: mean stand-in (did not transfer on Qwen), static per-expert pinning (needs a GGUF split + graph change), MTP (0813 has no
  single-nextn export; DSpark tested instead), KL of DSpark+top-K decode beyond teacher-forced union.
Files: logs/phaseb/{chain1..5,window,kl-*,srv-*,bench-*,trace-calib,trace_analysis}.log, out/srv-*.json, out/kl-ref.kld (2.1 GB), patch in
/data/dsv4/patch (genrig hf_budget.inc + route dump + learned-layers-only guard; dsv4-hf.diff), stock binaries in /data/dsv4/stock-bin
(run with LD_LIBRARY_PATH=/data/dsv4/stock-bin; build/bin now holds the env-gated patched libs).
After the window: dropped my page cache (fadvise DONTNEED on both GGUFs + kl-ref.kld) and re-read G0 → fincore 172.9/172.9 GB resident.
