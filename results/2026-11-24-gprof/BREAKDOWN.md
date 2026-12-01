# 2026-11-24 gprof: where the Spark GPU spends one HeteroFlash decode cycle

Source: `gp1_decode.sqlite` (nsys, `--cuda-graph-trace=node`; one 256-token essay decode at temperature 0;
config dg1/trs: top-4 + union + mean stand-in, A 0.5 / B -1, NRES 112, MTP-3, CUDA graphs).
Scripts: `/data/heteroflash/cache/gprof/bd/` (`classify.py` does the wall-clock partition, `percat.py` gives the
per-kernel table, `q4kfit2.py` fits the Q4_K kernels).

Method: a cycle runs from the start of one target graph launch (1719 kernels) to the start of the next. That gives
100 full cycles; the first and last are dropped. The average cycle is **76.09 ms**, against 76.7-77.0 ms in the
pre/post reference runs, so nsys overhead is negligible.
- Every instant of the cycle is attributed to exactly one thing, so the rows add up to 100%:
  - the main-stream (st33) kernel running then;
  - if st33 is idle, the side-stream kernel running then;
  - if nothing is running, a gap: inside a graph, or between launches.
- Target-graph kernels are placed by position. There are 90 `MHCPostPrePartial` calls, which mark the attention and
  MLP halves of layers 0-44.
  - DSA layers: 3, 7, ..., 43.
  - KDA layers: the other 34, including dense layers 0-2.
  - Side-stream kernels belong to the half they start in.
- Draft graphs: the 72-kernel graph is draft step 1 (T=4). The 100-kernel graph is steps 2 and 3, split at
  `_update_draft_inputs_kernel`.

Tokens per cycle in this capture: 257 tokens over 102 target passes is **about 2.5 committed per cycle**, not 3.5.
This matches diag-1's essay acceptance of 2.54. Run-wide `committed_per_cycle` was 2.83.

## Per-cycle partition (exclusive wall time, mean of 100 cycles)

| block | ms/cycle | % | notes |
|---|---|---|---|
| **Target pass (graph + lm_head)** | **67.08** | **88.2** | graph span 65.06 ms |
| KDA attention, 34 layers | 16.79 | 22.1 | 0.494 ms/layer; q/k/v GEMM on a side stream (main stream waits), o_proj, conv, KDA scan |
| DSA attention + indexer, 11 layers | 7.88 | 10.4 | 0.717 ms/layer |
| mHC pre/post (90 calls) | 1.49 | 2.0 | `MHCPostPrePartial` 11.8 us + `FinalizeGram` 4.8 us |
| Dense MLP, layers 0-2 | 1.21 | 1.6 | |
| Shared experts, 42 layers | 0.02 | 0.0 | 3.67 ms of kernel time on a side stream, fully hidden under tier_kernel |
| Router GEMV + top-k | 0.90 | 1.2 | |
| Assign/pack/mailbox | 4.23 | 5.6 | tier 2.62, mean_sub 0.81, pack 0.47, tr_* (trunc tier, idle) 0.24, misc 0.10 |
| GPU-resident routed experts (Q4_K) | 20.62 | 27.1 | gate_up 12.18 + down 8.45; runs inside the workstation round trip |
| Wait on workstation, MoE (`wait_add`) | 11.79 | 15.5 | 0.28 ms/layer still blocked after the Q4_K branch |
| Wait on workstation, lm_head (`dense_wait_copy`) | 0.42 | 0.6 | |
| lm_head GPU part (target, T=4) | 1.60 | 2.1 | `mxfp8_gemv` 1.58 ms |
| Bubbles inside the target graph | 0.12 | 0.2 | |
| **Sampling/rejection + input prep (eager)** | **0.12** | **0.2** | about 30 tiny kernels |
| **MTP draft steps (3)** | **8.57** | **11.3** | step 1 2.94, step 2 2.81, step 3 2.81 ms |
| ...draft lm_head (`mxfp8_gemv`, full 84,992 GPU rows) | 4.52 | 5.9 | 1.48 ms/step |
| ...MTP layer (attention, W4A16 fused MoE, eh_proj, shared) | 3.96 | 5.2 | 1.32 ms/step |
| ...draft dense wait + bubbles | 0.10 | 0.1 | |
| **Launch gaps between graph/eager launches** | **0.31** | **0.4** | |
| **Total** | **76.09** | **100** | |

Cross-cuts:
- All four lm_head GPU passes: 6.12 ms (8.0%).
- All waits on the workstation: 12.28 ms (16.1%).
  - `wait_add` kernel time (11.8 ms) is about 0.5-0.9 ms more than the hook's spin figure (10.85 + 0.41). The difference
    is the add/copy tail.
  - 41 of the 83 `wait_add` calls per cycle are gated-off no-ops of about 1 us each.
- Bubbles and launch gaps: about 0.45 ms. CUDA graphs are doing their job.

## Top kernels by summed GPU time (per cycle; kernel sum is 80.7 ms including side-stream overlap)

| # | kernel | ms/cycle | % of cycle | roofline check (GB10 about 273 GB/s) |
|---|---|---|---|---|
| 1 | `q4k_gate_up_kernel` (42/cycle) | 12.18 | 16.0 | 9.44 MB/expert × 4.69 experts: **152 GB/s (56%)** |
| - | `wait_add_kernel`: spin-wait, not work | 11.80 | 15.5 | - |
| 2 | KDA q/k/v GEMM, b12x DenseGemm 1x8x192 K=4096 (W4A16 NVFP4, 34/cycle) | 9.93 | 13.0 | 56.6 MB in 292 us: **194 GB/s (71%)** |
| 3 | `q4k_down_kernel` (42/cycle) | 8.45 | 11.1 | 4.72 MB/expert: **110 GB/s (40%)** |
| 4 | `Kernel2` (cuBLAS BF16 GEMV, several sites) | 7.50 | 9.9 | worst site: DSA MLA W_UK absorb, 16.8 MB BF16 in 155 us: **108 GB/s (40%)** |
| 5 | `mxfp8_gemv_kernel` (lm_head, 4/cycle) | 6.10 | 8.0 | 359 MB in 1.48 ms: **242 GB/s (89%)**, already at roofline |

Next: KDA o_proj (DenseGemm 1x8x64 K=8192) 4.39 ms at 129 us/call, then `tier_kernel` 2.62 ms (one block, 62 us).

Q4_K fit over the 42 layers, using the profiled request's own per-layer GPU-expert counts (r = 0.998):
`gate_up + down = 98.6 us × g + 29 us`.
- That is a marginal **144 GB/s** per expert (14.16 MB).
- Mean g = 4.69 GPU experts per window. U = 11.67; R = 5.9 resident experts in the union; CPU = 6.97.

Other roofline points. Runtime is NVFP4 at 0.5625 B/param. Dense gate_up would read at 387 GB/s if it were MXFP8, so
these layers must have been requantized at load.

| site | per call | bandwidth | % of peak |
|---|---|---|---|
| DSA o_proj | 37.7 MB in 181 us | 208 GB/s | 76% |
| q_b | 14.2 MB in 74 us | 192 GB/s | 70% |
| dense gate_up | 56.6 MB in 258 us | 219 GB/s | 80% |
| dense down | | 210 GB/s | 77% |
| KDA o_proj | 18.9 MB in 129 us | 146 GB/s | 54% |
| DSA W_UV (BF16) | 16.8 MB in 97 us | 173 GB/s | 63% |
| indexer wq_b (BF16) | 12.6 MB in 61 us | 205 GB/s | 75% |
| MTP eh_proj (BF16 [4096, 8192]) | 67 MB in 273-284 us | 240 GB/s | at roofline, so the BF16 format is the cost |
| mHC PostPrePartial | 0.8 MB in 11.8 us | about 67 GB/s | latency-bound |

The KDA o_proj format is not certain. If it is MXFP8 rather than NVFP4, it sits at 98% of roofline, and the lever
becomes the format; the saving is about the same either way.

The MTP layer's experts run through `W4A16FusedMoeKernel`: 293 us per step, the same at T=4 and T=1. The trace shows no
IQ2 kernel name.

## What is (and is not) on the critical path

The MoE window runs from `pack` (sending to the workstation) to the end of `wait_add`. It is bounded by the workstation
round trip (RT, about 0.78 ms).
- The GPU branch inside the window is Q4_K + mean_sub + tr_*, about 0.52 ms, and the GPU still blocks for 0.28 ms per
  layer.
- So **a faster Q4_K kernel alone saves nothing**. The wait just gets longer.
- The gain could only come from moving more union experts onto the GPU, and that is capped by residency: R = 5.9 against
  g = 4.69 today.
- The sweep confirms this. Going from A 0.5 to 0.6 (+0.6 GPU experts per layer) cut blocked time by about 3 ms/cycle but
  the cycle by only about 0.4 ms (77.0 to 76.6).

Everything outside the window is 1:1 on the cycle: attention, mHC, router, **tier_kernel (it gates pack)**, dense
layers, lm_head and the draft steps.

## The three most promising GPU-side optimisations

1. **Attention linear layers, KDA + DSA + MTP: about 4.5-5 ms/cycle (6%).** This is 24.7 ms of serial time.
   - **DSA/MTP MLA absorb: about 2.6 ms.** kv_b is still BF16 [32768, 512], run as cuBLAS batched GEMVs.
     - W_UK runs at 108 GB/s, W_UV at 173 GB/s: 252 us per DSA layer, plus about 315 us per draft step.
     - Fix: FP8 or NVFP4 kv_b with a fused absorb kernel near roofline (2 × 8.4 MB FP8, about 70-80 us).
     - Saves about 1.9 ms in the 11 target layers and about 0.7 ms in the drafts.
   - **KDA GEMM tuning: about 2.9 ms.** o_proj is at 54% and q/k/v at 71% of roofline. Bringing both to about 80%
     (o_proj 129 to about 85 us, q/k/v 292 to about 250 us) saves about 1.5 + 1.4 ms over 34 layers.
     - The b12x configs with T=4 split-K (grid 1x8x64 and 1x8x192) are the suspects.
   - Smaller: indexer wq_b BF16 to FP8, about 0.3 ms.
2. **Draft steps: about 3.5-4 ms/cycle (5%).** Each MTP step costs 2.8-2.9 ms. More than half of that is the
   **full lm_head GPU half (84,992 rows, 359 MB) re-read every step**, already at 89% of roofline. Only fewer bytes help.
   - The FR-Spec draft head (20,548 rows, 84 MB) is built but switched off (`split switches [1, 0, 0]`). At about
     0.35 ms/step it saves about 3.4 ms/cycle. Acceptance needs checking: one 11-17 boot (f1) ran it, but I found no
     write-up.
   - Lower-risk fallback: an NVFP4 draft-only head (about 196 MB, about 0.8 ms/step), saving about 2 ms/cycle.
   - Adding MTP eh_proj BF16 to NVFP4 (67 to 19 MB) saves another about 0.55 ms.
3. **Parallel rewrite of `tier_kernel`: about 2.4 ms/cycle (3%), the cheapest and most certain.**
   - It takes 62 us per MoE layer on one 512-thread block, and it sits on the serial path ahead of `pack`, so it delays
     the start of every round trip.
   - Thread 0 runs five serial loops over the 288 experts (U/R count, glist, the forced list, the IQ2 list, the CPU
     count). Each loop does dependent global reads of `slot_of[e]`, so the kernel is latency-bound, not
     bandwidth-bound.
   - A warp-ballot / prefix-scan version with `slot_of` staged in shared memory should take about 5 us. That saves about
     57 us × 42.
   - The shared expert currently hidden under tier (87 us on st557) would then overlap the Q4_K branch, which has
     0.28 ms of slack per layer.

Not levers:
- Q4_K kernel speed (above).
- Launch gaps and bubbles: 0.45 ms.
- Sampling: 0.12 ms.
- `mean_sub` (0.81 ms): inside the RT window.
- mHC is small (1.5 ms). Fusing pre/post could get perhaps 0.5-0.8 ms.

## Surprises

- **Draft steps are expensive:** 8.6 ms/cycle (11.3%), more than all 11 DSA layers. The draft lm_head alone is 4.5 ms.
- **The biggest GPU kernel (Q4_K, 27% of wall) is entirely hidden** behind the workstation round trip. It only matters
  if the resident pool covers more of the union.
- **tier_kernel (2.6 ms) costs more than the router (0.9) and pack (0.47) together**, and it is a pure control kernel.
- Shared experts are fully overlapped: 3.7 ms of kernel time, 0.02 ms exposed.
- Launch gaps are negligible (0.31 ms between launches, 0.16 ms inside graphs). There is no idle-gap problem.
- About 2.5 committed tokens per cycle in this capture (essay at temperature 0), not about 3.5.
