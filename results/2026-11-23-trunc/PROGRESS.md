# Truncated-expert fallback for skipped weak picks: progress

its top-N intermediate neurons (N = 256 or 512 of 2048, chosen offline by importance on calibration captures), down-projection
refit by (ridge) least squares + a fitted bias. Used ONLY for skipped weak picks (rank >= K, not exact via the window union or
GPU residency) instead of the mean stand-in. Offline (workstation expert-imp analysis3, K5): mean removes 4.6% of the skip error,
trunc-256 26.1% (+21.5 pp), trunc-512 40.5% (+35.9 pp), IQ2 69.6%; MACs 12.5% / 25% of IQ2.
Go rule (fixed before measuring; priority speed): keep if at top-4 a variant is within -3% of the same-boot reference speed
(top-4 + union + mean, x64 table) AND lowers full-eval KL by >= 0.01, OR enables top-3 at full-eval KL <= 0.10 with worst
domain <= 0.15 and >= 5% faster than the top-4 reference.

## Expected gain (written 2026-11-23 ~22:25Z, before any build or measurement)
Inputs (measured earlier): reference k4us: 38.54 tok/s, 76.7 ms/cycle (iqs boot, 11-20); full KL 0.085 (dq12), subset 0.064;
exact-all floor ~0.045 full. GPU slack at k4 ~0.25 ms/layer (blocked 10.4 ms/window). The iq2 no-RES point (k4 D4, 2.98 IQ2
experts/layer-window = ~7.1 ms/cycle extra GPU work) cost 3.4 ms/cycle (-6.5%): ~48% of extra GPU work lands on the cycle
even below the nominal slack (per-layer slack varies).
Quality model: KL excess over exact-all scales with the residual weak-pick error energy after the mean stand-in (checked on
the iq2 data: k4 D4 full coverage predicted 0.0376, measured 0.0377). Trunc removes, of the error left by the mean,
(26.1-4.6)/95.4 = 22% (N=256) or 37% (N=512) per covered pick (offline, K5; K4 assumed equal).
- Full coverage of all weak picks: dKL(full) = -0.040 x 0.22 = -0.009 (N=256), -0.015 (N=512).
- Memory (speed boot): free after the 112/layer Q4_K pool 17.3-18.1 GB, 6 GB guard -> ~11 GB. Gate/up rows of RESIDENT
  experts can be read from the pool (rows of a Q4_K matrix slice cleanly), so a resident expert costs only its refit down +
  bias (0.6 MB N=256 / 1.2 MB N=512); a non-resident one 1.78 / 3.56 MB (gate/up Q4_K rows from the served GGUF, down
  requantized to Q4_K, one 256-superblock per row at N=256). All N=256: 2.8 + 13.2 = 16 GB > 11 -> residents + ~60% of the
  non-resident experts by value; assume ~80% of the weak-pick error mass covered -> dKL(full) ~ -0.007 (N=256).
  N=512 fits residents + ~25% of non-residents -> ~60% mass -> ~ -0.009.
- GPU cost: trunc-256 ~1.78 MB/expert at ~130 GB/s ~ 14 us + ~11 us/layer fixed; ~10.8 distinct weak experts per
  layer-window at k4 (iq2t_sim: 4.8 resident + 6.0 non-resident) x 0.8 coverage -> ~0.13 ms/layer = 5.5 ms/cycle, x 0.48
  exposure -> +2.6 ms/cycle = -3.4%. N=512 ~2x -> ~-6%.
- => Prior: NO-GO is likely (~15% chance of a pass): N=256 is predicted at the edge of BOTH bars (-0.007 KL, -3.4% speed);
  N=512 buys the quality but not the speed. Top-3 clause: k3us full est. ~0.15 (k3u subset 0.175 without mean, mean x0.65 as
  at k4, subset->full x1.33) -> with full trunc-256 coverage ~0.127 > 0.10: <5%.
  What would flip it: the real per-pick error drop larger than offline (refit on the served Q4_K gate/up rows), a trunc kernel
  well under 14 us/expert, or lower exposure than 48%.
- Amendment (22:30Z, still before any measurement; read analysis3 surrogate_excl3_44 + fold results): K=4 numbers match K=5
  (sur256 26.6-27.0% / sur512 41.0-41.4% removed vs x64 mean 4.9-5.1%); leave-files-out folds fA/fB at K4: sur256 21.8 /
  23.0%, sur512 36.3 / 37.4% (tabx 4.3 / 4.7%), so the fit transfers to unseen text. Captures xcap_imx5 = data/q_imatrix_calib.txt
  (make_calib_tokens.py), disjoint from q_eval_balanced_v1: the refit is out of sample for the KL eval. Memory envelope per the
  brief: Q4_K 96/layer + ~20 GB (as the IQ2 tier) -> N=256 for EVERY expert fits (resident 96 x 42 x 0.6 MB + non-resident
  192 x 42 x 1.78 MB = 16.8 GB); the reference keeps the full 112/layer pool (pool switched per round, as iqs). So GPU slack,
  not memory, is the binding constraint; the memory-limited coverage line above is superseded.

## Build (workstation CPU, 22:36Z ->; scripts in /data/ws/trunc/scripts/trunc_build.py, copy in bench/dualrt/trunc/)
CPU only (no Max-Q GPU), torch bf16 matmuls (9.3 TFLOPS measured on the Threadripper), BF16 GGUF via O_DIRECT, the served Q4_K
GGUF via plain pread (es page cache, never fadvised), outputs fsync + fadvise DONTNEED, page-cache guard Cached >= 200 GB
(227 GB throughout). ~157 s per layer. Ridge lambda 1.0 (sur3 "ls1", the most frequent inner-split choice with "trunc").
Per (L, N) file: 288 records [gate rows | up rows (served Q4_K bytes) | refit down Q4_K | bias f32] = 1.786 MB (N 256) /
3.555 MB (N 512) per expert; experts with < 64 fit picks keep the mean stand-in.
Validation (fit on even 1024-blocks, scored on odd-block captured weak picks, QUANTIZED down; % of skip error removed):
| layer | K4 mean | K4 trunc-256 | K4 trunc-512 | K5 mean | K5 trunc-256 | K5 trunc-512 |
|---|---|---|---|---|---|---|
| 3 | -10.0% | 21.5% | 39.1% | -12.6% | 18.8% | 36.6% |
| 4 | 2.5% | 19.9% | 33.2% | 2.3% | 18.8% | 32.3% |
| 5 | 2.3% | 18.4% | 32.1% | 2.2% | 18.0% | 31.7% |
| 10 | 4.2% | 28.9% | 42.5% | 3.5% | 26.5% | 40.3% |
| all 42 layers (23:23Z) | 7.4% | 32.6% | 46.5% | 6.3% | 30.3% | 44.4% |
Per-layer K4 trunc-256 18-58% (median 26.5%), trunc-512 32-70% (median 40.4%); 47 of 12,096 experts had < 64 fit picks (mean kept).
Better than the offline study (sur256 27%, sur512 41%) - the fit uses the served Q4_K gate/up rows. Of the error the mean
leaves, trunc removes 27% (N 256) / 42% (N 512) vs the 22% / 37% assumed in the estimate. Build wall time 47 min (3 lock-
sharing processes after L8). Transfer to Spark over the direct link with O_DIRECT reads (no es page-cache pressure), 63 GB.

## Unit test + microbenchmark (bench/dualrt/test_trunc.py, run_trunc_unit.sh; test_trunc.json) - PASS (all_ok)
- trunc kernel vs fp32 torch reference (dequantized served Q4_K gate/up rows + dequantized refit down + bias), layer 10
  experts 0/3/12/14/17/29, N 256 and 512, copy slots and pool-row slots: rel L2 4-7e-7; one mixed call (all 24 slots) 4.4e-7;
  T 1/4/16 invariance 2.5e-7; adds into y; icount 0 = no-op; tier kernel == python reference 300/300, D=0 == drop_win +
  assign 100/100; CUDA-graph replay with D switched 0 -> 5 -> 0 == eager.
- Per-pick rel L2 vs BF16 on HOLDOUT routed inputs (xcap_000 tokens 1024-2047, all ranks, unweighted), mean of 6 experts:
  Q4_K exact 0.112, trunc-512 0.569, trunc-256 0.699, mean stand-in 1.001 (IQ2_XXS 0.588 on the iq2t test set).
- Speed, CUDA graph of 42 layers, T=4, us/layer (kernel v3):
| experts / layer | 0 | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| trunc-256 copies | 4.0 | 42.9 | 48.9 | 65.4 | 124.9 | 161.2 | 214.4 |
| trunc-256 pool rows | 4.0 | 37.0 | 46.0 | 68.4 | 128.4 | 168.9 | 224.1 |
| trunc-512 copies | 4.0 | 51.2 | 63.7 | 116.3 | 201.9 | 293.1 | 398.6 |
  ~33 + 11.3 us per expert (N 256), ~40 + 22.5 (N 512); 130-145 GB/s at >= 8 experts (exact Q4_K kernel 150, IQ2 113).
  Kernel history: v1 (down synced per expert) 289 us at 16 experts (down 170 us, 56 GB/s); v2 (8 experts per sync, 66 KB
  smem -> 1 block/SM) and an interleaved gate/up loop were slower (register spill), reverted; v3 = gate/up kernel also
  writes 32-row sums of h, down reads h from global with no block syncs (down 94 us at 16).
- Slack budget: -3% of 76.7 ms = 2.3 ms/cycle; at the iqs exposure (~48% of extra GPU work lands on the cycle) that allows
  ~4.8 ms/cycle = ~115 us/layer of trunc work -> <= ~7 distinct trunc-256 experts or ~3 trunc-512 experts per layer-window.
  All-weak coverage at k4 needs ~10.8 (iq2t_sim) -> ~155 us (-4% expected); depth D=2 (~5.4) or D=1 (~2.7) fit.

## Verdict (collected by the lane session)
- Full 41-chunk eval, same boot: ref top-4 + union + x64 mean KL 0.0856; trunc-512 D1 KL 0.0783 (-0.0073; paired KL vs ref 0.0218).
- Speed (trs, 3 rounds): ref 38.66, t512d1 37.66 (-2.6%), t256d1 37.94 (-1.9%), t256d2 37.18 (-3.8%), t256d4 36.36 (-6.0%), k3+t256d5 38.21.
- Go rule: clause 1 needs >= 0.01 lower full-eval KL within -3% speed: -0.0073 -> FAIL. Clause 2 (top-3 >= 5% faster): k3+t256 not faster than ref -> FAIL. NO-GO.
