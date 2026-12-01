# EXL3 3.5 bpw GPU experts ("two weight sets"): progress

Decision 2026-11-19: the Spark GPU's resident routed experts use EXL3 3.5 bpw (exllamav3 trellis, mcg,
K3/K4 per tensor) instead of Q4_K; the workstation CPU keeps Q4_K. Measure speed and quality on GLM-5.3-Flash.
Go/no-go (fixed before measuring): keep if >= 5% faster at KLD within +0.01 of the Q4_K config on the same eval.
Reference config: run_chat_server.sh (SD checkpoint, hook_mean, mean table imx5, drop "5 0 0 1 1", A 0.5) = d6 k5us_a05
36.16 tok/s, dq12 full KLD 0.065.

## Expected gain (written 2026-11-20 01:35Z, before any GPU measurement)
From d6 k5us_a05 (3 rounds, stats0/1 diffs) and the d6 k4us/k5us/k6us points:
- 80.0 ms/cycle, 1.01 windows/cycle, 42 MoE layers/window. Per layer and window: union U 14.7, GPU experts 6.2,
  resident-in-union R 8.2 (112/layer hot set), CPU experts 8.5.
- GPU work between pack and wait 0.668 ms/layer (28.1 ms/window); blocked on the workstation 0.209 ms/layer
  (8.8 ms/window); zero-wait in only 10% of layers -> the GPU side is critical in ~10% of layers at A 0.5.
- Linear fit over k4us/k5us/k6us: GPU work = 0.078 + 0.094 x nG ms/layer => 0.094 ms per Q4_K expert at T<=4
  (14.16 MB -> ~151 GB/s effective, 55% of 273 GB/s). GPU expert compute ~0.58 ms/layer = 24.5 ms/window, i.e. ~31%
  of the cycle, but overlapped with the workstation. Workstation round trip = 0.272 + 0.0706 x nC ms.
- EXL3 expert bytes ~11.0 MB (K3 3.15 MB, K4 4.19 MB per tensor, ~50/50) = 22% fewer than Q4_K.
- Same hot set, same A 0.5 (pure effect): GPU time -0.12 ms/layer, but 90% of layers wait on the CPU anyway
  => expected ~+0.5..1% only. The gain needs rebalancing (higher A: the GPU takes more experts).
- Rebalanced, EXL3 kernel at the same effective bandwidth (0.075 ms/expert): balance nG = 8.5 (> R 8.2 with 112/layer,
  so the hot set limits), critical path ~0.71-0.73 vs ~0.87 ms/layer => -6..-6.7 ms/window => +7..9% (~38.9-39.4 tok/s).
- Hot set: the same 66.6 GB holds 140 instead of 112 experts/layer (+25%), so R rises and nG 8.5 is reachable.
- Kernel risk dominates: if the trellis decode makes the EXL3 kernel as slow per expert as Q4_K on GB10, gain ~0;
  at ~200 GB/s effective, ~+10%. Prior: +4..8% with rebalancing + larger hot set, ~0..1% at same A and hot set.
- Quality prior: the GPU computes ~42% of the routed picks (the hot ones). Control (all-EXL3 2x workstation) KLD 0.042 vs
  Q8; expected +0.003..0.008 KLD over the Q4_K config, i.e. probably inside +0.01.
- Correction (01:45Z, still before measuring): the hot experts lean K4. Hot top-112/layer (hotset_calib.json) mean
  11.24 MB; route-weighted over the hot set (m1_mode0_calib_counts) 11.29 MB => 20.3% fewer bytes than Q4_K (14.16 MB),
  not 22%. Same 66.6 GB budget holds 141 EXL3 experts/layer (hot top-140 = 66.0 GB). Scale the gains above by ~0.92:
  rebalanced +6..8%, same-A pure effect +0.5..1%.

## Unit-test pass line (fixed before running)
Per expert, relative L2 of the expert output vs an fp32 BF16-weight reference on real layer inputs routed to it:
K4/K4/K4 experts within ~1.0-1.5x of the Q4_K column (Q4_K imatrix ~4.5 bpw vs EXL3 K4 ~4 bpw trellis); K3 tensors
above that (expect ~1.5-2x Q4_K); anything >= 0.3, or non-finite, = kernel bug. Batching (T 1/4/16) and group-size
(SPE) invariance < 1e-2 (fp16 intermediates + atomic order). 6-expert weighted sum in line with the single-expert errors.

## Unit test + microbenchmark (05:05Z, bench/dualrt/test_exl3.py, unit_test_exl3.json/.log)
Expert output rel. L2 vs fp32 BF16 reference (real layer inputs, 64 tokens; 10 experts, layers 10 and 30):
| K gate/up/down | EXL3 | Q4_K | n |
|---|---|---|---|
| 4/4/4 | 0.137, 0.144 | 0.123, 0.127 | 2 |
| mixed | 0.149-0.210 | 0.098-0.132 | 6 |
| 3/3/3 | 0.252, 0.283 | 0.118, 0.124 | 2 |
Pass line met (K4 1.1x Q4_K, K3 2.1-2.3x, all < 0.3, finite). Note: per expert, EXL3 3.5 bpw is noisier than Q4_K
imatrix (mean ~0.19 vs ~0.12), so the quality cost may be larger than the prior.
Invariance: T16 vs T1 5e-8, T4 vs T1 6e-8, SPE 4/6/12 vs 8 < 6e-4. 6-expert weighted sum 0.216 vs BF16.
Speed, one CUDA graph of 42 layers (assign + q4k_moe + exl3, the hook's call sequence), us per layer, incl. ~31 us of
gated/assign overhead present in both columns:
| T, GPU experts | Q4_K | EXL3 SPE 4 / 6 / 8 / 12 |
|---|---|---|
| 4, 4 | 428 | 488 / 352 / 293 / 255 |
| 4, 6 | 619 | 497 / 391 / 352 / 419 |
| 4, 8 | 801 | 532 / 460 / 582 / 468 |
| 4, 10 | 994 | 586 / 758 / 603 / 629 |
| 1, 6 | 521 | 491 / 381 / 342 / 409 |
EXL3 (tensor-core trellis kernel) reaches 170-215 GB/s effective vs 137-157 GB/s for the Q4_K GEMV: at 6 experts the
GPU expert time falls ~40%, about twice the 20% byte saving. Group tail matters (experts > groups = 2 rounds).
SPE 6 (8 groups) chosen for the boots: robust over 4-8 GPU experts (the rebalanced range).
The gated no-op path (assign + both gated kernels, no experts) costs ~31 us/layer (~1.3 ms/window) in both formats.

## Speed (x1 invalid, x2/x3 same boot, spec mode, d6 protocol: SD + mean table, DEFER compiled, KV pinned, SPE 6)
- x1 (05:06Z) invalid: the Q4_K pool was not freed at the format switch (dropped refs only) -> Spark swapped, EXL3
  load 33 min, Spark unresponsive; stopped. Fixed: _free_pool resizes storages to 0 + memory guard (need + 6 GB).
  Switches now 50-70 s (pool freed 66.6 GB). x1 files in x1_invalid/.
- The workstation expert server (es, workstation) is degraded today: its Q4_K GGUF (173 GB) does not stay in page cache
  (150 GB then 83-115 GB resident; MGLRU on; ~87 GB of other cached files). Disk reads 10-17 GB/min during points;
  ~690 GB read in the 80 min of x3. server_ms per decode request 0.5-3.9 ms vs 0.72 in d6 (11-19), worst at points
  with many CPU experts (A 0.5) and right after format switches. Not fixed (es / workstation untouched; one read-only warm
  pass with cat/dd did not stick).
- x3 (3 rounds pooled, same boot, tok/s | ms/cycle | server ms/req | GPU experts/layer-window):
  | point | tok/s | ms/cycle | server ms | GPU exp |
  |---|---|---|---|---|
  | q4k_a05 (112) | 23.92 | 120.6 | 1.68 | 6.2 |
  | q4k_a07 (112) | 32.77 | 87.6 | 0.74 | 7.6 |
  | exl3 112 A0.5 | 8.54 | 332.5 | 3.86 | 6.2 |
  | exl3 112 A0.7 | 22.93 | 128.7 | 1.84 | 7.6 |
  | exl3 140 A0.7 | 32.57 | 91.4 | 0.92 | 8.5 |
  | exl3 140 A0.9 | 36.27 | 79.6 | 0.54 | 9.4 |
  x2 round 3 (after the es disk reads stopped, 07:44-07:54Z): exl3 112 A0.5 33.15, 112 A0.7 37.38, 140 A0.7 37.59,
  140 A0.9 37.54; q4k_a07 33.32 (07:3x, reads still tailing off). d6 healthy reference (11-19): q4k k5us_a05 36.16.
- Reading: same boot, best EXL3 (140/layer, A 0.9: 36.27) vs best Q4_K (A 0.7: 32.77) = +10.7%, but confounded: the
  EXL3 points that move experts off the degraded workstation win most. Against the healthy d6 Q4_K number
  (36.16, other day) the clean-ish EXL3 numbers (37.4-37.6) are +3.4-4.0%.

## Quality, 7-chunk subset (xq1, agree MNBT=4, same boot, vs Q8 proxy; paired KLD vs the same-boot Q4_K pass)
| pass | KLD | dNLL | top-1 | paired KLD vs q4k |
|---|---|---|---|---|
| q4k 112 A0.5 (ref) | 0.0466 | +0.0118 | 93.28% | - |
| exl3 112 A0.5 | 0.0485 | +0.0169 | 93.23% | 0.0214 |
| exl3 140 A0.7 | 0.0505 | +0.0191 | 93.26% | 0.0252 |
| exl3 140 A0.9 | 0.0509 | +0.0189 | 93.30% | 0.0273 |
All inside +0.01 KLD of the Q4_K pass (+0.002..0.0043). Full 41 chunks queued (xq2: q4k ref, exl3 140 A0.9).

## Quality, full 41 chunks (xq2, agree MNBT=4, same boot)
| point | dNLL (SE) | KLD | top-1 | worst domain | code KLD / top-1 | paired vs q4k |
|---|---|---|---|---|---|---|
| q4k 112 A0.5 | +0.0181 (0.0021) | 0.0662 | 92.0% | instruction_following 0.107 | 0.054 / 96.4% | - |
| exl3 140 A0.9 | +0.0214 (0.0022) | 0.0721 | 91.7% | instruction_following 0.113 | 0.059 / 96.3% | 0.0368 |
=> +0.0059 KLD: inside the +0.01 bar (q4k reproduces dq12 0.065).

## Health gate + x4 (2026-11-20, advisor review)
Gate per point-round: decode round trip <= 1.10 x d6 fit (0.272 + 0.0706 x CPU experts) -> bench/dualrt/exl3_gate.py.
Gate-passing rounds only (x2/x3): q4k_a07 33.32 (x2 r3), 33.82 (x3 r1); exl3 112 A0.7 37.38 (x2 r3); exl3 140 A0.7 37.59
(x2 r3); exl3 140 A0.9 37.54 (x2 r3), 36.71 (x3 r2). No q4k_a05 round (the Q4_K optimum on 11-19) passed in x2/x3/x4.
Only matched pair (same A 0.7, same hot set, same CPU experts, same round): Q4_K 33.32 vs EXL3 37.38 = +12.2%.
x4 (q4k_a05, q4k_a09, x112_a05, x140_a09; GGUF 162/173 GB resident before) stopped by the fixed rule: first q4k_a05 round
failed the gate (rt 2.17 ms vs fit 0.87, 21.4 tok/s).

## Verdict (2026-11-20)
Quality: PASS (full 41 chunks +0.0059 KLD vs the same-boot Q4_K pass; bar +0.01). Speed: NOT ESTABLISHED. The protocol row
(Q4_K A 0.5 reference) never ran on a healthy workstation server today; the +10.7% same-boot figure mixes A and hot-set
size with a server that penalises CPU experts. Partial read: matched-A pair +12.2%; vs the healthy 11-19 Q4_K 36.16,
EXL3 140 A0.9 gate-passing rounds 36.7-37.5 = +1.5..3.8%. Kernel result is unambiguous (EXL3 GPU experts ~40% less GPU time).
Needed: one same-boot run with a healthy es (chain_speed4.sh: q4k_a05, q4k_a09, x112_a05, x140_a09, gate each round).
Files: bench/dualrt/hook_exl3/ (hf_exl3.cu, hf_exl3_kernel.cuh, exl3_pool.py, exl3v3/ headers from exllamav3 c5d9c65 MIT,
sitecustomize.py, hf_drt.cu fmt-gated), test_exl3.py, exl3_gate.py, boot_exl3.sh, run_exl3_points.sh,
run_exl3_quality.sh, run_quality_exl3.sh, run_exl3_unit.sh; chains in /data/heteroflash/cache/exl3hf/.

## x5 clean confirmation (2026-11-20 16:55-17:31Z) and VERDICT
workstation es restarted with only the main Q4_K GGUF (the 144 GB q3 alt GGUF removed; main file 166.5/172.9 GB resident).
Server health clean in all rounds (server 0.47-0.73 ms/req).
| point | tok/s (rounds) | ms/cycle | committed/cycle |
|---|---|---|---|
| q4k A0.5 | 34.48 (35.97, 33.63, 33.93) | 84.5 | 2.913 |
| q4k A0.9 | 34.53 (34.10, 34.68, 34.81) | 84.3 | 2.912 |
| exl3 112 A0.5 | 35.80 (35.54, 36.23, 35.65) | 79.4 | 2.842 |
| exl3 140 A0.9 | 35.09 (37.22, 36.41, 32.08) | 81.1 | 2.844 |
Verdict: +1.7-3.7% speed for +0.006 KL -> below the >=5% bar, NO-GO as headline. Cycles are ~6% faster, but
noisier EXL3 experts lower draft acceptance (2.84 vs 2.91 committed/cycle), eating most of the gain.
Note: Q4_K here (34.5) is below the 11-19 d6 value (36.16) on a healthy server: boot-to-boot variation ~5%.
