# 2-bit (IQ2_XXS) fallback tier for weak routed picks: progress

Decision 2026-11-20: compute WEAK routed picks (rank >= K) from the
checkpoint's IQ2_XXS expert copies on the Spark GPU instead of the mean-output stand-in, so fewer exact experts
(lower top-K, fewer workstation experts) keep the quality of today's best config.
Go/no-go (fixed before measuring): keep if a candidate is >= 5% faster than the same-boot reference (top-5 + union +
mean stand-in, A 0.5, full 112/layer Q4_K pool) at full-eval KL <= 0.065, or same speed with KL >= 0.01 lower.

## Expected gain (written 2026-11-20 ~19:30Z, before any build or GPU measurement)
Inputs: d6 (11-19, same boot): k5us 36.16 tok/s 80.0 ms/cycle, k4us 38.12 / 75.5, k6us 34.34 / 85.5; per layer-window
(serving assign stats) k5: U 14.77, GPU 6.2, R 8.0, CPU 8.5; k4: U 11.9, GPU 4.84, R 6.5, CPU 7.1.
Fit: cycle = 43.2 ms + 42.4 x round trip(nC), round trip = 0.272 + 0.0706 x nC (k4/k5/k6 within 0.6 ms) -> decode is
workstation-bound; GPU expert work 0.078 + 0.094 x nG ms/layer, so GPU slack = 0.20 ms/layer at k5, 0.24 at k4, ~0.25 at k3
(measured blocked 8.7 / 10.3 ms/window).
Offline routing simulation (bench/dualrt/iq2t_sim.py, iq2t_cov.py on xcap_imx5, windows of 4 tokens, union rule):
- extra distinct experts per layer-window that the tier reads, weak picks of ALL ranks: k4 ~4.8 resident (Q4_K) + ~6.0
  non-resident (IQ2); k5 3.5 + 4.5. Only rank K (depth D=1): k4 1.2 + 1.5; ranks K, K+1 (D=2): 2.4 + 3.0.
- GPU cost: Q4_K 0.094 ms/expert (measured), IQ2_XXS 6.49 MB/expert -> ~0.045 ms at the same ~150 GB/s (to be measured).
  All-weak tier at k4 = ~0.75 ms/layer >> 0.24 slack -> GPU-bound, slower than k5us. A depth limit (D = 1-2) is required.
- Memory: IQ2 copy of every routed expert = 78.5 GB (6.49 MB x 288 x 42) > the Q4_K pool (66.6 GB); IQ2 for all
  non-resident experts at 112/layer = 48 GB. Only a warm subset fits: coverage of the non-resident weak picks is ~linear in
  the warm-set width W (hot-order ranks N..N+W): W 48 -> 30%, W 96 -> 56-60%, W 128 -> 73-79%.
  Lowering the Q4_K pool is cheap at low K (cap = 0.5U - 1 is ~3.5-4.8 at k3/k4, resident-in-union 6.5 at 112/layer).
- Speed prior: k4 + tier D=1 = k4us (+5.4% vs k5us) minus ~0-2% (0.12-0.2 ms/layer extra GPU work vs 0.24 slack, smaller
  pool) -> +3.5..5.5%. k3 + tier D=2 (k3us est. ~71-72 ms/cycle, +11%) minus GPU/pool cost ~1-3% -> +8..10%.
- Quality prior (full eval, KL vs Q8; exact-all ~0.045): tail error k4us +0.040, k5us +0.020 (the k4->k5 gap 0.020 is the
  rank-4 pick). Assume IQ2 removes ~80% of a mean-stand-in pick's error (error^2 ratio (0.4/0.9)^2): k4 + D=1 recovers ~50%
  of the 0.020 gap -> KL ~0.074; k3 + D=2 -> ~0.09. Both above 0.065.
- => Prior: NO-GO is the likely outcome (~25% chance of a pass). The failure mode is the budget triangle: memory caps IQ2
  coverage (~50%), GPU slack caps the tier depth (~2.5 Q4_K or ~5 IQ2 experts per layer-window), and the fast points (k3/k4)
  need more recovered quality than that. What would flip it: IQ2 expert error much lower than assumed relative to the
  mean stand-in, or the IQ2 kernel well above 150 GB/s.
- Amendment (19:40Z, still before any quality/speed measurement): (a) the second go clause also counts: top-5 + IQ2 tail at
  the same speed with full KL <= ~0.055 (reference 0.065-0.066). Its speed cost is the tier's GPU work (top-5, all weak ranks:
  ~3.5 Q4_K + 4.5 IQ2 extra experts/layer-window = ~0.5 ms/layer vs 0.20 slack) -> expected ~10% slower, so that clause needs
  depth D <= 1 as well. (b) Whole-layer split 25-41 (100% coverage there) is the other memory option, combined with per-layer
  K. (c) The 0.065 bar = "no worse than the reference" (reference reproduces 0.066 full, 0.047 subset).

## Design + memory split
- Tier kernel (one block per decode window, graph-safe, replaces drop_win + assign): core picks rank < K exact; weak picks
  exact if in the core union, else (rank < K + D) exact Q4_K if resident (forced onto the GPU list, not counted in the cap
  so the workstation gets exactly plain top-K + union), else IQ2_XXS on the GPU if a copy exists, else mean stand-in.
  Own IQ2_XXS kernel on the checkpoint's ggml bytes (b12x keeps whole-layer prepared tensors and has no device-side list /
  no-op, so it cannot be the gated per-expert kernel). Run-time switches: drt_drop.req fields D RES IQ2; drt_tier.req
  pool/cov/policy/mean commands; Q4_K pool in two parts so part 2 can be freed for IQ2 on the same boot (memory guard +6 GB).
- Memory: IQ2 copy of everything = 78.5 GB; IQ2 for all non-resident experts at 112/layer = 48 GB; free after the full
  112/layer pool in a spec boot = 17.3-18.1 GB. Chosen split: Q4_K 96/layer (57.1 GB) + the expert-importance study's
  per-expert 20 GB IQ2 policy (3,082 experts), 6.8-7.1 GB free after. Why: per-expert selection keeps most of the all-weak
  quality (k4 D4: 20 GB 0.042 vs full coverage 0.038 subset) and 96/layer still covers the cap at k4/k5 (pool shrink cost
  +0.25 workstation experts per window, 7.28 vs 7.03 at k4). The whole-layer 25-41 split was not measured: the coordinator's
  per-expert result (within-layer variation 8-9x between-layer) and the warm-set simulation made it dominated, and the
  speed verdict is set by GPU work, not by which experts hold IQ2 copies.

## Unit test + microbenchmark (19:45Z, bench/dualrt/test_iq2t.py, run_iq2t_unit.sh; cache/iq2t/test_iq2t.json) - PASS
- IQ2 kernel vs fp32 torch dequant (ggml dequantize_row_iq2_xxs) on real routed inputs: rel L2 5-7e-7, finite; T 1/4/16
  invariance 0; adds into y; icount 0 = no-op. Tier kernel = python reference on 300 random windows (int32/int64, T 1-16,
  K, D, union, RES, IQ2, tau): 0 mismatches; D=0 == drop_win + assign (hook_mean path) on 100 windows: 0 mismatches.
  CUDA graph replay with the depth switched 0 -> 5 -> 0 == eager each time.
- Per-expert output error vs BF16 on real inputs routed to the expert (10 experts, layers 10/30):
  Q4_K 0.119, IQ2_XXS 0.588, mean stand-in 1.031 (zero output = 1.0). So the mean stand-in is no better than zero per pick
  (its value is the aggregate bias); IQ2 removes ~67% of a pick's squared error (0.35 vs 1.06), less than the 80% assumed.
- Speed, CUDA graph of 42 layers, distinct experts (2.2 GB pool), us/layer: T=4: 0 experts 10.7 (gated no-op), 1: 80,
  2: 129, 4: 242, 8: 461 -> ~57 us per extra IQ2 expert (~113 GB/s); T=1: ~44 us/expert. Q4_K is 94 us/expert, so IQ2 is
  only 1.65x cheaper per expert (2.2x fewer bytes). Slack 0.20-0.25 ms/layer = ~3.5 IQ2 experts per layer-window.

## Quality ceiling, 7-chunk subset (iq1, 19:46-21:01Z; agree MNBT=4, one boot, NRES 0 so every exact pick runs on the
## workstation, IQ2 copies of hot ranks 64-287 (61 GB) on the GPU; "resident" emulated = hot top-N; old mean table)
Placement does not change quality (dq1), so this is the quality of the served configs. DROP = K TAU RN UNION SUB D RES IQ2;
cov N W = resident hot top-N, IQ2 for hot ranks [N, N+W). Stats per layer-window (in this boot resident weak picks go to
the workstation, so "cpu exp" includes them).
| pass | KL vs Q8 | dNLL | top-1 | worst domain | paired KL vs ref | iq2 exp | forced res | mean picks | cpu exp |
|---|---|---|---|---|---|---|---|---|---|
| ref | 0.0473 | +0.0109 | 93.3% | knowledge_qa 0.067 | - | 0.00 | 0.00 | 9.21 | 14.22 |
| k5_all | 0.0366 | +0.0201 | 94.3% | knowledge_qa 0.061 | 0.0318 | 4.52 | 0.00 | 0.00 | 17.91 |
| k4_d1 | 0.0509 | +0.0125 | 93.1% | knowledge_qa 0.074 | 0.0139 | 1.50 | 0.00 | 9.88 | 12.73 |
| k4us | 0.0641 | +0.0204 | 91.9% | instruction_following 0.093 | 0.0259 | 0.00 | 0.00 | 12.77 | 11.46 |
| k4_d4 | 0.0377 | +0.0200 | 93.9% | knowledge_qa 0.064 | 0.0328 | 6.01 | 0.00 | 0.00 | 16.42 |
| k3_d2 | 0.0565 | +0.0211 | 92.4% | knowledge_qa 0.077 | 0.0209 | 2.97 | 0.00 | 10.51 | 11.25 |
| k3_d5 | 0.0424 | +0.0224 | 93.5% | knowledge_qa 0.070 | 0.0372 | 7.49 | 0.00 | 0.00 | 14.94 |
| k4_d1_res | 0.0575 | +0.0155 | 92.4% | knowledge_qa 0.083 | 0.0203 | 0.00 | 0.00 | 11.45 | 12.73 |
| k4_d1_n80w96 | 0.0582 | +0.0198 | 92.6% | knowledge_qa 0.081 | 0.0201 | 0.97 | 0.00 | 10.78 | 12.41 |
(k5_all = top-5, all weak picks tiered, cov 112/176; k4_d1 = top-4, only rank-4 picks tiered; k4_d4/k3_d5 = all weak picks
tiered; k4_d1_res = RES only (no IQ2); k4_d1_n80w96 = realistic memory split N 80 + 96 warm IQ2 ranks.)
Reading: ref reproduces xq1 (0.0473 vs 0.0466). Tiering ALL weak picks beats the reference even at top-3 (k3_d5 0.042,
k4_d4 0.038, k5_all 0.037 vs 0.047), but depth-limited tiers do not reach it (k4_d1 0.051, k3_d2 0.057). Subset dNLL of the IQ2
passes is ~+0.020 vs +0.011 for ref (SE 0.004); the full eval shows no dNLL difference (+0.0204 vs +0.0190, SE 0.002).

## Quality, 7-chunk subset, second boot (iq2, 21:00-22:25Z): x64 mean table + per-(layer, expert) IQ2 policies
Coordinator input (expert-importance study): rebuilt mean table expert_mean_imx5_x64.npy (137 corrupted entries fixed) and
policy tables policy_K{4,5}_deploy_rel_{10,20,40}GB.csv (resident_exact = hot top-96 per layer, iq2 = chosen experts,
mean = rest). Hook: new tier commands "mean PATH" (in-place table swap), "iq2csv PATH" / "covcsv PATH" (per-expert IQ2
copies and RES/IQ2 masks). Same boot: IQ2 hot ranks 96-287 loaded (52 GB); ref uses the old table, every later pass x64.
| pass | KL vs Q8 | dNLL | top-1 | worst domain | paired KL vs ref | iq2 exp | forced res | mean picks | cpu exp |
|---|---|---|---|---|---|---|---|---|---|
| ref | 0.0473 | +0.0109 | 93.3% | knowledge_qa 0.067 | - | 0.00 | 0.00 | 9.21 | 14.22 |
| ref_x64 | 0.0483 | +0.0102 | 93.2% | knowledge_qa 0.066 | 0.0095 | 0.00 | 0.00 | 9.22 | 14.23 |
| k4d4_full_x64 | 0.0377 | +0.0200 | 93.9% | knowledge_qa 0.064 | 0.0328 | 6.01 | 0.00 | 0.00 | 16.42 |
| k4d4_p40 | 0.0391 | +0.0200 | 94.0% | knowledge_qa 0.061 | 0.0329 | 6.02 | 0.00 | 0.70 | 15.78 |
| k4d4_p20 | 0.0424 | +0.0186 | 93.5% | knowledge_qa 0.065 | 0.0307 | 3.29 | 0.00 | 3.82 | 15.77 |
| k4d4_p10 | 0.0448 | +0.0174 | 93.0% | knowledge_qa 0.063 | 0.0277 | 1.69 | 0.00 | 5.70 | 15.76 |
| k4d4_p20_nores | 0.0544 | +0.0211 | 92.5% | knowledge_qa 0.074 | 0.0278 | 3.29 | 0.00 | 8.87 | 11.49 |
| k4d2_p20 | 0.0464 | +0.0127 | 93.4% | knowledge_qa 0.068 | 0.0214 | 1.62 | 0.00 | 8.58 | 13.67 |
| k5d3_p20 | 0.0380 | +0.0146 | 93.9% | knowledge_qa 0.058 | 0.0262 | 2.72 | 0.00 | 2.51 | 17.43 |
| k4us_x64 | 0.0644 | +0.0206 | 92.0% | instruction_following 0.090 | 0.0262 | 0.00 | 0.00 | 12.77 | 11.47 |
Reading: the x64 table does not move the reference (0.0483 vs 0.0473, paired 0.0095; dNLL 0.0102 vs 0.0109). Per-expert
policies keep most of the all-weak ceiling at a fraction of the IQ2 memory (k4 D4: 40 GB 0.039, 20 GB 0.042, 10 GB 0.045 vs
full 0.038), but the quality comes mostly from the RESIDENT exact weak picks: without them (p20_nores) 0.054 > ref.
Those resident weak picks are Q4_K experts the GPU must read on top of plain top-K (~3-4 per layer-window, 94 us each).
Best quality: k5 D3 p20 0.038 (-0.009 vs ref subset, dNLL +0.015 vs +0.011).

## Speed, same boot (iqs, 22:44-23:52Z; spec MTP-3, CUDA graphs, KV pinned 8181829386, d6 protocol: warm-up + 3
## interleaved rounds; hook_iq2t, x64 mean table, Q4_K pool 112/layer in two parts (hot 0-95 | 96-111))
Pool switch per round: full (112/layer Q4_K, no IQ2) <-> tier (part 2 freed 9.5 GB, IQ2 20 GB policy loaded, 20 s; cuda free
6.8-7.1 GB after). All 21 point-rounds passed the health gate (round trip 1.01-1.04 x d6 fit). Per layer-window from the stats.
| point | tok/s (r1, r2, r3) | vs ref | ms/cycle | committed/cycle | GPU Q4_K exp (forced) | IQ2 exp | CPU exp | MoE blocked ms/window |
|---|---|---|---|---|---|---|---|---|
| ref k5 + union + mean, A 0.5 | 34.72 (34.70, 35.00, 34.46) | - | 81.8 | 2.842 | 6.19 (0) | 0 | 8.52 | 9.8 |
| k4us (mean), A 0.5 | 38.54 (38.47, 38.56, 38.58) | +11.0% | 76.7 | 2.954 | 4.79 (0) | 0 | 7.03 | 10.4 |
| k4 D4 p20 RES, A 0.5 | 29.82 (29.59, 29.93, 29.93) | -14.1% | 96.1 | 2.865 | 9.81 (5.25) | 3.03 | 7.28 | 0.9 |
| k4 D4 p20 RES, A 0.35 | 31.35 (31.27, 31.15, 31.64) | -9.7% | 91.1 | 2.855 | 8.36 (5.24) | 3.03 | 8.67 | 1.8 |
| k4 D4 p20 no RES, A 0.5 | 36.01 (35.52, 35.83, 36.68) | +3.7% | 80.1 | 2.884 | 4.58 (0) | 2.98 | 7.24 | 6.2 |
| k5 D3 p20(K5) RES, A 0.5 | 28.93 (30.46, 26.54, 30.12) | -16.7% | 99.6 | 2.882 | 9.72 (3.87) | 2.52 | 8.84 | 1.9 |
| k5 D3 p20(K5) RES, A 0.35 | 30.77 (31.39, 30.44, 30.49) | -11.4% | 91.3 | 2.810 | 8.02 (3.89) | 2.51 | 10.63 | 4.9 |
Reading: as estimated, the tier makes the GPU the critical path. The resident exact weak picks (the part that carries the
quality) add 3.9-5.3 Q4_K experts per layer-window (~0.4-0.5 ms/layer) on top of plain top-K; blocked time on the
workstation falls to ~1-2 ms/window, so every extra GPU microsecond is on the cycle. Lowering A to 0.35 recovers only ~5%.
The IQ2-only variant (no RES) fits the GPU slack best but still costs 6.5% vs plain k4us (3 IQ2 experts ~ 3.4 ms/cycle) and
its quality fails (subset 0.054 vs ref 0.047). k4us here is +11% vs ref (d6: +5.4%). Facts, no cause assigned: ref committed/cycle 2.84 here vs 2.89 (d6) and 2.91 (x5);
k4us accepted MORE than ref (2.95 vs 2.84), the opposite of d6; every speed point used the x64 table (the deployed-table
reference was not in this boot). The verdict does not depend on it (RES candidates 10-17% behind, no-RES fails quality).
k5d3p20_a05 round 2 is an outlier (26.54 vs 30.46 / 30.12); without it the point is ~30.3 (-13%).
- Closest untested point: k4 D2 p20 matched the reference on the subset (0.0464 vs 0.0473) but had no speed run.
  ESTIMATE (interpolated between k4us 76.7 ms and k4 D4 p20 96.1 ms by extra GPU experts, D2 ~1.6 IQ2 + ~2.5 forced):
  ~85 ms/cycle, ~4% slower than ref -> fails clause 1 as well.
Try 1 of this boot (22:21Z) is invalid: HF_IQ2T_N1 did not reach the container (only HF_SPLIT_* are forwarded), so the
pool had no part 2 and the first tier switch failed the memory guard; fixed (HF_SPLIT_IQ2T_N1), files in iqs_try1_n1bug/.

## Quality, full 41 chunks (iqf, 23:52-01:20Z; agree MNBT=4, same boot, ceiling mode as iq1)
| pass | KL vs Q8 | dNLL (SE) | top-1 | worst domain | code KL / top-1 | paired KL vs ref |
|---|---|---|---|---|---|---|
| ref k5 + union + mean (old table) | 0.0660 | +0.0190 (0.0021) | 92.1% | instruction_following 0.103 | 0.053 / 96.4% | - |
| k5 D3 RES + IQ2 K5-20GB policy (x64 table) | 0.0526 | +0.0204 (0.0019) | 93.0% | instruction_following 0.073 | 0.048 / 96.7% | 0.0363 |
Every domain improves (instruction_following 0.103 -> 0.073, the only reference domain over 0.1); dNLL unchanged within SE.

## VERDICT (2026-11-21 01:25Z): NO-GO
- Clause 1 (>= 5% faster at full KL <= 0.065): no tier candidate is faster than the reference. Faster-than-ref points
  either drop the tier (k4us +11%, KL ~0.085 full) or drop its quality part (k4 D4 no RES +3.7%, subset KL 0.054 > ref 0.047).
- Clause 2 (same speed, KL >= 0.01 lower): the quality exists (k5 D3 p20 full 0.0526 vs 0.0660 = -0.0134) but it costs
  11-17% speed (30.8 / 28.9 vs 34.7 tok/s same boot).
- Why: the quality comes from computing weak picks exactly when their expert is resident Q4_K (3.9-5.3 extra Q4_K experts per
  layer-window) plus ~2.5-3 IQ2 experts; that is ~0.5 ms/layer of extra GPU reads against 0.2-0.28 ms of slack, and with the
  workstation wait gone (blocked 1-2 ms/window) it lands on the cycle 1:1. IQ2 alone (no RES) is cheap enough but too noisy
  (per-expert rel. error 0.59 vs Q4_K 0.12) to beat the reference. Acceptance did not rise with the better tail (committed/cycle
  2.81-2.88 vs ref 2.84), so the quality gain buys no speed.
- Prior (written before measuring) said ~25% chance of a pass via the memory/slack/quality triangle; the binding constraint
  turned out to be GPU slack (resident weak picks), not memory.
- What would change it: a cheaper exact weak-pick path (e.g. the EXL3 kernel's ~40% lower GPU time per expert for the
  resident pool, or a fused Q4_K+IQ2 kernel), or a second GPU; the tier's quality headroom (-0.013 full KL) is real and could
  be spent on fewer exact experts elsewhere (e.g. top-4 core + tier) only once the GPU side is ~2x cheaper.

## Caveats
- Quality was measured in ceiling mode (NRES 0: every exact pick on the workstation, resident status emulated as hot top-N);
  placement does not change quality (dq1). Speed-boot counts agree within ~20% (forced 5.25 vs ~4.3 emulated extra CPU
  experts at k4 D4 p20). Served-path quality was not measured directly: the unit test did not numerically cover q4k_moe with
  the two-part pool or forced residents; normal acceptance (committed/cycle 2.81-2.88) is the only evidence there.
- Not done: full-eval pass of the x64 reference (subset only); per-layer (e.g. 25-41) vs per-expert split comparison.
- Reference KL in the full eval uses the old mean table; the x64 table moved the subset reference by +0.001 (noise); all tier
  passes after iq2's second pass use x64.
- Subset->full scaling for the tier candidate: 0.038 -> 0.053 (x1.38, same as the reference's 0.047 -> 0.066).
- One speed boot (boot-to-boot variation ~5% per the EXL3 study); all 21 point-rounds passed the health gate.
- IQ2 kernel: 57 us/expert at T=4 (113 GB/s); not tuned further (a 1.5x faster IQ2 kernel would not change the verdict:
  the forced Q4_K experts dominate).

## Files
bench/dualrt/hook_iq2t/ (sitecustomize.py, hf_drt.cu two-part pool, hf_iq2t.cuh tier + IQ2 kernels, iq2_grid.h from
llama.cpp 31424b7cf, MIT), test_iq2t.py + run_iq2t_unit.sh (unit test, cache/iq2t/test_iq2t.json), iq2t_sim.py / iq2t_cov.py
(routing simulation), iq2t_table.py, run_iq2t_quality.sh / run_iq2t_quality2.sh, boot_iq2t.sh, run_iq2t_points.sh;
chains in /data/heteroflash/cache/iq2t/ (chain_iq2.sh, chain_speed.sh, chain_full.sh); policies + x64 table copied to
results/2026-11-17-dualrt/iq2t_policy/ and expert_mean_imx5_x64.npy. Results: this dir (iq1/iq2/iqf logs and q_* files,
iqs_* speed files, iqs_speed.jsonl, iqs_try1_n1bug/ invalid try).
