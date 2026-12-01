# 2026-11-24 gpuopt: GPU critical-path optimisations for HeteroFlash decode (tier kernel, FR-Spec, attention GEMMs)
Hook: bench/dualrt/hook_gpuopt (copy of hook_trunc, extension hf_drt_gpuopt; run-time switches drt_opt.req -> device opt[8]).
Boot: bench/dualrt/boot_gpuopt.sh (dg1/trs config, A 0.5 B -1, NRES 112, MTP-3); points: gpuopt_point.sh; memory guard memguard.sh.

## Item 1: parallel tier_kernel (opt[0]: 0 serial / 1 parallel / 2 in-kernel verify)
Phase 3 (U/R count, glist, forced list, IQ2 list, CPU count) rewritten: one thread per expert, per-warp ballots + popc ranks
(hook_gpuopt/tier_par.cuh); phases 1-2 and the output writes unchanged.
Unit test (cache/gpuopt/test_tier.py, container local/hf-spark-native:1):
- random windows: 20,000 (T 1-16, K 1-8, tau, union/D/res/iq2 on/off, ties, -1 ids, int32/int64, mode 0/1/2, MAXG/MAXGI overflow): 0 mismatched (all outputs bitwise)
- captured windows: 37,800 (xcap_imx5, 42 layers, T=4, 3 settings incl. dg1, hot-order pool 112): 0 mismatched; in-kernel verify 37,800 / 0 bad
- kernel time (graph replay, dg1 window): serial 38.1 us -> parallel 3.7 us
- live (go1 boot, warm-up opt 2, in-kernel verify on real decode windows): 59,808 windows, 0 bad.
- speed, go1 same boot, 3 interleaved rounds (ref = opt[0] 0, tier = opt[0] 1; gates "1 0 0"):
  | point | tok/s r1/r2/r3 | committed/cycle | ms/cycle |
  |---|---|---|---|
  | ref | 36.39 / 34.94 / 36.46 | 2.80 / 2.85 / 2.82 | 76.8 / 81.4 / 77.3 |
  | tier | 37.74 / 37.32 / 37.58 | 2.84 / 2.82 / 2.84 | 75.2 / 75.4 / 75.6 |
- **Verdict item 1: KEEP.** Lossless, +~4% tok/s, ms/cycle ~77 -> ~75.4. opt[0]=1 is the reference for everything below.

## Item 2: FR-Spec draft head (gates "1 0 1", 20,548-row FP8 head for the draft steps)
- go1 same boot: ms/cycle -4 ms, but acceptance 2.84 -> 2.40 committed/cycle; tok/s ~-10% (tier_frs r3 33.22 vs tier ~37.5).
- **Verdict item 2: NO-GO** (acceptance loss outweighs the cheaper draft head).

## Items 2b + 3: rgemv (generic T<=4 row GEMV, BF16 / MXFP8 / NVFP4) for kv_b absorb, MTP eh_proj, KDA NVFP4 projections
Kernel: hook_gpuopt/rgemv.cuh; quantizers hook_gpuopt/quant.py; sites via patch_site2.py (+ 2b, 2c, below) selected at boot by
HF_SPLIT_GO=kvb,eh,nvg, rows per warp by HF_SPLIT_RW; opt[1] kvb, opt[2] eh (0 BF16 / 1 MXFP8 / 2 NVFP4 / 3 original), opt[3] nvg (3 b12x, else rgemv).
Deviations from the prepared plan:
- test_rgemv.py: dsa_o shape (K 16384) dropped: rgemv stages x in smem (T*K*2 = 128 KB > 99 KB limit); not a hook site.
  fp64 reference for 2-D cases via matmul (batched fp64 einsum errored at N 25792 - that error was really the dsa_o launch).
- patch_site2b.py: opt 3 ("original kernel") was not implemented in patch_site2 (only gated rgemv launches, so opt 3 left the
  outputs unwritten). Now: host mirror of opt, per call in eager mode, baked at CUDA-graph capture; requests that move a site
  to/from 3 after a capture are refused. Also HF_SPLIT_OPT / drt_opt.req accept commas (run_gq_quality's "0,3,3,3" was an
  int() error), and the import hook waits for the NVFP4 stash hook when nvg is on.
- patch_site2c.py: one-time "path active" log lines for eh and nvg.
- test_rgemv_cold.py (new): the plain test replays one weight set, so the 16.8 MB kv_b heads stay L2-resident (W_UK "740 GB/s");
  the cold test cycles through > 256 MB of weight copies per graph.

### Step 1: rgemv unit test (container local/hf-spark-native:1; test_rgemv.out, test_rgemv_cold.out)
Accuracy: rel. error vs fp64 on the dequantized weights 1.6-1.7e-3 at every shape/format/rw (= BF16 output rounding).
Weight quantization error (random N(0, 0.02) weights): MXFP8 2.7e-2, NVFP4 9.5e-2 (relative Frobenius).
L2-cold speed, us per call (cuBLAS = torch.bmm as mla_attention / F.linear; b12x numbers are the nsys trace, not same harness):
| site | T | cuBLAS/b12x | BF16 rw1/2/4 | MXFP8 rw1/2/4 | NVFP4 rw1/2/4 |
|---|---|---|---|---|---|
| W_UK (64 x 512 x 256) | 4 | 123.9 | 71.8 / 70.9 / 70.9 | 41.6 / **38.8** / 54.1 | 64.6 / 64.5 / 54.3 |
| W_UK | 1 | 122.1 | 69.0 / 70.1 / 71.6 | 36.0 / 37.0 / 38.0 | 38.4 / 34.8 / 44.5 |
| W_UV (64 x 256 x 512) | 4 | 78.3 | 70.7 / 72.0 / 71.6 | 37.4 / 37.7 / 41.8 | 36.3 / 36.0 / 31.6 |
| W_UV | 1 | 124.3 | 71.2 / 71.2 / 72.4 | 37.6 / 37.8 / 37.9 | 23.7 / 23.2 / 27.5 |
| eh_proj (4096 x 8192) | 4 | 296.0 | 312 / 297 / 297 | 188 / 165 / 161 | 144 / 113 / **101** |
| eh_proj | 1 | 296.8 | 294 / 298 / 291 | 156 / 156 / 157 | 90 / 86 / 91 |
| KDA o_proj NVFP4 (4096 x 8192) | 4 | b12x 129 (trace) | - | - | 145 / 115 / **101** |
| KDA in_proj_qkvgfab NVFP4 (25792 x 4096) | 4 | b12x 292 (trace) | - | - | 261 / **257** / 263 (53 MB: cold in the plain test) |
NVFP4 at K 256/512 leaves lanes idle (32 values/lane/step), so kv_b is best in MXFP8 (~77 us/layer vs ~202 cuBLAS; BF16 rgemv ~142, lossless).
Chosen HF_SPLIT_RW="kvb=2,eh=4,nvq=2,nvo=4".

### Step 4a: KL boot gq1 (7-chunk subset, agree/eager, NRES 0, top-4 + union + x64 mean; run_go_q1.sh; gq1.log, q_gq1_*)
| pass | opt | subset KL vs Q8 | diff vs ref | paired KL vs ref | same_top |
|---|---|---|---|---|---|
| ref (all original) | 0 3 3 3 | 0.0644 | - | - | 0.920 |
| kvb0 BF16 rgemv | 0 0 3 3 | 0.0645 | +0.0002 | 0.0086 | 0.918 |
| kvb1 MXFP8 | 0 1 3 3 | 0.0650 | +0.0006 | 0.0101 | 0.916 |
| kvb2 NVFP4 | 0 2 3 3 | 0.0672 | +0.0028 (borderline) | 0.0139 | 0.918 |
| nvg | 0 3 3 0 | 0.0644 | 0 (site inactive, see below) | 0.0 | 0.920 |
ref reproduces the dg4 top-4 subset (~0.064). kvb path active on 11 MLA layers. eh not built in agree mode (no MTP): eh is judged by
same-boot acceptance on the speed boot. nvg replaced 0 projections: this checkpoint runs the KDA input projection split
(q/k/v NVFP4 as in_proj_qkv, b/f_a BF16 as in_proj_bfa; no in_proj_qkvgfab) -> patch_site2d.py replaces in_proj_qkv + o_proj;
nvg KL re-measured in gq2.
Unattended chain from here: bench/dualrt/run_go2_chain.sh (go2a, go2b, gq2, go2c, go2_decide.py, go2f, gqf) -> chain_final.log.

### Step 3a: speed boot go2a (GO=kvb,eh,nvg, boot opt 1,0,0,3 = nvg off/b12x; RW kvb=2,eh=4; warm-up + 3 interleaved rounds)
Sites live: kvb 11 target + 1 MTP MLA layers, eh 1 (MTP; draft steps run T 1), nvg 68 (stash ok, but opt 3 = b12x here).
| point | opt | ms/cycle r1/r2/r3 (median) | committed/cycle (median) | tok/s (median) |
|---|---|---|---|---|
| k0e0 kvb BF16 rgemv, eh BF16 rgemv | 1 0 0 | 74.3 / 74.3 / 74.0 (74.3) | 2.833 | 38.12 |
| k1e0 kvb MXFP8 | 1 1 0 | 73.3 / 84.5 / 73.0 (73.3) | 2.882 | 39.47 |
| k2e0 kvb NVFP4 | 1 2 0 | 74.3 / 73.2 / 73.1 (73.2) | 2.899 | 39.62 |
| k0e1 eh MXFP8 | 1 0 1 | 73.7 / 73.7 / 73.5 (73.7) | 2.819 | 38.33 |
| k0e2 eh NVFP4 | 1 0 2 | 73.2 / 73.4 / 73.5 (73.4) | 2.873 | 39.10 |
Cross-boot reference go1 tier: median 75.4 ms/cycle, 2.839 committed. k1e0 r2 (84.5) is a one-off slow round (go1 ref r2 81.4 the same kind),
so go2_decide.py uses per-point medians. kvb: BF16 rgemv alone -1.1 ms, MXFP8 -2.1 ms, NVFP4 -2.2 ms vs go1 tier.
eh (same boot vs k0e0): MXFP8 -0.6 ms, NVFP4 -0.9 ms, acceptance not lower -> both below the 1 ms go rule.

### Step 3b: speed boot go2b (boot opt 1,0,0,0 = nvg on: KDA in_proj_qkv N 24576 rgemv rw2 + o_proj rw4)
| point | opt | ms/cycle r1/r2/r3 (median) | committed (median) | tok/s (median) |
|---|---|---|---|---|
| k0e0 (+nvg) | 1 0 0 | 72.7 / 73.2 / 73.1 (73.1) | 2.895 | 39.62 |
| k1e2 kvb MXFP8 + eh NVFP4 (+nvg) | 1 1 2 | 71.2 / 76.0 / 71.3 (71.3) | 2.854 | 40.02 |
nvg vs go2a k0e0 (cross-boot): -1.2 ms/cycle (74.3 -> 73.1); less than the ~2.2 ms the trace-vs-microbench numbers suggested.

### Step 4b: KL boot gq2 (7 chunks): ref 0.0644 (reproduces gq1 exactly); nvg 0.0641 (-0.0003), paired vs ref 0.0088 (site live,
68 projections) -> lossless within run-to-run noise.

### Step 5: B12X_AUTOTUNE_EXHAUSTIVE=1 (go2c, no rgemv sites, opt 1) - stopped, not measured
The exhaustive search runs at boot over 70 preparation units; the first (norm.mhc) alone has 6,589 candidates and had measured
~4,000 after 13 min (go2c_serve_partial.log), i.e. several hours of boot-time tuning, not a cheap lever. Stopped by hand at 22:36Z;
its private cache copy cache/b12x_exh (partial: root-owned b12x cache files are unreadable to the run user) is left in place.
If wanted: one overnight boot with this env fills cache/b12x_exh, after which a normal-length boot can be timed against go1 tier.

### Step 6: go2_decide.py -> final config (go2_decide.json): opt "1 1 3 0", GO=kvb,nvg (tier + kvb MXFP8 + nvg), eh off, no exhaustive.

### Step 6a: final speed boot go2f (GO=kvb,nvg, opt 1 1 3 0): ms/cycle 72.4 / 77.1 / 83.5, committed 2.914 / 2.906 / 2.946, tok/s 40.25 / 37.68 / 35.28
r2/r3 are slow rounds of the kind seen before (go1 ref r2, go2a k1e0 r2, go2b k1e2 r2): a few short hermes requests carry a fixed
~2.5 s stall (per-request 450-530 ms/cycle), and in r3 every request is ~3 ms/cycle slower (MoE blocked time unchanged, so not the
workstation wait). bench/dualrt/robust_ms.py drops requests with per-request ms/cycle >= 100 -> robust_ms.json:
| boot point | robust ms/cycle per round (median) | committed (median) | tok/s (median) |
|---|---|---|---|
| go1 ref (serial tier) | 76.8 / 78.2 / 77.3 (77.3) | 2.816 | 36.39 |
| go1 tier | 75.2 / 75.4 / 75.6 (75.4) | 2.839 | 37.58 |
| go2a k0e0 kvb BF16 rgemv | 74.3 / 74.3 / 74.0 (74.3) | 2.833 | 38.12 |
| go2a k1e0 kvb MXFP8 | 73.3 / 77.5 / 73.0 (73.3) | 2.882 | 39.47 |
| go2a k2e0 kvb NVFP4 | 74.3 / 73.2 / 73.1 (73.2) | 2.899 | 39.62 |
| go2a k0e1 eh MXFP8 | 73.7 / 73.7 / 73.5 (73.7) | 2.819 | 38.33 |
| go2a k0e2 eh NVFP4 | 73.2 / 73.4 / 73.5 (73.4) | 2.873 | 39.10 |
| go2b k0e0 + nvg | 72.8 / 73.2 / 73.1 (73.1) | 2.895 | 39.62 |
| go2b k1e2 kvb MXFP8 + eh NVFP4 + nvg | 71.2 / 72.8 / 71.3 (71.3) | 2.850 | 40.02 |
| go2f final kvb MXFP8 + nvg | 72.4 / 73.8 / 76.2 (73.8) | 2.874 | 38.94 |
go2f is too noisy to settle the final number; a re-measure boot (more rounds) follows the full KL boot.

### Step 6b: full 41-chunk KL, boot gqf (agree/eager, same boot): ref (opt 0 3 3 3) vs final (opt 0 1 3 0 = kvb MXFP8 + nvg)
| domain | ref | final | diff | same_top ref / final |
|---|---|---|---|---|
| writing_chat | 0.0503 | 0.0504 | +0.0000 | 0.915 / 0.913 |
| knowledge_qa | 0.1098 | 0.1103 | +0.0004 | 0.916 / 0.913 |
| math | 0.0684 | 0.0687 | +0.0003 | 0.918 / 0.917 |
| code | 0.0662 | 0.0669 | +0.0007 | 0.956 / 0.956 |
| multilingual | 0.0917 | 0.0912 | -0.0005 | 0.900 / 0.901 |
| instruction_following | 0.1336 | 0.1317 | -0.0020 | 0.858 / 0.855 |
| long_context | 0.0774 | 0.0763 | -0.0010 | 0.893 / 0.895 |
| overall | 0.0856 | 0.0853 | -0.0003 | 0.908 / 0.908 |
ref reproduces dg4 top-4 bit-exactly (0.08555). Paired KL final vs ref 0.0130; dnll 0.0330 -> 0.0343. Quality bar met
(overall 0.085 <= 0.10, worst domain instruction_following 0.132 <= 0.15). (tier opt[0] is lossless and not part of the agree boot.)

### Step 6c: final re-measure, boot go2g (GO=kvb,eh,nvg, boot opt 1,1,0,0; warm-up + 5 interleaved rounds; run_go2g.sh)
| point | opt | robust ms/cycle per round (median) | committed (median) | tok/s (median) |
|---|---|---|---|---|
| fin = tier + kvb MXFP8 + nvg (eh BF16 rgemv = original bytes) | 1 1 0 | 73.5 / 72.0 / 71.9 / 71.7 / 75.8 (72.0) | 2.902 | 40.29 |
| fineh = fin + eh NVFP4 | 1 1 2 | 72.9 / 71.0 / 71.0 / 71.1 / 71.1 (71.1) | 2.859 | 40.27 |
| k0 = tier + kvb BF16 rgemv + nvg | 1 0 0 | 72.9 / 72.6 / 72.7 / 72.4 / 76.7 (72.7) | 2.887 | 39.70 |
(raw ms/cycle incl. stalls: fin 76.8 / 72.0 / 71.8 / 71.7 / 83.0.) eh NVFP4 saves ~1 ms/cycle but lowers acceptance 2.90 -> 2.86, so tok/s is flat.

## Verdicts items 2b + 3 (go rule: >= 1 ms/cycle saved; lossy: subset KL increase <= 0.003)
| item | ms/cycle saved | acceptance | KL (subset diff) | verdict |
|---|---|---|---|---|
| 2b MTP eh_proj MXFP8 | 0.6 (same boot) | 2.83 -> 2.82 | draft only | NO-GO (< 1 ms) |
| 2b MTP eh_proj NVFP4 | 0.9-1.0 (same boot, go2a/go2g) | 2.83 -> 2.87 (go2a), 2.90 -> 2.86 (go2g) | draft only | NO-GO (tok/s flat) |
| 3 kv_b absorb BF16 rgemv | 1.1 (cross-boot vs go1 tier) | 2.84 -> 2.83 | +0.0002 | GO (lossless), superseded by MXFP8 |
| 3 kv_b absorb MXFP8 | 2.1 (cross-boot); 0.7 more than BF16 rgemv same boot | 2.84 -> 2.88 | +0.0006 | **GO** |
| 3 kv_b absorb NVFP4 | 2.2 (cross-boot) | 2.84 -> 2.90 | +0.0028 | passes the rule, not chosen (same speed as MXFP8 within 0.3 ms noise, 5x the KL) |
| 3 KDA in_proj_qkv + o_proj NVFP4 rgemv (nvg) | 1.2 (cross-boot go2b vs go2a) | 2.83 -> 2.90 | -0.0003 (lossless) | **GO** |
| 5 B12X_AUTOTUNE_EXHAUSTIVE=1 | not measured | - | - | SKIPPED (hours of boot-time search) |
Final config: tier (opt[0] 1) + kvb MXFP8 + nvg; HF_SPLIT_GO=kvb,nvg (or kvb,eh,nvg with opt[2] 0/3), HF_SPLIT_OPT=1,1,3,0, HF_SPLIT_RW=kvb=2,eh=4,nvq=2,nvo=4.
Speed: 72.0 ms/cycle, 2.90 committed/cycle, 40.3 tok/s (go2g) vs go1 tier 75.4 / 2.84 / 37.6 and go1 ref (serial tier) 77.3 / 2.82 / 36.4:
-3.4 ms/cycle and +7% tok/s over tier alone, -5.3 ms and +11% over the pre-gpuopt reference. Full 41-chunk KL 0.0853 (ref 0.0856), worst domain 0.132.
Spark left free (no containers, no hgo tmux, memguard stopped). Not done: nothing committed; cache/b12x_exh left in place.
- Caveats: the nvg first-use log counts both projections together, so only in_proj_qkv is proven live; o_proj gets a 2-D bf16 (n, h*d) input (kda.py), so it should take the rgemv path too, but this was not separately logged (nvg measured 1.2 ms vs ~2.2 ms predicted). eh NVFP4 is borderline/inconclusive (0.9-1.0 ms, acceptance +0.04 in go2a, -0.04 in go2g). go2g fin ran eh on BF16 rgemv (same bytes), the literal final opt 1 1 3 0 is go2f (noisy). Exhaustive autotune was stopped after 13 min with 1/70 units seen (several hours is an extrapolation); the shared cache/b12x was untouched (0 files written 22:22-22:37Z). At equal acceptance the -3.4 / -5.3 ms/cycle is +4.7% / +7.3% tok/s; the rest of the +7% / +11% is a cross-boot rise in committed/cycle (2.84 -> 2.90), within the drift seen between identical boots.
