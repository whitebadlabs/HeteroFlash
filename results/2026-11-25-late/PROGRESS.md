# 2026-11-25 late weak picks on the gpuopt hook (kTransformers-style expert deferral, re-test after the 11-20 workstation fix)
Goal: does computing weak picks one layer late now pay? Reference = gpuopt final (go2g fin 40.29 tok/s,
72.0 ms/cycle, 2.90 committed; MTP-3, top-4 + union + x64 mean, A 0.5 B -1, NRES 112, tier + kvb MXFP8 + nvg).
Why re-test: 11-18 late points (d2/d4: 22-24 tok/s, late slot doubled requests, MoE blocked 44-57 ms/window) ran while the workstation
was degraded (page-cache thrash, fixed 11-20); 11-24 diag: workstation ~40% busy, GPU waits ~10-11 ms per 72 ms cycle.

## Design (hook bench/dualrt/hook_late = copy of hook_gpuopt, extension hf_drt_late; gpuopt speedups kept)
- New kernel late_sel (after tier()): a pick the tier gives the mean stand-in (class 4) with weight rank in [K, K+LD) becomes a
  late pick: sent to the workstation in slot li*8+1 and added after layer L+1's MoE (existing DEFER late wait), and no longer gets
  the mean (ids_m set). Ranks >= K+LD keep the mean; union picks stay exact on time; layer 44 keeps the mean.
- Late request is packed AFTER the main request (hook_union packed it before, and the relay scans slots in index order), so the
  single relay/TCP lane serves main L -> late L -> main L+1. Late server time therefore only hides in the gap between L's reply
  and L+1's pack; the rest delays L+1's main reply.
- Switch: drt_defer.req "none LD" (LD 0 = off), run-time, CUDA graphs stay valid. HF_SPLIT_LATE=1 (needs DROP + DEFER).
- "CPU partial only" variant = tier RES class (DROP D = LD, RES 1, tier "res 112") puts resident weak picks on the GPU on time;
  only non-resident weak picks go late.
- Stats: late_windows_picks_experts (ostat[2..4]); mailbox_late_req_pairs_serverus_relayus (relay counters for slot %8 == 1, decode).
- Files: hook_late/{hf_drt.cu,sitecustomize.py}, test_late.py (unit: late_sel vs Python ref on 3000 windows; mailbox order, next-layer
  add, gate off, CUDA graph), boot_late.sh, late_point.sh, run_late_speed.sh, run_late_quality.sh, late_agg.py, late_decide.py,
  late_qtable.py, run_late_chain.sh. Host compile check (nvcc, image headers) OK; no GPU run yet at 21:10Z.

## Variants (speed boot lt1, same boot, warm-up + 5 interleaved rounds of the go2g prompts essay/chat/hermes)
| name | on time | late | DROP / LD |
|---|---|---|---|
| ref | top-4 + union, rest mean | - | 4 0 0 1 1 0 0 0 / 0 |
| L48 | top-4 + union | ranks 5-8 | same / 4 |
| L46 | top-4 + union | ranks 5-6 (7-8 mean) | same / 2 |
| L36 | top-3 + union | ranks 4-6 (7-8 mean) | 3 0 0 1 1 0 0 0 / 3 |
| L48c | top-4 + union + resident ranks 5-8 (GPU) | non-resident ranks 5-8 | 4 0 0 1 1 4 1 0 / 4, res 112 |
| L36c | top-3 + union + resident ranks 4-6 (GPU) | non-resident ranks 4-6 | 3 0 0 1 1 3 1 0 / 3, res 112 |
| k3 | top-3 + union, rest mean (speed upper bound for K=3 late) | - | 3 0 0 1 1 0 0 0 / 0 |

## Decision rules (fixed before results)
- Speed per round: stall filter as robust_ms.py (requests with ms/cycle >= 100 dropped; filter-200 also reported), median of rounds.
- Liveness: every late point must show late requests in round 1, else the boot aborts (no silent no-op winners).
- Phase 2 (same boot, 3 more interleaved rounds with ref) only if k3 >= +5% over ref: L31 / L32 (K 3, LD 1 / 2) and the fastest
  late variant at A 0.6 / 0.4.
- Subset quality (7 chunks, agree MNBT 4, opt 0 1 3 0): ref + every live late variant >= 0.97 x ref speed (at least the 2 fastest).
- Full 41-chunk for the best: fastest live late variant faster than ref with subset KL x c <= 0.10 and worst domain x c <= 0.15,
  c = 0.0853 / same-boot subset ref. GO if >= +5% over the same-day reference and full KL <= 0.10, no domain > 0.15.
- Caveat to check: ref on hook_late carries ~3 gated no-op kernels per layer (late_sel, late pack, late wait); compare its
  ms/cycle with go2g fin (72.0) and the adapt chain's same-day hook_gpuopt points.

## Status
- 21:10Z code ready; chain run_late_chain.sh queued in tmux -L hlt (waits for ADAPT_ALL_DONE + free GPU). Log chain.log, ends LATE_ALL_DONE.

## Chain results 02:41:56Z (appended by run_late_chain.sh)
### Speed lt1 phase 1
| point | rounds | tok/s med (per round) | vs ref | tok/s med, filter 200 | dropped req/round | late live | committed/cycle | ms/cycle | MoE blocked ms/win | late blocked | main server ms | late server ms | late req/win | late experts/late win | server ms/win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 5 | 39.97 (39.8 / 40.3 / 40.0 / 40.5 / 39.5) | +0.0% | 39.97 | 0/0/0/0/0 | n | 2.868 | 71.8 | 9.76 | 0.00 | 0.626 | 0.000 | 0.0 | 0.00 | 26.3 |
| L48 | 5 | 32.52 (32.4 / 32.9 / 32.4 / 32.5 / 32.5) | -18.6% | 32.54 | 2/2/2/2/1 | y | 2.867 | 88.2 | 26.72 | 0.03 | 0.624 | 0.867 | 41.0 | 11.47 | 61.7 |
| L46 | 5 | 38.39 (37.9 / 38.4 / 38.6 / 38.0 / 38.7) | -4.0% | 38.39 | 0/0/0/0/0 | y | 2.846 | 74.0 | 11.79 | 0.03 | 0.626 | 0.461 | 41.0 | 5.74 | 45.2 |
| L36 | 5 | 38.30 (37.5 / 38.2 / 38.3 / 38.3 / 38.5) | -4.2% | 38.30 | 0/0/0/0/0 | y | 2.888 | 75.6 | 19.08 | 0.03 | 0.510 | 0.666 | 41.0 | 8.65 | 48.8 |
| L48c | 5 | 32.20 (32.2 / 32.2 / 32.2 / 32.0 / 32.2) | -19.4% | 32.26 | 2/2/2/2/2 | y | 2.829 | 87.9 | 1.25 | 0.03 | 0.625 | 0.453 | 40.8 | 5.51 | 44.9 |
| L36c | 5 | 36.88 (37.0 / 37.1 / 36.9 / 35.4 / 36.6) | -7.7% | 36.88 | 0/0/0/1/0 | y | 2.864 | 77.8 | 1.47 | 0.03 | 0.504 | 0.350 | 40.3 | 4.11 | 35.6 |
| k3 | 5 | 42.94 (42.9 / 42.9 / 43.3 / 42.8 / 43.0) | +7.4% | 42.94 | 0/0/0/0/0 | n | 2.861 | 66.6 | 10.02 | 0.00 | 0.510 | 0.000 | 0.0 | 0.00 | 21.4 |
### Speed lt1 phase 2
| point (phase 2, rounds 6+) | rounds | tok/s med (per round) | vs ref | committed | ms/cycle | MoE blocked ms/win | late blocked | late server ms | main server ms |
|---|---|---|---|---|---|---|---|---|---|
| ref | 3 | 39.17 (39.2 / 39.1 / 39.5) | +0.0% | 2.809 | 71.7 | 9.64 | 0.00 | 0.000 | 0.625 |
| L31 | 3 | 43.01 (43.0 / 42.7 / 43.2) | +9.8% | 2.892 | 66.9 | 9.97 | 0.03 | 0.264 | 0.501 |
| L32 | 3 | 42.40 (42.3 / 42.4 / 42.4) | +8.2% | 2.939 | 69.3 | 12.32 | 0.03 | 0.467 | 0.514 |
| L46_a06 | 3 | 39.07 (39.1 / 39.1 / 39.1) | -0.3% | 2.846 | 72.9 | 7.61 | 0.03 | 0.462 | 0.578 |
| L46_a04 | 3 | 36.30 (36.4 / 36.3 / 36.2) | -7.3% | 2.827 | 77.9 | 20.73 | 0.03 | 0.463 | 0.723 |
### Subset quality lq1
| pass | overall KL | worst domain | writing_chat | knowledge_qa | math | code | multilingual | instruction_following | long_context | dNLL | same_top | paired KL vs first | late layer-windows / picks / experts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 0.0667 | instruction_following 0.098 | 0.056 | 0.091 | 0.065 | 0.056 | 0.041 | 0.098 | 0.061 | +0.0202 | 0.918 | None | 0 / 0 / 0 |
| L31 | 0.0877 | long_context 0.131 | 0.081 | 0.114 | 0.082 | 0.063 | 0.040 | 0.103 | 0.131 | +0.0430 | 0.904 | 0.0418 | 144591 / 430227 / 405934 |
| L32 | 0.0768 | long_context 0.114 | 0.071 | 0.103 | 0.070 | 0.058 | 0.041 | 0.080 | 0.114 | +0.0384 | 0.912 | 0.0485 | 147057 / 898966 / 813164 |
| L46 | 0.0541 | knowledge_qa 0.084 | 0.048 | 0.084 | 0.056 | 0.047 | 0.034 | 0.054 | 0.055 | +0.0159 | 0.925 | 0.0398 | 147061 / 885667 / 811812 |
### Full quality lqf
| pass | overall KL | worst domain | writing_chat | knowledge_qa | math | code | multilingual | instruction_following | long_context | dNLL | same_top | paired KL vs first | late layer-windows / picks / experts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L32 | 0.0996 | instruction_following 0.137 | 0.058 | 0.129 | 0.081 | 0.081 | 0.106 | 0.137 | 0.106 | +0.0524 | 0.900 | None | 860394 / 5264811 / 4754350 |
### Decision
{
 "c": 1.278,
 "speed_ratio": {
  "L32": 1.0794,
  "k3": 1.0743,
  "ref": 1.0,
  "L46_a06": 0.9972,
  "L48": 0.8136,
  "L46": 0.9605,
  "L48c": 0.8056,
  "L31": 1.0944,
  "L36": 0.9582,
  "L36c": 0.9227,
  "L46_a04": 0.9282
 },
 "subset_kl_worst_live": {
  "ref": [
   0.06673680990934372,
   0.09753389656543732,
   false
  ],
  "L46": [
   0.054070569574832916,
   0.08437761664390564,
   true
  ],
  "L31": [
   0.08770493417978287,
   0.13097693026065826,
   true
  ],
  "L32": [
   0.0767853856086731,
   0.11410834640264511,
   true
  ]
 },
 "candidates": [
  [
   1.0793974980852694,
   "L32",
   "L32"
  ]
 ],
 "go_5pct": true
}