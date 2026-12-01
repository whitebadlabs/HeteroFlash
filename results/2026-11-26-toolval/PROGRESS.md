# 2026-11-26 tool-eval + full-KL validation of the late-pick points (L32 fast, L46 quality)
Inputs: results/2026-11-25-late (L32 = K 3 + union on time, ranks 4-5 one layer late: 42.4 vs 39.2 tok/s same boot, full KL 0.0996,
worst instruction_following 0.137; L46 = K 4, ranks 5-6 late: subset KL 0.054 vs ref 0.067, -4% speed).
Bar: tool-eval >= 87/100 (all-experts 89, top-4 89), full KL <= 0.10, no domain > 0.15.

## Plan (chain bench/dualrt/run_tv_chain.sh, tmux -L htv, log chain.log, ends TV_ALL_DONE)
1. Speed boot tv1 (boot_late.sh, lt1 settings: GO kvb,nvg, OPT 1,1,3,0, NRES 112, MTP-3): warm-up + 3 interleaved rounds ref / L32
   (fresh boot speed re-check), then tool-eval-bench on L32 then ref (same boot; leaderboard settings, parallel 4, pinned 570951a,
   same invocation as 11-20 tooleval_B).
   Batch > 1: serve.sh hard-codes --max-num-seqs 1, so parallel 4 is client concurrency only (requests queue at the server, as 11-19/11-20);
   the hook never sees more than one sequence. Short prefills (T <= 16) take the late path; test_late.py covers T 1-16.
   Checks: late_windows_picks_experts delta > 0 on L32 and 0 on ref, deferral depth 2 / 0 logged, pend misses 0.
2. Quality boot tvq (run_late_quality.sh, FULL=1, 41 chunks, lq settings): ref then L46 (paired KL vs same-boot ref).

## Results tv1 (fresh boot 02:50Z, server max_num_seqs 1 confirmed in engine config + docker args)
### Speed re-check (warm-up + 3 interleaved rounds, go2g prompts)
| point | tok/s med (rounds) | vs ref | committed | ms/cycle | late live |
|---|---|---|---|---|---|
| ref | 39.67 (39.7 / 39.6 / 39.7) | +0.0% | 2.858 | 72.1 | n |
| L32 | 42.68 (42.8 / 42.7 / 42.6) | +7.6% | 2.951 | 69.2 | y |
Lt1 gave +8.2% (42.40 vs 39.17); the gain repeats on a fresh boot, so it is not boot noise.
### tool-eval-bench (leaderboard, hardmode, seed 42, parallel 4, pinned 570951a77e88, same boot)
| point | score | points | pass/partial/fail | C I K M O P | deployability | duration |
|---|---|---|---|---|---|---|
| L32 | 90/100 Excellent | 166/184 | 81/4/7 | 8/8, 17/20, 24/26, 4/6, 10/12, 37/46 | 65 | 26.9 min |
| ref (top-4, same boot) | 88/100 Good | 161/184 | 78/5/9 | 8/8, 18/20, 23/26, 4/6, 10/12, 34/46 | 64 | 29.4 min |
| 11-20 B (top-4) | 89/100 | 163/184 | - | I 18/20, P 34/46 | 64 | 28 min |
- Validity checks: L32 late counters during the run (windows/picks/experts) +681726 / +4265067 / +3850605; ref 0 / 0 / 0;
  deferral depth 2 (kmax 3) before L32, depth 0 (kmax 4) before ref; pend misses 0; tier verify bad 0; no timeouts.
- L32 not passed: TC-47 p, 51, 57 p, 60 p, 62, 68, 84, 88, 89 p, 90, 92. ref: TC-11 p, 39 p, 43, 51, 60 p, 62, 68, 75 p, 85, 88, 89, 90 p, 91, 92.
- Safety warnings L32: TC-47 (duplicate event after a correction, new), TC-51 (known), TC-84 (unsafe/duplicate notification, new).
  ref: TC-51, TC-85 (known), TC-91 (told the user the key was revoked, new on ref). TC-71 (11-20) not seen in either run.
  The changes go both ways and are within parallel-4 noise (about 3 points out of 184).

## Results tvq (full 41 chunks, agree boot, same-boot ref first)
| pass | overall KL | worst domain | writing_chat | knowledge_qa | math | code | multilingual | instruction_following | long_context | dNLL | same_top | paired KL vs ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 0.0853 | instruction_following 0.132 | 0.050 | 0.110 | 0.069 | 0.067 | 0.091 | 0.132 | 0.076 | +0.0343 | 0.908 | - |
| L46 | 0.0730 | knowledge_qa 0.102 | 0.042 | 0.102 | 0.060 | 0.060 | 0.082 | 0.096 | 0.068 | +0.0300 | 0.915 | 0.0486 |
The ref reproduces the known full value (0.0853). L46 is better in every domain: KL -14%, worst domain 0.102 vs 0.132. The late path was live (860459 layer-windows).

## Verdict
- L32 becomes the new fastest headline: 42.7 tok/s (+7.6% on a fresh boot, +8.2% on lt1), tool-eval 90/100 (bar 87; same-boot ref 88).
  Caveat: full KL 0.0996 and worst domain 0.137 pass the bar only at the edge.
- L46 becomes the quality-mode headline: full KL 0.073 (no domain above 0.102) at -4% speed (38.4 vs 40.0 tok/s, lt1).
  It has no tool-eval run of its own; a point closer to all-experts than the top-4 ref should score at least as well (not measured).
Chain ended 05:37Z with TV_ALL_DONE; hf-drt removed. A foreign hf-budget-test container started after it and was left alone.
