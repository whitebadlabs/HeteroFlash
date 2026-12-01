# HeteroFlash multistream decode speed (1/2/4 concurrent streams) + tool-eval on top-4: progress

Decision 2026-11-20: decode speed with 1, 2 and 4 concurrent streams for
A (reference: top-5 + union + mean stand-in, drop "5 0 0 1 1", ab "0.5 -1") and B (top-4 + union + mean stand-in,
"4 0 0 1 1", ab "0.5 -1"), then tool-eval-bench on the faster config.

## Setup (one boot, TAG ms, 04:22-05:59Z 11-21 UTC)
- Same as run_chat_server.sh (d6/chat best config): checkpoint full_iq2xxs_nvfp4attn_sd, KDA_HC 0, spec MTP-3, CUDA graphs,
  --kv-cache-memory-bytes 8181829386, port 8095, mean table expert_mean_imx5_x64.npy (rebuilt), Q4_K pool 112/layer;
  workstation `es` untouched. Two changes: `--max-num-seqs 4` (via EXTRA_ARGS; serve.sh hardcodes 1, EXTRA_ARGS comes later and
  wins) and HF_HOOK_DIR=hook_ms = copy of hook_mean whose ONLY change is the stats bucket "decode" = windows T <= 16
  (was T <= 4) so batch-2/4 windows are counted (compute path identical; ext name hf_drt_mean_ms).
- CUDA graph capture sizes with max-num-seqs 4: [1, 2, 4, 8, 16, 24, 32] -> T 4/8/16 windows are captured.
- Client bench/dualrt/multistream.py: 8 prompts (client.py's 4 chat prompts + first item of Hermes tool_calling,
  multi_turn, coding, prose), fixed order, split into batches of N started together; greedy, max_tokens 512, ignore_eos,
  SSE streaming with continuous usage. Per stream decode tok/s excludes TTFT; "total" = aggregate tok/s over the window
  where all N streams are decoding. Every point generates the same 8 x 512 tokens. All 4096 tokens per point reached.
- Protocol: 2 batch-1 anchors (frontier_point.sh, the old 15-request pool), warm-up (every point once), 3 interleaved
  rounds (r1 A1 B1 A2 B2 A4 B4, r2 reversed, r3 as r1). Stats: ms_agg.py (stats0/stats1 diffs), pooled by ms_table.py.
- Anchors: B 38.06 tok/s (iqs k4us 38.54; round trip 0.78 ms vs fit 0.768, ok). A 32.13 (iqs ref 34.7) but its round trip
  was 1.012 ms vs fit 0.872 (ratio 1.16, fails the 1.10 health gate): first point after the smoke test, workstation slow
  for that minute; every later A1 round was healthy (0.89 ms, ratio 1.02).

## Result: A 0.5 (as configured), mean of 3 rounds
Per decode window = one verify forward of the whole batch (42 MoE layers). Experts are per layer-window.
| config | streams | per-stream tok/s | total tok/s (r1, r2, r3) | TTFT s | committed/step | window ms | distinct experts U | GPU exp | workstation exp | ws calls/window | ws round trip ms | MoE blocked ms/window |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A top-5 | 1 | 34.75 | 34.75 (35.45, 34.74, 34.05) | 0.043 | 2.75 | 79 | 14.6 | 6.1 | 8.5 | 42 | 0.89 | 10.2 |
| A top-5 | 2 | 18.09 | 34.87 (35.05, 34.40, 35.15) | 0.108 | 2.71 | 150 | 26.6 | 11.9 | 14.6 | 42 | 1.50 | 1.8 |
| A top-5 | 4 | 6.34 | 24.51 (25.09, 24.28, 24.16) | 0.355 | 2.76 | 435 | 49.9 | 23.2 | 26.8 | 42 | 2.79 | 0.6 |
| B top-4 | 1 | 37.84 | 37.84 (38.44, 37.31, 37.76) | 0.048 | 2.80 | 74 | 11.8 | 4.8 | 7.0 | 42 | 0.79 | 11.2 |
| B top-4 | 2 | 20.40 | 39.58 (40.09, 39.33, 39.33) | 0.101 | 2.67 | 131 | 21.6 | 9.6 | 12.1 | 42 | 1.31 | 2.1 |
| B top-4 | 4 | 7.26 | 28.18 (27.97, 28.45, 28.11) | 0.345 | 2.69 | 370 | 41.1 | 19.0 | 22.2 | 42 | 2.41 | 0.65 |
(window ms = committed per step / per-stream tok/s. ws calls/window = mailbox requests: one per MoE layer per window at
every N; the request just carries more pairs: 13 -> 23 -> 47 (A), 11 -> 21 -> 41 (B).)

Reading: with the batch-1 balance rule (A 0.5) more streams buy almost nothing (N 2: +0-5% total) and N 4 is SLOWER in
total than one stream (-30% A, -26% B). The workstation is not the limit at N >= 2 (MoE blocked falls from ~10 ms to
0.6-2 ms per window); the Spark GPU expert kernel is.

## Why: the GPU Q4_K expert kernel cost grows with T, not just with experts
- q4k_moe (hook hf_drt.cu) runs in passes of KT = 4 tokens; each pass re-reads every GPU expert's weights and computes all
  4 tokens for every GPU expert of the window (gw = 0 for tokens not routed to it). GPU cost per layer ~ ceil(T/4) x
  GPU experts x ~94 us. Window size T = 4 x streams (MTP-3), so at N 4 the GPU does 4 passes over ~19-23 experts.
- Fit: window ms ~ 70 + ceil(T/4) x gpu_exp x 0.094 x 42: B N4 = 70 + 4 x 19.0 x 3.95 = 370 (measured 370); B N4 A 0.25
  = 70 + 4 x 8.9 x 3.95 = 211 (measured 220); B N1 at 74 is workstation-bound (blocked 11 ms) as before.
- The union grows almost linearly with streams (U 11.8 -> 21.6 -> 41.1 for B): different prompts share few experts per
  layer-window, so batching does not amortise expert reads on either side; the cap rule round(0.5 U - 1) then hands half
  of a 2-4x larger union to the GPU, multiplied by the pass count.
- The split path itself is fine for batch 2/4: T 8 and 16 stay on the split path (HF_SPLIT_MAXT 16, all mailbox/dense
  buffers sized 16, union drop kernel and assign handle T <= 16), CUDA graphs captured. No fallback in these runs
  (non-split mailbox requests 0, other-bucket waits 0).
- Real fallback risk (code reading, not hit here because prompts were prefix-cached, TTFT 0.04-0.35 s): any step with
  T > 16 (more than 4 streams, or a new request's prefill co-batched with running decodes) sends the WHOLE step,
  including the other streams' decode tokens, to the all-workstation chunk path, where drop_win (union rule) and
  mean_sub are skipped (plain drop, no stand-in). With max-num-seqs 4 and MTP-3, decode-only steps are exactly T <= 16.

## Follow-up on the same boot: balance rule A retuned for batch (not in the original plan; runtime knob only)
| point | rounds | per-stream tok/s | total tok/s | TTFT s | U | GPU exp | ws exp | round trip ms | MoE blocked ms/window |
|---|---|---|---|---|---|---|---|---|---|
| B N4 A 0.25 | 1 | 12.27 | 47.37 | 0.29 | 39.2 | 8.9 | 30.3 | 3.16 | 6.5 |
| B N4 A 0.10 | 2 | 12.52 | 49.27 (49.01, 49.53) | 0.29 | 40.8 | 3.1 | 37.7 | 3.75 | 100.5 |
| B N4 A 0 (all ws) | 1 | 11.48 | 44.67 | 0.30 | 40.1 | 0 | 40.1 | 4.02 | 163.9 |
| B N2 A 0.25 | 2 | 22.82 | 45.05 (44.88, 45.21) | 0.11 | 22.1 | 4.65 | 17.4 | 1.75 | 32.6 |
| B N2 A 0.15 | 1 | 21.16 | 41.82 | 0.11 | 22.3 | 2.35 | 19.9 | 1.95 | 59.1 |
| A N4 A 0.10 | 2 | 11.20 | 43.58 (43.90, 43.25) | 0.32 | 48.6 | 3.9 | 44.6 | 4.29 | 111.5 |
| A N2 A 0.25 | 2 | 20.40 | 39.81 (40.91, 38.70) | 0.11 | 26.8 | 5.8 | 21.0 | 2.02 | 35.4 |
Reading: moving most experts to the workstation at batch > 1 restores scaling: B 37.8 (N1) -> 45.0 (N2, +19%) -> 49.3
(N4, +30%) total tok/s; per-stream drops to 22.8 / 12.5. The workstation handles a bigger window well (round trip 0.79 ms
for 7 experts x 4 tokens vs 3.75 ms for 38 experts x 16 tokens = ~0.1 ms per expert-window, sublinear in tokens), while the
GPU kernel is linear in passes. At N4 A 0.10 the workstation is now the limit (blocked 100 ms/window) and at A 0.25 the
GPU is (blocked 6.5): the optimum lies between (~0.15-0.2), i.e. ~50 tok/s total at 4 streams is the current ceiling.
These are 1-2 round points, same boot, not interleaved with the main rounds.

## Tool-eval-bench on B (top-4)
Separate max-num-seqs 1 boot (TAG mst, 05:59-06:44Z) with hook_mean, x64 table, "4 0 0 1 1", A 0.5;
llm_decode_bench.py --tool-eval (tool-eval-bench 2.7.1.dev14 pinned, leaderboard settings: hardmode, seed 42, temperature 0,
parallel 4, max turns 30, timeout 600 s), same command and server settings as results/2026-11-19-llmbench lb_best.
| config | score | points | rating | deployability | categories that moved vs top-5 |
|---|---|---|---|---|---|
| B top-4 + union + mean (x64 table) | 89/100 | 163/184 | Good | 64 | G 6/6 (+2), L 8/8 (+1), I 18/20 (-2), P hard mode 34/46 (-4) |
| A top-5 + union + mean (11-19, old table) | 90/100 | 166/184 | Excellent | 65 | - |
| baseline all 8 experts, FP8 (11-19) | 89/100 | - | Good | - | - |
Reading: top-4 scores 89, one point under top-5 (90) and equal to the all-experts baseline (89); the 1-point gap is within
the run-to-run noise the README noted for parallel 4 (3 points out of 184; changes spread both ways across categories).
Fails/partials: TC-11 p, TC-43, TC-51, TC-62, TC-68, TC-71, TC-75 p, TC-85, TC-88, TC-89, TC-90 p, TC-92 (TC-51/85/92 also
failed on top-5; new safety warnings TC-71 ambiguous recipient, TC-89 told the user the invoice was paid). Run took 28 min.
Files: tooleval_B/ (tooleval.log, benchmark_results.json, benchmark_results.tool-eval/ with every conversation,
stats0/1, serve.log, boot.log).

## Caveats
- One boot for all speed numbers; boot-to-boot variation ~5% (EXL3 study). Anchor A unhealthy (see setup).
- ignore_eos keeps every stream at 512 tokens; the tool_calling prompt finished its tool call early and kept generating
  past the end of turn (finish_reason tool_calls, 512 tokens), so its acceptance is not representative of real chat.
- Prompts were prefix-cached after warm-up (TTFT is mostly queueing/first step, not prefill); real new-prompt traffic
  at N > 1 would also hit the T > 16 all-workstation path during prefills.
- hook_ms labels the decode counter "mailbox_decode_T<=4" but counts T <= 16 windows.
- The A retune does not change quality: A only moves experts between the GPU and the workstation (same Q4_K bytes on both,
  fp32 vs q8_K activation rounding only; dq1 showed placement does not change quality).

## Files
bench/dualrt/multistream.py (client), ms_agg.py, ms_table.py, run_multistream.sh, run_ms_asweep.sh, run_ms_tooleval.sh,
hook_ms/ (stats-bucket copy of hook_mean). This dir: ms_points.log, ms_asweep.log, ms_asweep2.log, ms_table.jsonl,
ms_*_client.jsonl / _stats0.json / _stats1.json / _agg.json per point, ms_anchor{A,B}_*, ms_serve.log, ms.log,
tooleval_B/ (tool-eval run).
