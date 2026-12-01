# 2026-11-24 CPU-bottleneck diagnostics (report "CPU expert speedups for HeteroFlash", ranked diagnostics 1-4)
workstation side raw data + PROGRESS: /data/ws/diag/ (rdbw.c, stream_run1.txt, pingpong.txt, es_idle/, es_decode/).
es untouched (pid 534745), page cache Cached >= 233 GB throughout. Order: diag 2 + 3 (ping-pong) with Spark idle, then diag 1 boot, then diag 4 boot.

## Diag 1: decode on the best config (boot_trunc.sh dg1 = trs config; drop "4 0 0 1 1 0 0 0", ab "0.5 -1", full pool 112/layer, MTP-3)
run_dg1.sh: warm-up + 3 rounds (essay, chat, hermes) via frontier_point.sh + waits.py; workstation sampled in round 2.
| round | tok/s | committed/cycle | ms/cycle | rt ms | server ms | MoE blocked ms/cycle | dense blocked | cpu experts/layer-win | ceiling tok/s (all waits hidden) |
|---|---|---|---|---|---|---|---|---|---|
| r1 | 36.95 | 2.819 | 76.3 | 0.773 | 0.629 | 10.65 | 0.50 | 7.03 | 43.0 |
| r2 | 36.92 | 2.821 | 76.4 | 0.775 | 0.631 | 10.69 | 0.50 | 7.03 | 43.0 |
| r3 | 37.09 | 2.829 | 76.3 | 0.774 | 0.630 | 10.69 | 0.51 | 7.03 | 43.2 |
Per layer-window: GPU blocked 0.254 ms of the 0.774 ms round trip (33%); 0.52 ms of GPU work overlaps it; zero-wait share 1.5%.
Per cycle: 42 MoE round trips (serial floor 32.5 ms) + ~4.05 lm_head dense requests (server 1.10 ms, relay 1.43 ms each).
GPU idles 10.7 + 0.5 = 11.2 ms of 76.4 ms (14.6%) waiting for the workstation.
es duty (hook timings): (42 x 0.630 + 4.05 x 1.104) / 76.4 = 40%; perf: ~30% kernel + 5% in-layer barrier, 56% idle spin.
Placement: 32 workers pinned 8 per CCD, all 4 CCDs, no migrations.
Same launch args as trs (2026-11-23); ms/cycle identical (76.3 vs 76.6) but acceptance lower (2.82 vs 2.96 committed/cycle,
essay 2.54 vs 3.08) -> 37.0 vs 38.7 tok/s. Generation-path variance, not a timing change.

## Diag 3: wire vs compute (round trip 0.774 ms)
server_us (es: after full request read -> before reply write) 0.630 ms = 81%; relay - server 0.144 ms = 19%.
Ping-pong (link_pingpong.c, busy=1 = es mode) at the real ~32 KB each way: 91.5 us p50 -> ~52 us of the 144 is Spark-side
pack/mailbox/poll + es read, not wire. See workstation PROGRESS for the full table.
Lever sizing (all savings act through GPU-blocked time, 0.254 ms/layer, zero-wait share 1.5%, so 1:1 on the cycle):
- 100GbE: 32 KB x 2 serialisation 54 us -> ~5 us, saves ~50-55 us/RT x 42 = ~2.3 ms + <= 0.5 ms lm_head (559 KB reply) = ~2.5-3 ms/cycle (~3-4%), not ~7.
- FP8 wire activations (halve 32 KB each way): ~27 us/RT = ~1.1 ms/cycle (~1.5%), KL check needed.
- Busy-poll: already on (flags 3, es SO_BUSY_POLL 50); spent.
- Cap: hiding ALL MoE + dense waits = 64.9 ms/cycle = 43 tok/s at current acceptance. CPU kernel speed beyond that only pays if
  the A/B balance is re-tuned to send more experts to the workstation.

## Diag 4: routing floor, full 41-chunk eval, one agree boot (run_dg4_quality.sh = run_trunc_quality.sh with FO here; TAG dg4)
NRES 0 ceiling boot, x64 mean table, checkpoint full_iq2xxs_nvfp4attn_sd, KL vs Q8 base_q8_0_bal.kld.
top4 = "4 0 0 1 1 0 0 0" (union + mean stand-in), top8 = "8 0 0 1 1 0 0 0" (serve log "kmax 8"; 0 mean picks; 22.4 CPU experts/layer-window).
| domain | top-4 + union + mean | top-8 | floor (diff) | floor share | same_top 4 / 8 |
|---|---|---|---|---|---|
| writing_chat | 0.0503 | 0.0251 | 0.0252 | 50% | 0.915 / 0.941 |
| knowledge_qa | 0.1098 | 0.0631 | 0.0467 | 43% | 0.916 / 0.939 |
| math | 0.0684 | 0.0375 | 0.0309 | 45% | 0.918 / 0.940 |
| code | 0.0662 | 0.0470 | 0.0192 | 29% | 0.956 / 0.965 |
| multilingual | 0.0917 | 0.0497 | 0.0421 | 46% | 0.900 / 0.925 |
| instruction_following | 0.1336 | 0.0662 | 0.0674 | 50% | 0.858 / 0.899 |
| long_context | 0.0774 | 0.0407 | 0.0367 | 47% | 0.893 / 0.925 |
| overall | 0.0856 | 0.0472 | 0.0383 | 45% | 0.908 / 0.933 |
top-4 reproduces 2026-11-23 tqf ref bit-exactly (0.08555). Paired KL top8 vs top4 0.0665. dnll 0.0330 -> 0.0185.
=> Routing costs 0.038 KL (45%); the format/quant floor at top-8 is 0.047. Spark left free (no containers, no hfd tmux).
