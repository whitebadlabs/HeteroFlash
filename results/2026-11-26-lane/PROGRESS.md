# 2026-11-26 late lane: a second network lane for late weak picks
Goal: late weak picks (hook_late, 11-25) share ONE relay/TCP stream with the main per-layer requests (main L, late L, main L+1 in
order), so late server time only hides between L's reply and L+1's request. Give late requests their own lane, served at lower
priority on the workstation, without slowing the main lane.

## Measured before the design (workstation, expert_server bench mode, Q4_K experts, 1 token)
| config | 8 experts (main-like) | 6 experts (late-like) |
|---|---|---|
| 32 threads alone | 535 us | 427 us |
| 24 threads (CCDs 0-2) alone | 674 us | - |
| 16 threads alone | 987 us | - |
| 8 threads (CCD 3) alone | - | 1438 us |
| 24 + 8 concurrently (disjoint CCDs) | 677 us | 1482 us |
| 32 + 32 on SMT siblings concurrently | 803 us (mean) | 746 us |
- Expert GEMV scales with cores up to 32 (~60 GB/s per CCD link, ~211 GB/s at 32 threads): a 24/8 split costs main +26% and makes a
  6-expert late request 1.44 ms (too slow for its one-layer deadline); SMT siblings slow main +50%. So: NO separate thread team.
- Design chosen: yield-to-main on the SAME 32-thread team (v6 below). The lane's gains are (1) the late request is already on the
  server when main L finishes (its ~0.15 ms relay/network round trip overlaps main L), (2) a main L+1 request preempts late work
  (waits at most one chunk) instead of queueing behind a whole late request on the Spark relay.

## Server: expert_server_gguf_v6 (workstation /data/ws/dualrt/expert_server_gguf_v6, source .c next to it; v5 untouched)
- v5.c rebuilt = byte-identical to the v5 binary (source confirmed). v6 = v5 + optional late lane (env HF_LATE_PORT=47202); main-lane
  code path textually unchanged (same run_layer_t, same pragmas, 32 threads); without HF_LATE_PORT it is v5.
- Late lane (final v6, sha256 d3670b6a...): second listener, NO extra thread: while the main thread waits for the next main-lane
  byte (or a main connection) it polls the late socket (non-blocking) and runs a late job as ONE parallel region of small dynamically
  scheduled items (HF_LATE_ITEM_ROWS, default 32 rows: gate/up rows over flattened (expert,row), SiLU per (expert,token), down rows);
  thread 0 checks the main socket after each of its items (consuming 0x00 keep-alives), and on main-lane work every thread stops at
  its next item boundary (main waits ~one item, ~20 us); progress is kept and resumed. Each row is computed by one thread with the
  same kernels and per-element order as run_layer_t -> bit-identical. Late reply "us" = compute time (comparable with main "us").
- Iterations (late-shaped requests T=4 from the Spark, server us, late lane / same request on the main lane):
  | v6 variant | 6 pairs | 13 pairs |
  |---|---|---|
  | I/O thread + condvar, 4.6 MB static chunks (us = wall) | 1.23-1.42x | 1.38-1.44x |
  | main-thread polling, 4.6 MB static chunks (us = compute) | 1.27-1.33x | 1.33-1.34x |
  | polling + one preemptible region, 16-row items | 1.04x | 1.08x |
  | same, 32-row items (chosen) | 1.01-1.02x | 1.04x |
  | same, 64-row items | 1.01x | 1.03x |
  (static chunks: ~19 parallel regions per job, ~7 us each; the I/O-thread variant also paid wake-ups on cores shared with spinning
  OMP workers. Note: with OMP_WAIT_POLICY=active the 32 workers keep spinning for a long time after the last request (v5 too).)
- Checks (re-run on every v6 variant above; test_v6.py, 240 seeded requests: layers 0-42, T 1/2/3/4/16, 1-8 picks/token, flags 0/4/5/7/3 incl. busy-poll + heartbeat,
  leading keep-alive bytes, 20 dense HFD1 requests; golden = replies of the live v5):
  | check | result |
  |---|---|
  | v5 replay vs its own golden | 240/240 identical |
  | v6 (lane on) main lane vs v5 golden | 240/240 identical |
  | v6 late lane vs v5 main-lane golden (220 HFX1) | 220/220 identical |
  | main 6 passes + late 5 passes at the same time (separate processes) | all identical |
  | same with HF_LATE_CHUNK_KB=64 (max interleaving) | all identical |
  | v6 without HF_LATE_PORT vs v5 golden (first variant) | 240/240 identical |
  | main-lane latency from the Spark, idle vs late lane hammered | server 1.33/1.34 ms vs 1.31/1.33 ms; RTT median 1.62-1.68 vs 1.61-1.63 ms |
  (one in-process Python thread test starved its own late thread via the GIL; re-run as separate processes, no starvation.)

## Spark: bench/dualrt/hook_lane (copy of hook_late, extension hf_drt_lane)
- HF_SPLIT_LANE_PORT=47202: mb_init opens a second connection + second relay thread serving decode late slots (slot % 8 == 1 and
  no 0x100 prefill bit) on it; the main relay serves the rest. Per-slot claim (CAS on the request sequence) -> each request served once
  even while the run-time switch flips. drt_defer.req "none LD LANE" (LANE 0 = hook_late single-lane order, same boot). Late-lane
  requests drop the heartbeat flag. Stats lane_conn_on_req_us. CUDA graphs unchanged (switch is host-side).
- test_lane.py (GPU container): late_sel 3000 windows vs reference; decode late request on the lane server, main L / L+1 on the main
  server, heartbeat bit cleared on the lane; lane off = old order; prefill chunk 1 stays on the main lane; CUDA-graph replays with late
  flag and lane switch flipped; counters. Result: all_ok true (test_lane.out).
- Scripts: boot_lane.sh, lane_point.sh, run_lane_speed.sh, run_lane_quality.sh, lane_agg.py, lane_decide.py, run_lane_unit.sh,
  run_lane_chain.sh, serve_lane.sh / serve_hold_lane.sh (= serve*.sh + FOREIGN_OK: tolerate a light foreign container).

## es (workstation tmux -L hfrt session es)
- v5 launch saved verbatim: srvtest/v5_launch_cmd.txt (cwd /data/ws/runtime-v1; env HF_DENSE_PACK, HF_BIND=$WS_IP,
  OMP_NUM_THREADS=32, OMP_PLACES=cores, OMP_PROC_BIND=close, OMP_WAIT_POLICY=active; tee es_d2.log, backup es_d2.log.bak-20261126).
- es restarted as v6 at 14:11Z, final v6 at 14:31Z (after a v5 restore drill at 14:31Z: es_swap.sh v5, golden replay 240/240,
  back to v6) (same cwd/env + HF_LATE_PORT=47202, log es_d3.log) by /data/ws/lane/es_swap.sh;
  in-situ from the Spark: main 47201 and late 47202 both identical to the v5 golden. Page cache 232 GB.
- End state rule: keep v6 only if lane_decide.py keep_v6 (in-situ identity + same-boot ref main server ms <= 1.05 x 0.626 and

## Measurement plan (fixed before results)
- Speed boot ln1 (hook_lane, same boot, warm-up + 5 interleaved rounds, go2g prompts essay/chat/hermes; stall filter as lt1):
  ref (top-4, lane on), refs (top-4, lane off), L32s / L32 (top-3 + ranks 4-5 late, lane off / on), L46s / L46 (top-4 + ranks 5-6),
  L36 (top-3 + ranks 4-6 late, lane), L48 (top-4 + ranks 5-8 late, lane).
- Subset quality lnq (7 chunks): L46s (paired base), L46, ref, L36, L48. Full 41-chunk lnf for the best new fast candidate within the
  subset-estimated bar (KL x c <= 0.10, worst x c <= 0.15, c = 0.0853 / same-boot subset ref).
- Go rule: adopt if (a) L46 >= 0.99 x same-boot top-4 (max of ref, refs), or (b) a new variant >= 1.03 x same-boot L32 (max of
  L32, L32s) with full KL <= 0.10 and no domain > 0.15.

## Status
  spark_done, then keeps v6 or restores v5 (lane_decision.json keep_v6) and appends LANE_ALL_DONE to chain.log.
- Foreign container rq_eval (CPU-only requant eval, nice 19, ~4-6 cores, 3 GB) started 14:09Z on the Spark; the chain waits while a
  foreign container uses > 100% CPU or > 8 GiB (it would perturb timing). Its own watchdog stops it when another container or GPU
  process appears; it should finish by itself in ~45 min (6 layers x ~7.5 min).

## Interim: speed boot ln1 round 1 only (16:17-16:31Z, hand-copied; the 5-round medians follow in "Chain results")
| point | tok/s | ms/cycle | MoE blocked ms/win | late blocked ms/win | main server ms | late server ms | main rt ms | late rt ms | lane req/win |
|---|---|---|---|---|---|---|---|---|---|
| ref (lane on) | 39.91 | 71.83 | 9.69 | 0.00 | 0.625 | - | 0.767 | - | 0 |
| refs (lane off) | 39.84 | 71.97 | 9.53 | 0.00 | 0.624 | - | 0.766 | - | 0 |
| L32s | 42.80 | 69.06 | 11.90 | 0.03 | 0.509 | 0.461 | 0.650 | 0.609 | 0 |
| L32 (lane) | 44.16 | 67.48 | 10.40 | 0.03 | 0.514 | 0.446 | 0.660 | 1.183 | 41 |
| L46s | 38.09 | 73.83 | 11.67 | 0.03 | 0.625 | 0.458 | 0.766 | 0.605 | 0 |
| L46 (lane) | 38.69 | 72.84 | 10.41 | 0.03 | 0.633 | 0.442 | 0.781 | 1.304 | 41 |
| L36 (lane) | 40.10 | 72.14 | 11.90 | 3.63 | 0.514 | 0.652 | 0.690 | 1.378 | 41 |
| L48 (lane) | 33.11 | 86.68 | 12.55 | 12.58 | 0.633 | 0.844 | 0.819 | 1.747 | 41 |
- v6 + hook_lane ref = the 11-25 v5 ref (39.97 tok/s, 71.8 ms/cycle, 0.626 ms main server): no scaffolding cost; lane off = on for ref.
- Round 1: the lane helps L32 (+3.2%) and L46 (+1.6%), but L46 is still about -3% vs top-4. L36 and L48 now block on the late
  result itself (late blocked 3.6 / 12.6 ms/window): the CPU work does not fit in one layer. Late rt on the lane includes queueing
  behind main. Preemption costs main about +0.01-0.05 ms rt. The final decision uses the 5-round medians.
