# 2026-11-26 gpuq: fastest HeteroFlash setting that matches the two-GPU EXL3 control's quality
Goal: one README line "matches 2-GPU quality at X tok/s".

## Bar (fixed before results)
Full 41-chunk balanced eval vs the Q8 proxy (base_q8_0_bal.kld), control = results/2026-11-08-balanced-eval/control_exl3_3.5bpw.json
(KL 0.0423, dNLL +0.01482, top-1 93.97%). Inside the bar = KL <= 0.042 AND dNLL <= +0.0148 AND top-1 >= 94.0% (task wording;
the exact control values are 0.0423 / +0.01482 / 93.97%, so a point at 93.97-93.99% top-1 ties the control and is reported as such).

## Design
- Why FP8 attention: today's stack (SD checkpoint full_iq2xxs_nvfp4attn_sd = NVFP4 attention + shared + dense) is 0.047 KL at top-8
  (results/2026-11-24-diag dg4, full), already outside the bar. The FP8 checkpoint full_iq2xxs_fp8 (FP8 attention + shared + dense)
  was 0.038 at top-7 / 0.030 at top-7 + late 8th (11-18 dq2, full, older hook), so the match needs it.
- Stack for the FP8 boots = today's newest hooks: hook_lane (union-aware window reuse, x64 mean stand-in, late weak picks, second
  network lane if the lane chain kept expert server v6), A 0.5 B -1, NRES 112, MTP-3, KDA_HC 0, KV pinned, parallel tier kernel
  (opt[0]=1), kv_b absorb MXFP8 rgemv (GO=kvb, opt[1]=1). Not applicable on FP8: nvg (KDA NVFP4 rgemv; the FP8 checkpoint has no
  NVFP4 KDA projections and the hook would wait for the NVFP4 stash), eh off (as in the final gpuopt config). kvb MXFP8 cost is
  measured on FP8 (k8 vs k8kvb0 = BF16 rgemv, lossless).
- Scripts (copies, nothing running edited): boot_gpuq.sh (boot_lane.sh + CKPT, NOLANE), run_gpuq_speed.sh, run_gpuq_quality.sh,
  gpuq_decide.py, run_gpuq_chain.sh (tmux -L hgq gqchain on the Spark; log chain.log; ends GQ_ALL_DONE).
- Sequencing: waits for LANE_ALL_DONE of the lane chain; lane on for late points iff lane_decision.json keep_v6, else NOLANE=1 (v5
  es has no late port). es on the workstation is used as left, never restarted.

## Settings (DROP = "K 0 0 1 1 0 0 0" = top-K + union + mean stand-in; LD = late picks = ranks K+1..K+LD one layer late)
| name | checkpoint | on time | late | rest |
|---|---|---|---|---|
| k8 | FP8 | top-8 | - | - |
| k7m | FP8 | top-7 + union | - | 8th = mean |
| k7L1 | FP8 | top-7 + union | rank 8 | - |
| k6L2 | FP8 | top-6 + union | ranks 7-8 | - |
| k5L3 | FP8 | top-5 + union | ranks 6-8 | - |
| L32f | FP8 | top-3 + union | ranks 4-5 | 6-8 mean (today's fast point, on FP8: speed anchor only) |
| k8n | SD (NVFP4 attn) | top-8 | - | - (quality = dg4 top-8 full 0.0472, reused: same checkpoint, top-8 has no stand-in/late) |
| L32n | SD | top-3 + union | ranks 4-5 | today's top-3 + 2 late anchor (ln1 L32 = 44.07 tok/s) |

## Measurement plan
1. gqs: subset quality boot (7 chunks 0,6,..,36; agree, MNBT 4, NRES 0): k8 (paired base), k7L1, k6L2, k5L3, k7m, k8kvb0.
2. gs1: FP8 speed boot, same boot, warm-up + 4 interleaved rounds (essay/chat/hermes, stall filter as lane_agg): k8, k7m, k7L1,
   k6L2, k5L3, L32f. tok/s median of rounds, ms/cycle, committed/cycle.
3. gs2: SD speed boot, warm-up + 4 rounds: k8n, L32n (anchor vs ln1 L32 44.07).
4. gqf: full 41-chunk FP8 passes chosen by gpuq_decide.py full (rule below), then gpuq_decide.py final.

## Decision rule (fixed before results)
- Full estimate from subset with the 11-18 FP8 k7 calibration (dq1 subset -> dq2 full: 0.027 -> 0.0378, +0.0071 -> +0.0096,
  95.2% -> 94.0%): KL x 1.40, dNLL x 1.35, top-1 - 1.2 pt. Predicted inside = all three estimates inside the bar.
- Full passes (max 3): (1) fastest (gs1 median) predicted-inside candidate; (2) next-slower predicted-inside (k8 if none) as the
  fallback; (3) fastest candidate faster than (1) with estimated KL <= 0.050 (boundary probe). If none predicted inside: k8 + the
  two lowest-estimate candidates.
- Answer = fastest setting whose FULL eval is inside all three; also report a faster full-evaluated point that misses only top-1 by
  <= 0.2 pt ("by a hair").

- Sanity gate after the subset boot: k8 subset must reproduce the 11-18 FP8 ref_k8 subset (0.018 / +0.0056 / 95.8%): KL <= 0.024 and
  top-1 >= 95.0%, else the chain stops (the x1.40 calibration would be invalid).
- Boot fallback (speed, FP8): the SD speed boot ln1 had only 2.9 GB cuda free after load and FP8 weights are ~3.3 GB larger; if gps1
  does not boot, retry once with pinned KV 4.9 GB instead of 8.18 GB (KV size does not change decode speed at these lengths).
- Tags (unused before): gpqs (subset), gps1 (FP8 speed), gps2 (SD speed), gpqf (full).

## Status
- 17:40Z chain launched (tmux -L hgq gqchain), waiting for LANE_ALL_DONE.
- ~18:48Z power outage killed everything (the lane chain never wrote LANE_ALL_DONE; lnf full boot died, its hf-drt container exited 255).

## Relaunch after the outage (written before any gpuq result)
- State: Spark rebooted, GPU free (whisper only). workstation es restarted as v6 (tmux -L hfrt es, main 47201 + late 47202, page cache warm
  ~175 GB); used as is, not restarted. The exited lnf container was renamed hf-drt-lnf-dead (not deleted; its log saved as
  dead_hf-drt_lnf_serve.log) because every script here uses the name hf-drt and removes it.
- Chain: bench/dualrt/run_gpuq_chain2.sh (tmux -L hgq session gqchain2; log chain.log append-only; ends GQ_ALL_DONE via EXIT trap).
  Relaunch command (safe any time, skips finished work):
  tmux -L hgq new -d -s gqchain2 "bash /data/heteroflash/repo/bench/dualrt/run_gpuq_chain2.sh > /data/heteroflash/repo/results/2026-11-26-gpuq/chain2.out 2>&1"
- Rule changes vs the plan above:
  1. no LANE_ALL_DONE wait; lane on (LANE=1, NOLANE=0) iff late port 47202 answers (lane_decision.json was never written).
  2. order: gps2 (SD anchor, k8n + L32n) first, then gpqs, gps1, gpqf. Anchor check: L32n vs ln1 L32 44.07 tok/s / 67.5 ms/cycle;
     > ~3% off means post-reboot host/network/cache state differs (logged, diffed by hand).
  3. resumable: speed boots skipped if TAG_table.json exists (a partial boot is redone whole, rounds never mix boots); quality passes
     skipped if q_TAG_NAME_vs_q8_bal.json is valid JSON (run_gpuq_quality.sh patched; original saved as run_gpuq_quality.sh.orig);
     full picks reused from gpuq_decide_full.json.
  4. sanity gate failure is logged and the chain continues (the full evals decide; the x1.40 estimate is then flagged untrusted).
  5. if gps1 fails twice, gpuq_decide.py orders candidates by fewer on-time experts = faster (proxy_speed in the json).
  6. if no first-round full pass is inside the bar: second full boot (gpuq_decide.py full2) with the not-yet-full candidates fastest
     first, k8 last, STOP_INSIDE=1 (stops after the first pass inside). gpqf timeout 300m per boot.
- 21:5xZ (after gps2, gpqs and 2 of 4 gps1 rounds; before any full pass), two changes, originals kept as *.orig in this folder:
  a. lane_agg.py stall filter: fixed "request ms/cycle < 100" dropped EVERY request of the FP8 top-8/top-7 points (genuine ~102-108
     ms/cycle) -> tok_s None. Now max(100, 1.4 x the run's median request ms/cycle): identical for ~70 ms points (ln1, L32n/L32f), only
     slow points change. table() refreshes every round with it; gps2_table.md regenerated (k8n 31.10 -> 31.15, L32n unchanged 43.42).
  b. gpuq_decide.py full: pass 4 = fastest not-picked candidate faster than pass 1 whose estimate misses ONLY top-1 by <= 0.2 pt
     (the brief's "closest point even if top-1 misses by a hair"; here k6L2, est 0.0345 / +0.0044 / 93.91%). 4 passes fit the 300m timeout.

## Chain results 02:02:06Z (appended by run_gpuq_chain2.sh)
lane: es v6 (restarted after the outage); late port 47202 probe=1 -> NOLANE=0, late points LANE=1
### Speed gps2 (NVFP4-attn SD ckpt, anchor vs ln1 L32 44.07 tok/s / 67.5 ms/cycle)
| point | rounds | tok/s med (per round) | vs ref | tok/s med, filter 200 | dropped req/round | late live | committed/cycle | ms/cycle | MoE blocked ms/win | late blocked | main server ms | late server ms | late req/win | late experts/late win | server ms/win | lane req/win | main rt ms | late rt ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k8n | 4 | 31.15 (30.9 / 31.4 / 31.0 / 31.3) | +0.0% | 31.15 | 0/0/0/0 | n | 2.838 | 91.1 | 8.01 | 0.00 | 1.062 | 0.000 | 0.0 | 0.00 | 44.6 | 0.0 | 1.205 | 0.000 |
| L32n | 4 | 43.42 (43.1 / 43.5 / 43.3 / 43.5) | +39.4% | 43.42 | 0/0/0/0 | y | 2.886 | 66.5 | 10.21 | 0.03 | 0.508 | 0.445 | 41.0 | 5.74 | 39.6 | 41.0 | 0.655 | 1.179 |
### Subset quality gpqs (7 chunks, FP8 ckpt; paired KL vs k8)
| pass | overall KL | worst domain | writing_chat | knowledge_qa | math | code | multilingual | instruction_following | long_context | dNLL | same_top | paired KL vs first | late layer-windows / picks / experts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k8 | 0.0184 | knowledge_qa 0.029 | 0.013 | 0.029 | 0.021 | 0.019 | 0.015 | 0.015 | 0.016 | +0.0040 | 0.957 | None | 0 / 0 / 0 |
| k7L1 | 0.0208 | knowledge_qa 0.033 | 0.016 | 0.033 | 0.025 | 0.021 | 0.014 | 0.018 | 0.018 | +0.0066 | 0.955 | 0.0107 | 144554 / 414788 / 394754 |
| k6L2 | 0.0246 | knowledge_qa 0.037 | 0.019 | 0.037 | 0.031 | 0.025 | 0.018 | 0.021 | 0.022 | +0.0032 | 0.951 | 0.0158 | 147066 / 868550 / 796799 |
| k5L3 | 0.0310 | knowledge_qa 0.050 | 0.024 | 0.050 | 0.042 | 0.027 | 0.019 | 0.028 | 0.027 | +0.0050 | 0.945 | 0.0238 | 147147 / 1355387 / 1201523 |
| k7m | 0.0218 | knowledge_qa 0.031 | 0.016 | 0.031 | 0.024 | 0.022 | 0.016 | 0.020 | 0.024 | +0.0068 | 0.956 | 0.0118 | 0 / 0 / 0 |
| k8kvb0 | 0.0190 | knowledge_qa 0.029 | 0.013 | 0.029 | 0.022 | 0.020 | 0.014 | 0.014 | 0.021 | +0.0037 | 0.959 | 0.0076 | 0 / 0 / 0 |
21:29:34Z sanity: k8 subset vs 11-18 ref_k8 (0.018/+0.0056/0.958; gate KL <= 0.024 and top-1 >= 0.950): ok 0.0184 0.004 0.9568
### Speed gps1 (FP8 ckpt)
| point | rounds | tok/s med (per round) | vs ref | tok/s med, filter 200 | dropped req/round | late live | committed/cycle | ms/cycle | MoE blocked ms/win | late blocked | main server ms | late server ms | late req/win | late experts/late win | server ms/win | lane req/win | main rt ms | late rt ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k8 | 4 | 26.83 (26.9 / 26.9 / 26.8 / 26.7) | +0.0% | 26.83 | 0/0/0/0 | n | 2.873 | 107.2 | 7.77 | 0.00 | 1.063 | 0.000 | 0.0 | 0.00 | 44.7 | 0.0 | 1.206 | 0.000 |
| k7m | 4 | 28.88 (28.6 / 28.9 / 28.9 / 28.9) | +7.6% | 28.88 | 0/0/0/0 | n | 2.943 | 102.1 | 7.88 | 0.00 | 0.956 | 0.000 | 0.0 | 0.00 | 40.1 | 0.0 | 1.098 | 0.000 |
| k7L1 | 4 | 28.18 (28.3 / 28.2 / 28.2 / 28.1) | +5.0% | 28.18 | 0/0/0/0 | y | 2.901 | 102.9 | 8.11 | 0.03 | 0.942 | 0.244 | 40.5 | 2.85 | 50.0 | 41.0 | 1.090 | 1.653 |
| k6L2 | 4 | 29.43 (29.4 / 29.4 / 29.4 / 29.4) | +9.7% | 29.43 | 0/0/0/0 | y | 2.877 | 97.8 | 8.76 | 0.03 | 0.847 | 0.440 | 41.0 | 5.70 | 53.6 | 41.0 | 0.997 | 1.618 |
| k5L3 | 4 | 31.30 (31.3 / 31.4 / 31.1 / 31.3) | +16.7% | 31.30 | 0/0/0/0 | y | 2.896 | 92.6 | 9.45 | 0.03 | 0.736 | 0.633 | 41.0 | 8.57 | 56.8 | 41.0 | 0.887 | 1.688 |
| L32f | 4 | 35.20 (35.0 / 35.3 / 35.1 / 35.4) | +31.2% | 35.20 | 0/0/0/0 | y | 2.921 | 83.0 | 10.55 | 0.03 | 0.512 | 0.447 | 41.0 | 5.77 | 39.8 | 41.0 | 0.671 | 1.301 |
### Full selection
estimates {"k8": {"kl": 0.025816887617111206, "dnll": 0.005422637052834034, "top1": 0.9448495750427246}, "k7m": {"kl": 0.030575565248727798, "dnll": 0.009171463781967759, "top1": 0.9440117125511169}, "k7L1": {"kl": 0.02906399182975292, "dnll": 0.008938842709176243, "top1": 0.943313503742218}, "k6L2": {"kl": 0.03445746265351772, "dnll": 0.004352205886971206, "top1": 0.9391241316795349}, "k5L3": {"kl": 0.04342986270785332, "dnll": 0.006805451167747379, "top1": 0.9325608258247375}}
predicted inside ['k7m', 'k7L1', 'k8'] full passes ['k7m', 'k7L1', 'k5L3', 'k6L2'] proxy speed []
### Full quality gpqf (41 chunks, FP8 ckpt; paired KL vs first pass of its boot)
| pass | overall KL | worst domain | writing_chat | knowledge_qa | math | code | multilingual | instruction_following | long_context | dNLL | same_top | paired KL vs first | late layer-windows / picks / experts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k7m | 0.0313 | knowledge_qa 0.044 | 0.014 | 0.044 | 0.025 | 0.030 | 0.032 | 0.043 | 0.030 | +0.0068 | 0.946 | None | 0 / 0 / 0 |
| k7L1 | 0.0299 | knowledge_qa 0.043 | 0.014 | 0.043 | 0.025 | 0.028 | 0.033 | 0.038 | 0.028 | +0.0075 | 0.946 | 0.0177 | 845776 / 2430285 / 2310653 |
| k5L3 | 0.0427 | knowledge_qa 0.055 | 0.021 | 0.055 | 0.039 | 0.038 | 0.049 | 0.054 | 0.041 | +0.0114 | 0.935 | 0.0332 | 860861 / 7945975 / 7036820 |
| k6L2 | 0.0356 | knowledge_qa 0.047 | 0.018 | 0.047 | 0.032 | 0.032 | 0.040 | 0.045 | 0.035 | +0.0087 | 0.941 | 0.0236 | 860403 / 5087918 / 4664403 |
### Summary (gpuq_decide.py final)
| checkpoint | point | tok/s med | ms/cycle | committed/cycle | subset KL | full KL | full dNLL | full top-1 | worst domain (full) | inside bar |
|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 attn (SD) | L32n | 43.42 | 66.5 | 2.886 | - | - | - | - | - | - |
| FP8 attn | L32f | 35.20 | 83.0 | 2.921 | - | - | - | - | - | - |
| FP8 attn | k5L3 | 31.30 | 92.6 | 2.896 | 0.0310 | 0.0427 | +0.0114 | 93.46% | knowledge_qa 0.055 | no |
| NVFP4 attn (SD) | k8n | 31.15 | 91.1 | 2.838 | - | - | - | - | - | - |
| FP8 attn | k6L2 | 29.43 | 97.8 | 2.877 | 0.0246 | 0.0356 | +0.0087 | 94.10% | knowledge_qa 0.047 | yes |
| FP8 attn | k7m | 28.88 | 102.1 | 2.943 | 0.0218 | 0.0313 | +0.0068 | 94.59% | knowledge_qa 0.044 | yes |
| FP8 attn | k7L1 | 28.18 | 102.9 | 2.901 | 0.0208 | 0.0299 | +0.0075 | 94.64% | knowledge_qa 0.043 | yes |
| FP8 attn | k8 | 26.83 | 107.2 | 2.873 | 0.0184 | - | - | - | - | - |

best inside the bar: k6L2 at 29.43 tok/s (full KL 0.0356, dNLL +0.0087, top-1 94.10%)

## Conclusion (02:05Z 11-27)
- README line: "matches 2-GPU quality at 29.4 tok/s": k6L2 = FP8 attention, top-6 on time + union + ranks 7-8 one layer late (late lane on),
  full 41-chunk vs Q8: KL 0.0356, dNLL +0.0087, top-1 94.10%, worst domain knowledge_qa 0.047 (control 0.0423 / +0.0148 / 93.97%,
  worst knowledge_qa 0.065). Better than the control on every domain.
- Next faster point k5L3 (31.3 tok/s) misses (KL 0.0427, top-1 93.46%) -- not a hair miss. k7m (28.9) / k7L1 (28.2) inside with margin.
- FP8 attention costs ~16.5 ms/cycle vs NVFP4 (L32f 83.0 vs L32n 66.5 ms/cycle, same boot-day): NVFP4 top-8 (31.15 tok/s) is outside
  (full 0.047, dg4). The k6L2 pass was added by the "hair" rule (b) after the subset; without it the answer would have been k7m 28.9.
- Subset -> full calibration was conservative on top-1 (subset - full = 0.9-1.1 pt vs assumed 1.2) and about right on KL (x1.40-1.45).

## Conclusion (02:05Z 11-27)
- README line: "matches 2-GPU quality at 29.4 tok/s": k6L2 = FP8 attention, top-6 on time + union + ranks 7-8 one layer late (late lane on),
  full 41-chunk vs Q8: KL 0.0356, dNLL +0.0087, top-1 94.10%, worst domain knowledge_qa 0.047 (control 0.0423 / +0.0148 / 93.97%,
  worst knowledge_qa 0.065). Better than the control on every domain.
- Next faster point k5L3 (31.3 tok/s) misses (KL 0.0427, top-1 93.46%) -- not a hair miss. k7m (28.9) / k7L1 (28.2) inside with margin.
- FP8 attention costs ~16.5 ms/cycle vs NVFP4 (L32f 83.0 vs L32n 66.5 ms/cycle, same day): NVFP4 top-8 (31.15 tok/s) is outside
  (full 0.047, dg4). The k6L2 pass was added by the "hair" rule (b) after the subset; without it the answer would have been k7m 28.9.
- Subset -> full calibration was conservative on top-1 (subset - full = 0.9-1.1 pt vs assumed 1.2) and about right on KL (x1.40-1.45).
