# 2026-11-25 mtp4: MTP draft length 4 (and 2) vs 3 on the gpuopt final config
Goal: more committed tokens per cycle toward 50 tok/s at the same quality. Go rule (fixed before measuring): keep MTP-4 if its
median tok/s is >= 3% above a same-day MTP-3 reference boot.
Config on every boot (gpuopt final, results/2026-11-24-gpuopt): HF_SPLIT_GO=kvb,nvg, boot opt 1,1,3,0, point "1 1 3 0" (tier parallel +
kvb MXFP8 + nvg NVFP4 rgemv), HF_SPLIT_RW=kvb=2,eh=4,nvq=2,nvo=4, top-4 + union + x64 mean, A 0.5 B -1, NRES 112, gates "1 0 0";
warm-up + 5 rounds of the go2g prompts (essay, chat, hermes; client.py, REPS 1). MTP_N is a boot setting -> one boot per draft length.
Scripts (bench/dualrt): boot_mtp4.sh (= boot_gpuopt.sh + HOOKDIR, MTP_N), run_mtp4_speed.sh (= run_go_speed.sh, results here,
THIST check), run_mtp4_chain.sh (tmux -L hm4; chain.log), mtp4_agg.py (any-k per-position acceptance, robust ms/tok/s, expert counts).

## 1. Do 5-token decode windows stay on the fast path? (hook_gpuopt code review)
| piece | limit in hook_gpuopt | at T = 5 (MTP-4 verify) |
|---|---|---|
| MoE split path (tier kernel: drop + union + RES/IQ2/mean classes + assign, q4k_moe, trunc_moe, mean_sub, mailbox) | T <= HF_SPLIT_MAXT (16); HMB_MAXT 16 buffers (slots, gw/iw, y) | STAYS on the split path (union + mean stand-in); not the all-workstation chunk path |
| lm_head dense split (mxfp8_gemv GPU rows + workstation rows, DMAXT 16) | passes of <= 4 tokens | works, but 4 + 1 = two passes over the 348 MB GPU lm_head rows (~+1.6 ms/cycle) |
| kvb rgemv site (kv_b absorb MXFP8, 11 + 1 MLA layers) | `lhs.shape[1] > 4` -> original | FALLS OFF to cuBLAS BF16 bmm (loses the MXFP8 speed-up, ~2 ms/cycle in gpuopt) |
| nvg rgemv site (KDA in_proj_qkv + o_proj NVFP4) | `x.shape[0] > 4` -> original | FALLS OFF to b12x (~1.2 ms/cycle in gpuopt) |
| GPU wait timers / mailbox decode stats | bucket "decode" = T <= 4 | T=5 windows land in "other": waits.py MoE-blocked ms would read ~0 |
| vLLM CUDA graphs | capture sizes [1, 2, 4, 8] at MTP-3 | uniform decode size 1 + k is appended (MTP-4: 5), see sites logs |
Finding: the MoE stays on the fast split path, but an unmodified hook_gpuopt would run MTP-4 verify windows without the kvb/nvg gains
and with a double lm_head pass (~4-5 ms/cycle penalty, more than the 3% margin). Change needed (made as a copy, hook_mtp4, extension
hf_drt_mtp4; hook_gpuopt untouched):
- sitecustomize: rgemv site gates `> 4` -> `> _RGMAXT` (5) for kvb, eh, nvg.
- rgemv.cuh: T = 5 template instance, a 5-token window in one pass (T <= 4 launches unchanged).
- hf_drt.cu: mxfp8_gemv T = 5 in one pass (smem 80 KB); decode wait/mailbox bucket T <= 5; per-T histogram of relay requests
  (split path vs chunk path) in mb_stats -> stats "t_hist_split"/"t_hist_chunk" (proves what replayed windows really are).
Unit test (cache/mtp4/test_t5.py, test_t5.out, container local/hf-spark-native:1, random weights, L2-warm):
| kernel | T5 rel. err vs fp64 | T5 one pass == T4 + T1 passes | us T4 -> T5 |
|---|---|---|---|
| rgemv W_UK BF16 / MXFP8 | 1.66e-3 / 1.67e-3 | bitwise yes | 21.7 -> 26.0 / 29.2 -> 31.3 |
| rgemv W_UV BF16 / MXFP8 | 1.67e-3 / 1.65e-3 | bitwise yes | 16.5 -> 18.3 / 16.4 -> 20.2 |
| rgemv nvq NVFP4 (24576 x 4096) rw2 | 1.66e-3 | bitwise yes | 247.4 -> 255.4 |
| rgemv nvo NVFP4 (4096 x 8192) rw4 | 1.66e-3 | bitwise yes | 78.8 -> 90.3 |
| mxfp8_gemv lm_head (84992 x 4096) | 1.66e-3 | - | 1595 -> 1604 (two passes would be ~3170) |

## 2. Speed boots (same day; chain run_mtp4_chain.sh in tmux -L hm4, log chain.log)
| boot | hook | MTP_N | per-position (uncond.) | conditional | committed/cycle (med) | robust ms/cycle (med) | tok/s raw med / robust med | MoE-blocked ms/window | U / cpu experts per layer-window |
|---|---|---|---|---|---|---|---|---|---|
| m3a (reference) | hook_gpuopt | 3 | 0.847 / 0.629 / 0.443 | 0.847 / 0.742 / 0.703 | 2.925 | 72.9 | 40.29 / 40.29 | 10.08 | 11.81 / 7.07 |
m3a reproduces go2g fin (40.29 tok/s, 72.0 ms, 2.90 committed). Capture sizes [1, 2, 4, 8]; kvb + nvg rgemv live at T 4.
Go threshold for MTP-4: robust median tok/s >= 41.50.
m4 (hook_mtp4, MTP_N 4, T-histogram gate after warm-up), m2 (hook_gpuopt, MTP_N 2) and, if m4 is within +1..+5%, m3b follow
in the chain; their aggregate lines are appended to chain.log by mtp4_agg.py (mtp4_agg.json). Chain ends with MTP4_ALL_DONE.

## 3. Quality
run_gq_quality.sh / run_trunc_quality.sh run agree mode (no MTP, eager, MNBT 4): every position is a fixed 4-token window,
independent of MTP_N, so the KL harness cannot see MTP-4's 5-token unions; skipped per brief. To measure it: same harness with
MNBT=5 on hook_mtp4 (7 chunks), compare subset KL with the 4-window value (final config ~0.065).
