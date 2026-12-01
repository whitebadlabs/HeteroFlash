#!/bin/bash
# 2026-11-24 gprof copy: boot_trunc.sh with vllm launched under nsys launch (session hfg, cuda graph node trace)
# 2026-11-23 hook_trunc speed boot = boot_iq2t.sh (run_chat_server.sh config: SD checkpoint, KDA_HC 0, KV pinned, DEFER compiled,
# frontier knobs of boot_frontier.sh) with the truncated copies mounted at /trunc and the two-part Q4_K pool (N1).  boot_trunc.sh TAG
H=/data/heteroflash/repo; cd $H
export M=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd HF_SPLIT_MEAN=${MEAN:-/out/expert_mean_imx5_x64.npy} HF_SPLIT_DEFER=1 \
  HF_HOOK_DIR=hook_trunc HF_SPLIT_IQ2T_N1=${N1:-96} HF_SPLIT_TRUNC_DIR=/trunc EXTRA_ARGS="--kv-cache-memory-bytes 8181829386"
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=${NRES:-112} HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.7 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_FRSPEC=/frs_ids.json HF_SPLIT_FRS_ON=0
export SPEC_EXTRA=', "use_local_argmax_reduction": true'
export EXTRA_DOCKER="--cap-add NET_ADMIN -v $H/results/2026-11-16-cycle/frspec_ids_${FRS_K:-32768}.json:/frs_ids.json:ro -v /data/heteroflash/cache/trunc/out:/trunc:ro"
exec bash /data/heteroflash/repo/results/2026-11-24-gprof/serve_hold_nsys.sh $1
