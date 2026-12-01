#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 adapt boot = boot_mtp4.sh with the KV reserve (KVB, default 8181829386) and the spec-config extra (SPEC_X) as
# parameters: HOOKDIR (hook_gpuopt | hook_adapt), MTP_N (3), NRES (112), N1 (96), KVB, SPEC_X.   boot_adapt.sh TAG
H=/data/heteroflash/repo; cd $H
export M=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd HF_SPLIT_MEAN=${MEAN:-/out/expert_mean_imx5_x64.npy} HF_SPLIT_DEFER=1 \
  HF_HOOK_DIR=${HOOKDIR:-hook_gpuopt} HF_SPLIT_IQ2T_N1=${N1:-96} HF_SPLIT_TRUNC_DIR=/trunc EXTRA_ARGS="--kv-cache-memory-bytes ${KVB:-8181829386}"
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=${NRES:-112} HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_FRSPEC=/frs_ids.json HF_SPLIT_FRS_ON=0 \
  HF_SPLIT_OPT="${OPT:-0}" MTP_N=${MTP_N:-3}
export SPEC_EXTRA="${SPEC_X:-, \"use_local_argmax_reduction\": true}"
export EXTRA_DOCKER="--cap-add NET_ADMIN -v $H/results/2026-11-16-cycle/frspec_ids_${FRS_K:-32768}.json:/frs_ids.json:ro -v /data/heteroflash/cache/trunc/out:/trunc:ro ${EXTRA_DOCKER2:-}"
echo "boot_adapt: HOOKDIR=$HF_HOOK_DIR MTP_N=$MTP_N NRES=$HF_SPLIT_NRES N1=$HF_SPLIT_IQ2T_N1 KVB=${KVB:-8181829386} SPEC_EXTRA=$SPEC_EXTRA GO=$HF_SPLIT_GO OPT=$HF_SPLIT_OPT RW=$HF_SPLIT_RW"
exec bash bench/dualrt/serve_hold.sh $1
