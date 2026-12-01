#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 gpuq: boot_lane.sh with the checkpoint as a variable (CKPT, default full_iq2xxs_fp8 = FP8 attention + shared + dense)
# and NOLANE=1 (no second lane connection, for a v5 es).   boot_gpuq.sh TAG   (env as boot_lane.sh + CKPT, NOLANE)
#   boot_lane.sh TAG     (env as boot_late.sh; LANE_PORT (47202), LANE0 boot default lane on/off (1))
H=/data/heteroflash/repo; cd $H
export M=${CKPT:-/data/heteroflash/models/mixed/full_iq2xxs_fp8} HF_SPLIT_MEAN=${MEAN:-/out/expert_mean_imx5_x64.npy} HF_SPLIT_DEFER=1 HF_SPLIT_LATE=1 \
  HF_HOOK_DIR=hook_lane HF_SPLIT_LANE=${LANE0:-1} \
  HF_SPLIT_IQ2T_N1=${N1:-96} HF_SPLIT_TRUNC_DIR=/trunc EXTRA_ARGS="--kv-cache-memory-bytes ${KVB:-8181829386}"
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=${NRES:-112} HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_FRSPEC=/frs_ids.json HF_SPLIT_FRS_ON=0 \
  HF_SPLIT_OPT="${OPT:-0}"
export SPEC_EXTRA=", \"use_local_argmax_reduction\": true"
export EXTRA_DOCKER="--cap-add NET_ADMIN -v $H/results/2026-11-16-cycle/frspec_ids_${FRS_K:-32768}.json:/frs_ids.json:ro -v /data/heteroflash/cache/trunc/out:/trunc:ro ${EXTRA_DOCKER2:-}"
[ "${NOLANE:-0}" = 1 ] || export HF_SPLIT_LANE_PORT=${LANE_PORT:-47202}
exec bash bench/dualrt/serve_hold_lane.sh $1
