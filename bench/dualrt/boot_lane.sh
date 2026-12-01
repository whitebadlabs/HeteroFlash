#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 late lane: boot_late.sh (dg1/trs config, MTP-3, NRES 112, A 0.5 B -1, HF_SPLIT_LATE=1) with hook_lane + the second
# network lane (HF_SPLIT_LANE_PORT, expert_server_gguf_v6 late lane on the workstation). serve_hold_lane.sh (FOREIGN_OK).
#   boot_lane.sh TAG     (env as boot_late.sh; LANE_PORT (47202), LANE0 boot default lane on/off (1))
H=/data/heteroflash/repo; cd $H
export M=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd HF_SPLIT_MEAN=${MEAN:-/out/expert_mean_imx5_x64.npy} HF_SPLIT_DEFER=1 HF_SPLIT_LATE=1 \
  HF_HOOK_DIR=hook_lane HF_SPLIT_LANE_PORT=${LANE_PORT:-47202} HF_SPLIT_LANE=${LANE0:-1} \
  HF_SPLIT_IQ2T_N1=${N1:-96} HF_SPLIT_TRUNC_DIR=/trunc EXTRA_ARGS="--kv-cache-memory-bytes 8181829386"
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=${NRES:-112} HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_FRSPEC=/frs_ids.json HF_SPLIT_FRS_ON=0 \
  HF_SPLIT_OPT="${OPT:-0}"
export SPEC_EXTRA=", \"use_local_argmax_reduction\": true"
export EXTRA_DOCKER="--cap-add NET_ADMIN -v $H/results/2026-11-16-cycle/frspec_ids_${FRS_K:-32768}.json:/frs_ids.json:ro -v /data/heteroflash/cache/trunc/out:/trunc:ro ${EXTRA_DOCKER2:-}"
exec bash bench/dualrt/serve_hold_lane.sh $1
