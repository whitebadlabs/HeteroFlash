#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-19 EXL3 GPU-expert speed boot: boot_frontier.sh knobs + hook_exl3 + the EXL3 3.5 bpw checkpoint at /exl3.
#   boot_exl3.sh TAG   env as boot_frontier.sh (M, KDA_HC, HF_SPLIT_MEAN, HF_SPLIT_DEFER, EXTRA_ARGS, NRES) plus
#   HF_SPLIT_FMT q4k|exl3, HF_SPLIT_NRES_EXL3, HF_SPLIT_EXL3_SPE, HF_SPLIT_EXL3_ONLY (see hook_exl3/sitecustomize.py)
H=/data/heteroflash/repo; cd $H
X3=${X3:-/data/heteroflash/models/exl3/GLM-5.3-Flash-EXL3-TR3-3.5bpw}
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=${NRES:-112} HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.7 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=${KDA_HC:-32} HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_FRSPEC=/frs_ids.json HF_SPLIT_FRS_ON=0
export HF_HOOK_DIR=${HF_HOOK_DIR:-hook_exl3} HF_SPLIT_EXL3=/exl3
export SPEC_EXTRA=', "use_local_argmax_reduction": true'
export EXTRA_DOCKER="--cap-add NET_ADMIN -v $H/results/2026-11-16-cycle/frspec_ids_${FRS_K:-32768}.json:/frs_ids.json:ro -v $X3:/exl3:ro"
exec bash bench/dualrt/serve_hold.sh $1
