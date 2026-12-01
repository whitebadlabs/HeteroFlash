#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 hook_iq2t speed boot = run_chat_server.sh config (SD checkpoint, mean table imx5, KDA_HC 0, KV pinned, DEFER
# compiled) through boot_frontier.sh, with the two-part Q4_K pool (HF_IQ2T_N1).   boot_iq2t.sh TAG
H=/data/heteroflash/repo
export M=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd KDA_HC=0 HF_SPLIT_MEAN=${MEAN:-/out/expert_mean_imx5_x64.npy} HF_SPLIT_DEFER=1 \
  HF_HOOK_DIR=hook_iq2t HF_SPLIT_IQ2T_N1=${N1:-80} EXTRA_ARGS="--kv-cache-memory-bytes 8181829386"
exec bash $H/bench/dualrt/boot_frontier.sh $1
