#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/pc
until grep -q CHAIN_Q30_SPEED_DONE logs/chain_q30_speed.log 2>/dev/null; do sleep 30; done
scripts/chain_oss_kl.sh 2>&1 | tee -a logs/chain_oss_kl.log
scripts/chain_oss_speed.sh 2>&1 | tee -a logs/chain_oss_speed.log
scripts/chain_q30_extra.sh 2>&1 | tee -a logs/chain_q30_extra.log
scripts/chain_oss_tail.sh 2>&1 | tee -a logs/chain_oss_tail.log
echo ALL_CHAINS_DONE >> logs/chain_all.log
