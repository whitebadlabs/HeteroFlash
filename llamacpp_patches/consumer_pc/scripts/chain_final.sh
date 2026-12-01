#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# final controls (after the decode check), then the resumable gpt-oss KL tail, then cleanup (swap restore, stop swapmon)
cd /data/pc
until grep -q DCHECK_DONE logs/chain_dcheck.log 2>/dev/null; do sleep 20; done
M=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
O=models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf
C="-m $M -c 4096 -t 6"
CA="-ngl 99 -cmoe --moe-cache-mib 5500 --moe-cache-cpu-share 0.95"
RP=scripts/run_point.sh
$RP q30-c55cs095-r2 12g "" $C $CA
$RP q30-c55cs095-k4-r2 12g "HF_K=4 HF_SLICE=1" $C $CA
$RP q30-c45-k4-mask 12g "HF_K=4" $C -ngl 99 -cmoe --moe-cache-mib 4500 --moe-cache-cpu-share 0.5
COMMON="-c 512 --chunks 32 -b 2048 -ub 2048 -t 6 -ngl 99 -cmoe"
scripts/kl_point.sh q4ref-q30-k4-overridekv 12g out/q30-q4base.kld "" -m $M $COMMON --override-kv qwen3moe.expert_used_count=int:4
scripts/kl_point.sh oss-base 12g out/oss-ref.kld "" -m $O $COMMON
scripts/kl_point.sh oss-base-b512 12g out/oss-ref.kld "" -m $O -c 512 --chunks 32 -b 512 -ub 512 -t 6 -ngl 99 -cmoe
scripts/chain_oss_tail.sh 2>&1 | tee -a logs/chain_oss_tail.log
echo ALL_CHAINS_DONE >> logs/chain_all.log
venv/bin/python -I scripts/evict.py models/*/*.gguf
sudo -n swapoff /swap.img && sudo -n swapon /swap.img && echo "swap restored $(date)" >> logs/chain_all.log
free -m >> logs/chain_all.log
tmux -L genrig kill-window -t g:swapmon
