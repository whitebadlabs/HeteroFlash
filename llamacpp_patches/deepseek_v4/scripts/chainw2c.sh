#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2c.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MCB="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0"
MC="$MCB --moe-cache-mib 130000 -b 2048 -ub 2048"
KC="-m $M -f /data/dsv4/data/eval7.txt -c 512 --chunks 32 -b 4096 -ub 4096 -t 32 -nr"
D="HF_MC_PAR=8 HF_MC_DIO=1"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
log "w2c start"
log "$(NPROMPT=4 scripts/srv_point.sh mcd8 "$D" $S $MC)"
log "$(NPROMPT=4 scripts/srv_point.sh mcd8k4 "$D HF_K=4 HF_SLICE=1" $S $MC)"
log "$(scripts/kl_point.sh mcall "$D" $KC $MCB --moe-cache-mib 130000)"
log "$(scripts/kl_point.sh mck4s "$D HF_K=4 HF_SLICE=1" $KC $MCB --moe-cache-mib 130000)"
log "$(scripts/prof_point.sh mcd8c145 "HF_MC_STAT=610 $D" $S $MCB --moe-cache-mib 145000 -b 2048 -ub 2048)"
log "w2c end"
