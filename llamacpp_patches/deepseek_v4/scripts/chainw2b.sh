#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2b.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-mib 130000 --moe-cache-cpu-share 0 -b 2048 -ub 2048"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
log "w2b start"
log "$(scripts/prof_point.sh mc0d16 "HF_MC_STAT=610 HF_MC_PAR=16 HF_MC_DIO=1" $S $MC)"
log "$(scripts/prof_point.sh mc0d8 "HF_MC_STAT=610 HF_MC_PAR=8 HF_MC_DIO=1" $S $MC)"
log "w2b end"
