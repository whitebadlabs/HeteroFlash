#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Window 2a: per-token decode breakdown (goal 1) + parallel miss fetch (goal 2 step 1). Resumable.
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2a.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-mib 130000 --moe-cache-cpu-share 0 -b 2048 -ub 2048"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
log "w2a start"
log "$(BIN=stock scripts/prof_point.sh b0 "" $S)"
log "$(scripts/prof_point.sh mc0 "HF_MC_STAT=610" $S $MC)"
log "$(scripts/prof_point.sh mc0p16 "HF_MC_STAT=610 HF_MC_PAR=16" $S $MC)"
log "$(scripts/prof_point.sh mc0p32 "HF_MC_STAT=610 HF_MC_PAR=32" $S $MC)"
log "w2a end"
