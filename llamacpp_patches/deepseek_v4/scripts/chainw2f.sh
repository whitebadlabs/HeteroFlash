#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2f.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 145000 -b 2048 -ub 2048"
D="HF_MC_PAR=8 HF_MC_DIO=1 HF_MC_RAM_GIB=150"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "w2e end" logs/phaseb/chainw2e.log 2>/dev/null; do sleep 20; done
log "w2f start"
log "$(NPROMPT=4 scripts/srv_point.sh best "$D" $S $MC)"
log "$(NPROMPT=4 scripts/srv_point.sh bestk4 "$D HF_K=4 HF_SLICE=1" $S $MC)"
log "$(scripts/prof_point.sh best "HF_MC_STAT=610 $D" $S $MC)"
log "w2f end"
