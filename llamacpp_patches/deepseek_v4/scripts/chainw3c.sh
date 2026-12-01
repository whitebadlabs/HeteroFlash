#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw3c.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 145000 -b 2048 -ub 2048"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "w3b end" logs/phaseb/chainw3b.log 2>/dev/null; do sleep 20; done
BE=$(cat out/w3best.env)
log "w3c start"
log "$(NPRED=192 scripts/prof_point.sh w3best "$BE" $S $MC)"
log "$(NPROMPT=8 TTFT=0 scripts/srv_point.sh w3nograph "$BE GGML_CUDA_DISABLE_GRAPHS=1" $S $MC)"
log "w3c end"
