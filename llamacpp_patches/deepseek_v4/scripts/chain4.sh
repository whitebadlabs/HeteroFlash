#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Combined configs: per-expert GPU cache (cs 0) + K4, and cache (cs 0) + -ub 2048 (lossless best).
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chain4.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-mib 130000 --moe-cache-cpu-share 0"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "chain3 end" logs/phaseb/chain3.log 2>/dev/null; do sleep 30; done
log "chain4 start"
log "$(NPROMPT=4 scripts/srv_point.sh mc0k4 "HF_K=4 HF_SLICE=1" $S $MC)"
log "$(NPROMPT=4 scripts/srv_point.sh mc0ub "" $S $MC -b 2048 -ub 2048)"
log "chain4 end"
