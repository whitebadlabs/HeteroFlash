#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Phase B window 1, chain 2 (resumable): per-expert GPU expert cache (frequency/recency hot placement) and DSpark speculative decoding.
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; D=/data/dsv4/gguf/dsv4pro-0813-dspark.gguf
L=logs/phaseb/chain2.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-mib 130000"
SP="-md $D --spec-type draft-dspark --spec-draft-n-max 3"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "chain1 end" logs/phaseb/chain1.log; do sleep 30; done
log "chain2 start"
log "$(scripts/srv_point.sh mc95 "" $S $MC --moe-cache-cpu-share 0.95)"
log "$(scripts/srv_point.sh mc0 "" $S $MC --moe-cache-cpu-share 0)"
log "$(scripts/srv_point.sh mc95k4 "HF_K=4 HF_SLICE=1" $S $MC --moe-cache-cpu-share 0.95)"
log "$(TTFT=0 scripts/srv_point.sh sp "" $S $SP)"
log "$(TTFT=0 scripts/srv_point.sh spk4 "HF_K=4 HF_SLICE=1" $S $SP)"
log "$(TTFT=0 scripts/srv_point.sh spk4u4 "HF_K=4 HF_UNION=4" $S $SP)"
log "chain2 end"
