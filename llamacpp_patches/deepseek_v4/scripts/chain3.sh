#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Repeats with 4 prompts (decode only) for variance: stock B0 and K4. Then hands back nothing (es restore is manual / dead-man).
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chain3.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "chain2 end" logs/phaseb/chain2.log 2>/dev/null; do sleep 30; done
log "chain3 start"
log "$(BIN=stock NPROMPT=4 TTFT=0 scripts/srv_point.sh b0r "" $S)"
log "$(NPROMPT=4 TTFT=0 scripts/srv_point.sh k4r "HF_K=4 HF_SLICE=1" $S)"
log "$(NPROMPT=4 TTFT=0 scripts/srv_point.sh k3r "HF_K=3 HF_SLICE=1" $S)"
log "chain3 end"
