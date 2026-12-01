#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# DSpark speculative decoding, corrected placement: leave 20 GB/GPU for the draft, draft experts on CPU. Includes a no-spec control at the same target placement.
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; D=/data/dsv4/gguf/dsv4pro-0813-dspark.gguf; L=logs/phaseb/chain5.log
S="-m $M -c 4096 -t 32 -nr --no-warmup -fitt 20000"
SP="-md $D --spec-type draft-dspark --spec-draft-n-max 3 -cmoed"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "chain4 end" logs/phaseb/chain4.log 2>/dev/null; do sleep 30; done
log "chain5 start"
log "$(TTFT=0 scripts/srv_point.sh sp2 "" $S $SP)"
log "$(TTFT=0 scripts/srv_point.sh nosp2 "" $S)"
log "$(TTFT=0 scripts/srv_point.sh sp2k4u4 "HF_K=4 HF_UNION=4" $S $SP)"
log "$(TTFT=0 scripts/srv_point.sh sp2k4 "HF_K=4 HF_SLICE=1" $S $SP)"
log "chain5 end"
