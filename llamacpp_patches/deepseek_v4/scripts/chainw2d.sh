#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2d.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 130000 -b 2048 -ub 2048"
KC="-m $M -f /data/dsv4/data/eval7.txt -c 512 --chunks 32 -b 4096 -ub 4096 -t 32 -nr"
D="HF_MC_PAR=8 HF_MC_DIO=1"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "w2c end" logs/phaseb/chainw2c.log 2>/dev/null; do sleep 20; done
log "w2d start"
log "$(scripts/kl_point.sh mcallstock "" $KC -fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 130000)"
log "$(scripts/prof_point.sh mcd8r150 "HF_MC_STAT=610 $D HF_MC_RAM_GIB=150" $S $MC)"
log "$(NPROMPT=4 scripts/srv_point.sh mcd8r150 "$D HF_MC_RAM_GIB=150" $S $MC)"
log "$(NPROMPT=4 scripts/srv_point.sh mcd8r150k4 "$D HF_MC_RAM_GIB=150 HF_K=4 HF_SLICE=1" $S $MC)"
log "w2d end"
