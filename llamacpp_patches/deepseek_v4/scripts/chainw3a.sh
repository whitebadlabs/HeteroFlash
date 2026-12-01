#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Window 3a: overlap, RAM tier (seeded, admission, larger), pre-gate prefetch. 8 prompts each. Resumable.
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw3a.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 145000 -b 2048 -ub 2048"
B="HF_MC_PAR=8 HF_MC_DIO=1 HF_CP_DIO=1 HF_MC_STAT=610"
SEED="HF_MC_RAM_SEED=/data/dsv4/out/calib.bin.counts.csv HF_MC_RAM_SEED_SKIP=4000"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
log "w3a start"
export NPROMPT=8
log "$(scripts/srv_point.sh w3base "$B HF_MC_RAM_GIB=150" $S $MC)"
log "$(scripts/srv_point.sh w3ov "$B HF_MC_RAM_GIB=150 HF_MC_OVERLAP=1" $S $MC)"
log "$(scripts/srv_point.sh w3r190 "$B HF_MC_RAM_GIB=190 HF_MC_OVERLAP=1" $S $MC)"
log "$(scripts/srv_point.sh w3seed "$B HF_MC_RAM_GIB=190 HF_MC_OVERLAP=1 $SEED" $S $MC)"
log "$(scripts/srv_point.sh w3adm "$B HF_MC_RAM_GIB=190 HF_MC_OVERLAP=1 $SEED HF_MC_RAM_ADMIT=12000" $S $MC)"
log "$(scripts/srv_point.sh w3pg "$B HF_MC_RAM_GIB=190 HF_MC_OVERLAP=1 $SEED HF_PREGATE=1" $S $MC)"
log "w3a end"
