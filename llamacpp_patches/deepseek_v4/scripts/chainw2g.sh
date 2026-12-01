#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2g.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 145000 -b 2048 -ub 2048"
KC="-m $M -f /data/dsv4/data/eval7.txt -c 512 --chunks 32 -b 4096 -ub 4096 -t 32 -nr -fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 130000"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "w2f end" logs/phaseb/chainw2f.log 2>/dev/null; do sleep 20; done
log "w2g start"
if ! grep -q "Mean    KLD" logs/phaseb/kl-mcctlcp.log 2>/dev/null; then
  T0=$(date +%s); systemctl --user reset-failed dsv4-kl 2>/dev/null
  systemd-run --user --unit=dsv4-kl --wait --collect --pipe -p WorkingDirectory=/data/dsv4 --setenv=HF_MC_PAR=16 --setenv=HF_MC_DIO=1 --setenv=HF_CP_DIO=1 \
    /data/dsv4/llama.cpp/build/bin/llama-perplexity --kl-divergence-base /data/dsv4/out/kl-mcref.kld --kl-divergence $KC > logs/phaseb/kl-mcctlcp.log 2>&1
  log "kl mcctlcp rc=$? $(( $(date +%s)-T0 ))s: $(grep -E "seconds per pass|Mean    KLD|Same top p" logs/phaseb/kl-mcctlcp.log | tr -s " " | tr "\n" ";")"
fi
log "$(NPROMPT=4 scripts/srv_point.sh bestcp "HF_MC_PAR=16 HF_MC_DIO=1 HF_MC_RAM_GIB=150 HF_CP_DIO=1" $S $MC)"
log "$(NPROMPT=1 NPRED=16 scripts/srv_point.sh bestcp4k "HF_MC_PAR=16 HF_MC_DIO=1 HF_MC_RAM_GIB=150 HF_CP_DIO=1" $S $MC -b 4096 -ub 4096)"
log "w2g end"
