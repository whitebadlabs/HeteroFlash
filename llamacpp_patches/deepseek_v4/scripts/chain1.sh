#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Phase B window 1 chain (resumable: every point skips if done). Does NOT restart es; restore_es.sh / the dead-man timer does.
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf
L=logs/phaseb/chain1.log
KC="-m $M -f /data/dsv4/data/eval7.txt -c 512 --chunks 32 -b 4096 -ub 4096 -t 32 -nr"
S="-m $M -c 4096 -t 32 -nr --no-warmup"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
log "chain1 start"
log "$(BIN=stock scripts/srv_point.sh b0 "" $S)"
log "$(scripts/kl_point.sh ref "" $KC)"
log "$(scripts/kl_point.sh ctl "" $KC)"
# full-depth routing trace + per-expert counts on calibration text (disjoint from eval)
if [ ! -s out/calib.bin.counts.csv ]; then
  /usr/bin/rm -f out/routes_calib.bin
  T0=$(date +%s)
  systemd-run --user --unit=dsv4-trace --wait --collect --pipe -p WorkingDirectory=/data/dsv4 --setenv=HF_CALIB=/data/dsv4/out/calib.bin --setenv=HF_CALIB_NOMEAN=1 \
    --setenv=HF_ROUTE_DUMP=/data/dsv4/out/routes_calib.bin /data/dsv4/llama.cpp/build/bin/llama-perplexity \
    -m $M -f /data/dsv4/data/q_imatrix_calib.txt -c 512 --chunks 32 -b 4096 -ub 4096 -t 32 -nr > logs/phaseb/trace-calib.log 2>&1
  log "trace rc=$? $(( $(date +%s)-T0 ))s $(grep 'Final estimate' logs/phaseb/trace-calib.log) $(ls -l out/routes_calib.bin | awk '{print $5}')"
fi
log "$(scripts/kl_point.sh k4 "HF_K=4" $KC)"
log "$(HF_K=4 HF_SLICE=1 true; scripts/srv_point.sh k4 "HF_K=4 HF_SLICE=1" $S)"
log "$(scripts/kl_point.sh k4u4 "HF_K=4 HF_UNION=4" $KC)"
log "$(scripts/kl_point.sh k5 "HF_K=5" $KC)"
log "$(scripts/kl_point.sh k3 "HF_K=3" $KC)"
log "$(scripts/srv_point.sh k3 "HF_K=3 HF_SLICE=1" $S)"
log "$(scripts/kl_point.sh k4rn "HF_K=4 HF_RENORM=1" $KC)"
log "$(scripts/srv_point.sh ub2048 "" $S -b 2048 -ub 2048)"
log "$(scripts/kl_point.sh k2 "HF_K=2" $KC)"
log "$(scripts/kl_point.sh k3u4 "HF_K=3 HF_UNION=4" $KC)"
log "chain1 end"
