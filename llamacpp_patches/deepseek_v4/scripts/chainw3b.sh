#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Window 3b: miss-only top-K cuts (speed + KL at ub 8 in its own layout), TTFT at 8K. Waits for w3a and out/w3best.env.
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw3b.log
S="-m $M -c 4096 -t 32 -nr --no-warmup"
MC="-fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 145000 -b 2048 -ub 2048"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "w3a end" logs/phaseb/chainw3a.log 2>/dev/null && [ -s out/w3best.env ]; do sleep 20; done
BE=$(cat out/w3best.env)
log "w3b start BEST=[$BE]"
export NPROMPT=8
log "$(scripts/srv_point.sh w3mk4 "$BE HF_MISS_K=4" $S $MC)"
log "$(scripts/srv_point.sh w3mk3 "$BE HF_MISS_K=3" $S $MC)"
log "$(scripts/srv_point.sh w3mk2 "$BE HF_MISS_K=2" $S $MC)"
log "$(scripts/srv_point.sh w3k4 "$BE HF_K=4 HF_SLICE=1" $S $MC)"
# KL in the decode regime (ub 8: the miss-only cut only acts on <=8-token ubatches), own-layout reference at ub 8
KC="-m $M -f /data/dsv4/data/eval7.txt -c 512 --chunks 16 -b 512 -ub 8 -t 32 -nr -fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 145000"
SE=""; for kv in $BE; do case $kv in HF_MC_STAT=*) ;; *) SE="$SE --setenv=$kv";; esac; done
run() { local T=$1 E=$2; shift 2; local LOG=logs/phaseb/kl-$T.log; local T0=$(date +%s)
  grep -qE "Mean    KLD|Final estimate" $LOG 2>/dev/null && { log "skip $T"; return; }
  systemctl --user reset-failed dsv4-kl 2>/dev/null
  systemd-run --user --unit=dsv4-kl --wait --collect --pipe -p WorkingDirectory=/data/dsv4 $SE $E --setenv=HF_MC_STAT=610 /data/dsv4/llama.cpp/build/bin/llama-perplexity "$@" $KC > $LOG 2>&1
  log "kl $T rc=$? $(( $(date +%s)-T0 ))s: $(grep -E "Mean PPL\(Q\)  |Final estimate|Mean    KLD|Same top p" $LOG | tr -s " " | tr "\n" ";") $(grep "miss-cut" $LOG | tail -1 | cut -c1-200)"; }
[ -s out/kl-ub8ref.kld ] || { run ub8ref "" --kl-divergence-base /data/dsv4/out/kl-ub8ref.kld.tmp && mv out/kl-ub8ref.kld.tmp out/kl-ub8ref.kld; }
run ub8mk4 "--setenv=HF_MISS_K=4" --kl-divergence-base /data/dsv4/out/kl-ub8ref.kld --kl-divergence
run ub8mk3 "--setenv=HF_MISS_K=3" --kl-divergence-base /data/dsv4/out/kl-ub8ref.kld --kl-divergence
run ub8k4 "--setenv=HF_K=4 --setenv=HF_SLICE=1" --kl-divergence-base /data/dsv4/out/kl-ub8ref.kld --kl-divergence
run ub8mk2 "--setenv=HF_MISS_K=2" --kl-divergence-base /data/dsv4/out/kl-ub8ref.kld --kl-divergence
# TTFT at 8K (best lossless), and at 2K for the same server
log "$(NPROMPT=1 NPRED=16 TTFT_N=8192 scripts/srv_point.sh w3ttft8k "$BE" -m $M -c 12288 -t 32 -nr --no-warmup $MC)"
log "$(NPROMPT=1 NPRED=16 TTFT_N=8192 scripts/srv_point.sh w3ttft8k4k "$BE" -m $M -c 12288 -t 32 -nr --no-warmup $MC -b 4096 -ub 4096)"
log "w3b end"
