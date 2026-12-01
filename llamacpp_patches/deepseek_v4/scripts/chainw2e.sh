#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# KL of cache+top-4 against an all-picks reference made in the SAME cache layout (goal 3).
cd /data/dsv4
M=/data/dsv4/gguf/dsv4pro-0813-mxfp4.gguf; L=logs/phaseb/chainw2e.log
KC="-m $M -f /data/dsv4/data/eval7.txt -c 512 --chunks 32 -b 4096 -ub 4096 -t 32 -nr -fit off -ngl 99 -cmoe --moe-cache-cpu-share 0 --moe-cache-mib 130000"
D="--setenv=HF_MC_PAR=8 --setenv=HF_MC_DIO=1"
log() { echo "$(date -u +%T) $*" | tee -a $L; }
until grep -q "w2d end" logs/phaseb/chainw2d.log 2>/dev/null; do sleep 20; done
log "w2e start"
run() { # TAG EXTRA_SETENV KLARGS
  local T=$1 E=$2; shift 2; local LOG=logs/phaseb/kl-$T.log; local T0=$(date +%s)
  systemctl --user reset-failed dsv4-kl 2>/dev/null
  systemd-run --user --unit=dsv4-kl --wait --collect --pipe -p WorkingDirectory=/data/dsv4 $D $E /data/dsv4/llama.cpp/build/bin/llama-perplexity "$@" $KC > $LOG 2>&1
  log "kl $T rc=$? $(( $(date +%s)-T0 ))s: $(grep -E "Mean    KLD|Same top p|Mean PPL\(Q\)  |Final estimate" $LOG | tr -s " " | tr "\n" ";")"
}
[ -s out/kl-mcref.kld ] || { run mcref "" --kl-divergence-base /data/dsv4/out/kl-mcref.kld.tmp && mv out/kl-mcref.kld.tmp out/kl-mcref.kld; }
grep -q "Mean    KLD" logs/phaseb/kl-mcctl.log 2>/dev/null || run mcctl "" --kl-divergence-base /data/dsv4/out/kl-mcref.kld --kl-divergence
grep -q "Mean    KLD" logs/phaseb/kl-mck4own.log 2>/dev/null || run mck4own "--setenv=HF_K=4 --setenv=HF_SLICE=1" --kl-divergence-base /data/dsv4/out/kl-mcref.kld --kl-divergence
log "w2e end"
