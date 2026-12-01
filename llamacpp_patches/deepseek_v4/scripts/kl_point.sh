#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# kl_point.sh TAG "ENV K=V ..." <llama-perplexity args>  base: /data/dsv4/out/kl-ref.kld (made by TAG=ref). Resumable.
TAG=$1; ENVS=$2; shift 2
cd /data/dsv4; mkdir -p out
LOG=logs/phaseb/kl-$TAG.log
if [ $TAG = ref ]; then [ -s /data/dsv4/out/kl-ref.kld ] && { echo "skip ref"; exit 0; }; KA="--kl-divergence-base /data/dsv4/out/kl-ref.kld.tmp"
else grep -q "Mean    KLD" $LOG 2>/dev/null && { echo "skip $TAG"; exit 0; }; KA="--kl-divergence-base /data/dsv4/out/kl-ref.kld --kl-divergence"; fi
SE=""; for kv in $ENVS; do SE="$SE --setenv=$kv"; done
T0=$(date +%s)
systemctl --user reset-failed dsv4-kl 2>/dev/null
systemd-run --user --unit=dsv4-kl --wait --collect --pipe -p WorkingDirectory=/data/dsv4 $SE /data/dsv4/llama.cpp/build/bin/llama-perplexity $KA "$@" > $LOG 2>&1
RC=$?; [ $TAG = ref ] && [ $RC = 0 ] && mv /data/dsv4/out/kl-ref.kld.tmp /data/dsv4/out/kl-ref.kld
echo "kl $TAG rc=$RC $(( $(date +%s)-T0 ))s: $(grep -E 'Mean    KLD|Same top p|Mean PPL\(Q\)|Final estimate' $LOG | tr -s ' ' | tr '\n' ';')"
