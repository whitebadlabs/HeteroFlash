#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# kl_point.sh TAG MEM BASE.kld "<env KEY=VAL ...>" <llama-perplexity args...>   (base must exist)
TAG=$1; MEMCAP=$2; BASE=$3; ENVS=$4; shift 4
cd /data/pc
LOG=logs/kl-$TAG.log
grep -q "Mean    KLD" $LOG 2>/dev/null && { echo "skip $TAG (done)"; exit 0; }
DE=""; for kv in $ENVS; do DE="$DE -e $kv"; done
T0=$(date +%s)
docker rm -f genrig-kl >/dev/null 2>&1
venv/bin/python -I scripts/evict.py models/*/*.gguf
docker run --rm --gpus all --name genrig-kl --memory=$MEMCAP --memory-swap=$MEMCAP --user 1000:1000 \
  -e HOME=/data/pc $DE -v /data/pc:/data/pc -v /data/models:/data/models:ro -w /data/pc local/genrig-cuda:1 \
  src/llama.cpp/build/bin/llama-perplexity --kl-divergence-base $BASE --kl-divergence "$@" > $LOG 2>&1
RC=$?; venv/bin/python -I scripts/evict.py models/*/*.gguf
echo "kl $TAG rc=$RC $(( $(date +%s)-T0 ))s: $(grep -E 'Mean    KLD|Same top p|Mean PPL\(Q\)' $LOG | tr -s ' ' | tr '\n' ';')"
