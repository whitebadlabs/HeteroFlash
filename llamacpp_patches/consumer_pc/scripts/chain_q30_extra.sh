#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# extra Qwen points: repeats, stock-binary control, load modes, best placement (+top-K, +spec), Q4-base KL.
cd /data/pc
EV="venv/bin/python -I scripts/evict.py models/*/*.gguf"
M=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
D=models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf
RP=scripts/run_point.sh
C="-m $M -c 4096 -t 6"
# repeats + stock control (stock-bin with its own libs)
$RP q30-auto-r2 12g "" $C
SRVBIN=src/stock-bin/llama-server $RP q30-auto-stock 12g "LD_LIBRARY_PATH=/data/pc/src/stock-bin" $C
$RP q30-cmoe-cache5000-r2 12g "" $C -ngl 99 -cmoe --moe-cache-mib 5000
$RP q30-ncmoe35-lmdio 12g "" $C -ngl 99 -ncmoe 35 -lm dio
for k in 6 4; do $RP q30-ncmoe35-k$k 12g "HF_K=$k HF_SLICE=1" $C -ngl 99 -ncmoe 35; done
CA="-ngl 99 -cmoe --moe-cache-mib 5500 --moe-cache-cpu-share 0.5"
$RP q30-c55-r2 12g "" $C $CA
$RP q30-cache5500-cs095 12g "" $C -ngl 99 -cmoe --moe-cache-mib 5500 --moe-cache-cpu-share 0.95
for k in 6 4; do $RP q30-c55-k$k 12g "HF_K=$k HF_SLICE=1" $C $CA; done
SP="-md $D --spec-type draft-simple -ngld 99 --spec-draft-n-max 4"
CB="-ngl 99 -cmoe --moe-cache-mib 4500 --moe-cache-cpu-share 0.5"
$RP q30-c45-nospec    12g "" $C $CB
$RP q30-c45-spec4     12g "" $C $CB $SP
$RP q30-c45-spec4-k4p 12g "HF_K=4" $C $CB $SP
$RP q30-c45-spec4-k4u 12g "HF_K=4 HF_UNION=5" $C $CB $SP
$RP q30-c45-spec4-k6p 12g "HF_K=6" $C $CB $SP
$RP q30-c45-spec4-k6u 12g "HF_K=6 HF_UNION=5" $C $CB $SP
$RP q30-c45-k4-slice  12g "HF_K=4 HF_SLICE=1" $C $CB
$RP q30-ncmoe37           12g "" $C -ngl 99 -ncmoe 37
$RP q30-ncmoe37-spec4     12g "" $C -ngl 99 -ncmoe 37 $SP
$RP q30-ncmoe37-spec4-k4p 12g "HF_K=4" $C -ngl 99 -ncmoe 37 $SP
$RP q30-ncmoe37-spec4-k4u 12g "HF_K=4 HF_UNION=5" $C -ngl 99 -ncmoe 37 $SP
# KL against the Q4_K_M top-8 model itself (isolates the expert-budget damage, comparable to gpt-oss and the paper)
COMMON="-c 512 --chunks 32 -b 2048 -ub 2048 -t 6 -ngl 99 -cmoe"
if [ ! -s out/q30-q4base.kld ]; then
  $EV; NAME=ref MEM=12g scripts/dk src/llama.cpp/build/bin/llama-perplexity -m $M -f data/eval7.txt $COMMON --kl-divergence-base out/q30-q4base.kld.tmp > logs/ref-q30-q4base.log 2>&1 && mv out/q30-q4base.kld.tmp out/q30-q4base.kld; $EV
fi
for k in 6 5 4 3 2; do
  scripts/kl_point.sh q4ref-q30-k$k-plain 12g out/q30-q4base.kld "HF_K=$k" -m $M $COMMON
  scripts/kl_point.sh q4ref-q30-k$k-union4 12g out/q30-q4base.kld "HF_K=$k HF_UNION=4" -m $M $COMMON
done
for k in 4 2; do scripts/kl_point.sh q4ref-q30-k$k-renorm 12g out/q30-q4base.kld "HF_K=$k HF_RENORM=1" -m $M $COMMON; done
echo CHAIN_Q30_EXTRA_DONE
