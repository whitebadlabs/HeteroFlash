#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Qwen3-30B-A3B KL chain: BF16 reference, Q4_K_M baseline, top-K variants, calibration, mean stand-in. Resumable (skips done points).
cd /data/pc
M=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
B=models/qwen3-30b/Qwen3-30B-A3B-BF16.gguf
REF=out/q30-ref.kld
COMMON="-c 512 --chunks 32 -b 2048 -ub 2048 -t 6 -ngl 99 -cmoe"
MEMC=12g
if [ ! -s $REF ]; then
  echo "ref start $(date)"
  T0=$(date +%s)
  NAME=ref MEM=$MEMC scripts/dk src/llama.cpp/build/bin/llama-perplexity -m $B -f data/eval7.txt $COMMON --kl-divergence-base $REF.tmp > logs/ref-q30.log 2>&1 && mv $REF.tmp $REF
  echo "ref done rc=$? $(( $(date +%s)-T0 ))s"
fi
[ -s $REF ] || { echo "no ref"; exit 1; }
KP="scripts/kl_point.sh"
$KP q30-q4-base $MEMC $REF "" -m $M $COMMON
for k in 6 5 4 3 2; do $KP q30-q4-k$k-plain $MEMC $REF "HF_K=$k" -m $M $COMMON; done
for k in 6 5 4 3 2; do $KP q30-q4-k$k-union4 $MEMC $REF "HF_K=$k HF_UNION=4" -m $M $COMMON; done
for k in 6 4 2; do $KP q30-q4-k$k-renorm $MEMC $REF "HF_K=$k HF_RENORM=1" -m $M $COMMON; done
$KP q30-q4-k4-slice $MEMC $REF "HF_K=4 HF_SLICE=1" -m $M $COMMON
# calibration (disjoint text): per-expert counts + mean outputs
if [ ! -s out/q30-mean.bin ]; then
  NAME=calib MEM=$MEMC scripts/dk env HF_CALIB=out/q30-mean.bin src/llama.cpp/build/bin/llama-perplexity -m $M -f data/q_imatrix_calib.txt -c 512 --chunks 48 -b 2048 -ub 2048 -t 6 -ngl 99 -cmoe > logs/calib-q30.log 2>&1
  echo "calib rc=$?"
fi
if [ ! -s out/q30-evalcounts.bin ]; then
  NAME=calib MEM=$MEMC scripts/dk env HF_CALIB=out/q30-evalcounts.bin src/llama.cpp/build/bin/llama-perplexity -m $M -f data/eval7.txt $COMMON > logs/evalcounts-q30.log 2>&1
  echo "evalcounts rc=$?"
fi
for k in 6 4 3 2; do $KP q30-q4-k$k-plain-mean $MEMC $REF "HF_K=$k HF_MEAN=out/q30-mean.bin" -m $M $COMMON; done
for k in 6 4 3 2; do $KP q30-q4-k$k-union4-mean $MEMC $REF "HF_K=$k HF_UNION=4 HF_MEAN=out/q30-mean.bin" -m $M $COMMON; done
venv/bin/python -I scripts/kl_summary.py
echo CHAIN_Q30_KL_DONE
