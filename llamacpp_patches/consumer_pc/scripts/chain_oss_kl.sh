#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# gpt-oss-120b MXFP4 KL core chain. Reference = unmodified MXFP4 at top-4 (native format). Resumable.
cd /data/pc
EV="venv/bin/python -I scripts/evict.py models/*/*.gguf"
M=models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf
REF=out/oss-ref.kld
UB=${OSS_UB:-2048}
COMMON="-c 512 --chunks 32 -b $UB -ub $UB -t 6 -ngl 99 -cmoe"
MEMC=12g
# smoke: 4 chunks with the patch active
if ! grep -q "Final estimate" logs/smoke-oss.log 2>/dev/null; then
  $EV; NAME=smoke MEM=$MEMC scripts/dk env HF_K=2 HF_UNION=4 src/llama.cpp/build/bin/llama-perplexity -m $M -f data/eval7.txt -c 512 --chunks 4 -b $UB -ub $UB -t 6 -ngl 99 -cmoe > logs/smoke-oss.log 2>&1
  echo "oss smoke rc=$? $(grep -E 'Final estimate|error|CUDA error' logs/smoke-oss.log | head -2)"; $EV
fi
if [ ! -s $REF ]; then
  T0=$(date +%s); $EV
  NAME=ref MEM=$MEMC scripts/dk src/llama.cpp/build/bin/llama-perplexity -m $M -f data/eval7.txt $COMMON --kl-divergence-base $REF.tmp > logs/ref-oss.log 2>&1 && mv $REF.tmp $REF
  echo "oss ref rc=$? $(( $(date +%s)-T0 ))s"; $EV
fi
[ -s $REF ] || { echo "no oss ref"; exit 1; }
KP="scripts/kl_point.sh"
for k in 3 2; do
  $KP oss-k$k-plain $MEMC $REF "HF_K=$k" -m $M $COMMON
  $KP oss-k$k-union4 $MEMC $REF "HF_K=$k HF_UNION=4" -m $M $COMMON
done
venv/bin/python -I scripts/kl_summary.py | grep oss
echo CHAIN_OSS_KL_DONE
