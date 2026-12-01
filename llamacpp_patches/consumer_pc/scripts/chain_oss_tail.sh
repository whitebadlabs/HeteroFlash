#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# optional gpt-oss KL tail: renorm, top-1, sink-free rank-matched mean stand-in, base self-check
cd /data/pc
EV="venv/bin/python -I scripts/evict.py models/*/*.gguf"
M=models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf
REF=out/oss-ref.kld
UB=${OSS_UB:-2048}
COMMON="-c 512 --chunks 32 -b $UB -ub $UB -t 6 -ngl 99 -cmoe"
KP="scripts/kl_point.sh"
# TTFT lever for streamed experts: one 2048-token ubatch streams the experts once per 2K prompt instead of 4 times
export NPRED=64 BENCH_REPS=1 BENCH_TTFT_REPS=1
Q=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
for k in 6 4; do NPRED=192 BENCH_REPS=2 BENCH_TTFT_REPS=3 scripts/run_point.sh q30-c55cs095-k$k 12g "HF_K=$k HF_SLICE=1" -m $Q -c 4096 -t 6 -ngl 99 -cmoe --moe-cache-mib 5500 --moe-cache-cpu-share 0.95; done
scripts/run_point.sh oss-auto-k2 12g "HF_K=2 HF_SLICE=1" -m $M -c 4096 -t 6
scripts/run_point.sh oss-auto-k3 12g "HF_K=3 HF_SLICE=1" -m $M -c 4096 -t 6
scripts/run_point.sh oss-cmoe-ub2048 12g "" -m $M -c 4096 -t 6 -ngl 99 -cmoe -b 2048 -ub 2048
scripts/run_point.sh oss-cmoe-ub2048-k2 12g "HF_K=2 HF_SLICE=1" -m $M -c 4096 -t 6 -ngl 99 -cmoe -b 2048 -ub 2048
for k in 3 2; do $KP oss-k$k-renorm 12g $REF "HF_K=$k HF_RENORM=1" -m $M $COMMON; done
$KP oss-k1-plain 12g $REF "HF_K=1" -m $M $COMMON
$KP oss-k1-union4 12g $REF "HF_K=1 HF_UNION=4" -m $M $COMMON
if [ ! -s out/oss-mean-r2s8.bin ]; then
  $EV; NAME=calib MEM=12g scripts/dk env HF_CALIB=out/oss-mean-r2s8.bin HF_CALIB_SKIP=8 HF_CALIB_MINRANK=2 src/llama.cpp/build/bin/llama-perplexity -m $M -f data/q_imatrix_calib.txt -c 512 --chunks 48 -b $UB -ub $UB -t 6 -ngl 99 -cmoe > logs/calib-oss.log 2>&1
  echo "oss calib rc=$?"; $EV
fi
if [ ! -s out/oss-evalcounts.bin ]; then
  $EV; NAME=calib MEM=12g scripts/dk env HF_CALIB=out/oss-evalcounts.bin src/llama.cpp/build/bin/llama-perplexity -m $M -f data/eval7.txt $COMMON > logs/evalcounts-oss.log 2>&1
  echo "oss evalcounts rc=$?"; $EV
fi
$KP oss-k2-plain-meanr2s8 12g $REF "HF_K=2 HF_MEAN=out/oss-mean-r2s8.bin" -m $M $COMMON
$KP oss-k2-union4-meanr2s8 12g $REF "HF_K=2 HF_UNION=4 HF_MEAN=out/oss-mean-r2s8.bin" -m $M $COMMON
venv/bin/python -I scripts/kl_summary.py | grep oss
echo CHAIN_OSS_TAIL_DONE
