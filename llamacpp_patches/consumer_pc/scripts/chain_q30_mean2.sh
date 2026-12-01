#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# mean stand-in follow-up: zero-table check, calibration without the first tokens of each chunk, rank-conditioned calibration
cd /data/pc
M=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
REF=out/q30-ref.kld
COMMON="-c 512 --chunks 32 -b 2048 -ub 2048 -t 6 -ngl 99 -cmoe"
KP=scripts/kl_point.sh
[ -s out/q30-mean-zero.bin ] || venv/bin/python -I -c "
import numpy as np; h=np.fromfile('out/q30-mean.bin',dtype=np.int32,count=3); L,E,D=h
open('out/q30-mean-zero.bin','wb').write(h.tobytes()+np.zeros(L*E*D,np.float32).tobytes())"
$KP q30-q4-k4-plain-meanzero 12g $REF "HF_K=4 HF_MEAN=out/q30-mean-zero.bin" -m $M $COMMON
cal() { # name env...
  [ -s out/$1.bin ] && return
  NAME=calib MEM=12g scripts/dk env HF_CALIB=out/$1.bin "${@:2}" src/llama.cpp/build/bin/llama-perplexity -m $M -f data/q_imatrix_calib.txt -c 512 --chunks 48 -b 2048 -ub 2048 -t 6 -ngl 99 -cmoe > logs/calib-$1.log 2>&1
  echo "calib $1 rc=$?"
}
cal q30-mean-s8 HF_CALIB_SKIP=8
cal q30-mean-r4s8 HF_CALIB_SKIP=8 HF_CALIB_MINRANK=4
cal q30-mean-r2s8 HF_CALIB_SKIP=8 HF_CALIB_MINRANK=2
for t in s8 r4s8; do
  $KP q30-q4-k4-plain-mean$t 12g $REF "HF_K=4 HF_MEAN=out/q30-mean-$t.bin" -m $M $COMMON
  $KP q30-q4-k4-union4-mean$t 12g $REF "HF_K=4 HF_UNION=4 HF_MEAN=out/q30-mean-$t.bin" -m $M $COMMON
done
$KP q30-q4-k2-plain-means8 12g $REF "HF_K=2 HF_MEAN=out/q30-mean-s8.bin" -m $M $COMMON
$KP q30-q4-k2-plain-meanr2s8 12g $REF "HF_K=2 HF_MEAN=out/q30-mean-r2s8.bin" -m $M $COMMON
$KP q30-q4-k6-plain-meanr4s8 12g $REF "HF_K=6 HF_MEAN=out/q30-mean-r4s8.bin" -m $M $COMMON
echo CHAIN_Q30_MEAN2_DONE
