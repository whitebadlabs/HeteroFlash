#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# gpt-oss-120b speed chain: 63 GB model, ~12 GB RAM cap, 8 GB VRAM -> experts stream from NVMe via mmap. Resumable.
cd /data/pc
M=models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf
E=models/gpt-oss-120b/eagle3-gpt-oss-120b-Q8_0.gguf
MEMC=12g
RP=scripts/run_point.sh
export NPRED=64 BENCH_REPS=1 BENCH_TTFT_REPS=1
C="-m $M -c 4096 -t 6"
$RP oss-auto              $MEMC "" $C
$RP oss-cmoe              $MEMC "" $C -ngl 99 -cmoe
$RP oss-cmoe-pf           $MEMC "HF_PREFETCH=1" $C -ngl 99 -cmoe
$RP oss-cmoe-cache5000    $MEMC "" $C -ngl 99 -cmoe --moe-cache-mib 5000
for k in 3 2; do $RP oss-cmoe-k$k $MEMC "HF_K=$k HF_SLICE=1" $C -ngl 99 -cmoe; done
for k in 3 2; do $RP oss-cmoe-pf-k$k $MEMC "HF_K=$k HF_SLICE=1 HF_PREFETCH=1" $C -ngl 99 -cmoe; done
for k in 2; do $RP oss-cache5000-k$k $MEMC "HF_K=$k HF_SLICE=1" $C -ngl 99 -cmoe --moe-cache-mib 5000; done
SP="--spec-type draft-eagle3 -md $E -ngld 99 --spec-draft-n-max 3"
$RP oss-cmoe-eagle3       $MEMC "" $C -ngl 99 -cmoe $SP
$RP oss-cmoe-eagle3-k2u   $MEMC "HF_K=2 HF_UNION=4" $C -ngl 99 -cmoe $SP
echo CHAIN_OSS_SPEED_DONE
