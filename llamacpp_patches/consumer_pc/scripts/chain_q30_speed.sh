#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Qwen3-30B-A3B Q4_K_M speed chain on the consumer PC (c=1 decode, 2K TTFT). Resumable.
cd /data/pc
M=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
D=models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf
MEMC=12g
RP=scripts/run_point.sh
C="-m $M -c 4096 -t 6"
NC=${NC:-35}            # static layer split: experts of the first NC layers on the CPU
$RP q30-auto            $MEMC "" $C
$RP q30-auto-pf         $MEMC "HF_PREFETCH=1" $C
$RP q30-cmoe            $MEMC "" $C -ngl 99 -cmoe
$RP q30-ncmoe$NC        $MEMC "" $C -ngl 99 -ncmoe $NC
$RP q30-cmoe-cache5000  $MEMC "" $C -ngl 99 -cmoe --moe-cache-mib 5000
$RP q30-cmoe-cache5500-cs05  $MEMC "" $C -ngl 99 -cmoe --moe-cache-mib 5500 --moe-cache-cpu-share 0.5
$RP q30-ncmoe$NC-lmnone $MEMC "" $C -ngl 99 -ncmoe $NC -lm none
for k in 6 4; do $RP q30-ncmoe$NC-k$k $MEMC "HF_K=$k HF_SLICE=1" $C -ngl 99 -ncmoe $NC; done
for k in 6 4; do $RP q30-cache5000-k$k $MEMC "HF_K=$k HF_SLICE=1" $C -ngl 99 -cmoe --moe-cache-mib 5000; done
SP="-md $D --spec-type draft-simple -ngld 99 --spec-draft-n-max 4"
$RP q30-ncmoe$NC-spec4      $MEMC "" $C -ngl 99 -ncmoe $NC $SP
$RP q30-ncmoe$NC-spec4-k4u  $MEMC "HF_K=4 HF_UNION=5" $C -ngl 99 -ncmoe $NC $SP
$RP q30-ncmoe$NC-spec4-k4p  $MEMC "HF_K=4" $C -ngl 99 -ncmoe $NC $SP
echo CHAIN_Q30_SPEED_DONE
