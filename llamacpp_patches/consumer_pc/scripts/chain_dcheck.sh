#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
cd /data/pc
M=models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf
C="-m $M -c 4096 -t 6"
CA="-ngl 99 -cmoe --moe-cache-mib 5500 --moe-cache-cpu-share 0.95"
DC=scripts/dcheck.sh
$DC n35-k8 "" $C -ngl 99 -ncmoe 35
$DC n35-k8b "" $C -ngl 99 -ncmoe 35
$DC c95-k8 "" $C $CA
$DC n35-k4s "HF_K=4 HF_SLICE=1" $C -ngl 99 -ncmoe 35
$DC c95-k4s "HF_K=4 HF_SLICE=1" $C $CA
$DC c95-k4m "HF_K=4" $C $CA
$DC n35-k4m "HF_K=4" $C -ngl 99 -ncmoe 35
venv/bin/python -I scripts/dcompare.py n35-k8:n35-k8b n35-k8:c95-k8 n35-k4s:c95-k4s n35-k4s:n35-k4m n35-k4s:c95-k4m n35-k8:n35-k4s
echo DCHECK_DONE
