#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
set -e
cd /data/pc
Q=src/stock-bin/llama-quantize
[ -f models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf ] || $Q models/qwen3-0.6b/Qwen3-0.6B-BF16.gguf models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf Q8_0 6 > logs/quant06.log 2>&1
[ -f models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf ] || $Q models/qwen3-30b/Qwen3-30B-A3B-BF16.gguf models/qwen3-30b/Qwen3-30B-A3B-Q4_K_M.gguf Q4_K_M 6 > logs/quant30.log 2>&1
echo QUANT_DONE
