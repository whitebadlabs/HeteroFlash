#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
set -e
cd /data/pc
C=src/llama.cpp/convert_hf_to_gguf.py
[ -f models/qwen3-0.6b/Qwen3-0.6B-BF16.gguf ] || venv/bin/python $C models/Qwen3-0.6B --outtype bf16 --outfile models/qwen3-0.6b/Qwen3-0.6B-BF16.gguf > logs/conv06.log 2>&1
[ -f models/qwen3-30b/Qwen3-30B-A3B-BF16.gguf ] || venv/bin/python $C /data/models/Qwen3-30B-A3B --outtype bf16 --outfile models/qwen3-30b/Qwen3-30B-A3B-BF16.gguf > logs/conv30.log 2>&1
echo CONVERT_DONE
