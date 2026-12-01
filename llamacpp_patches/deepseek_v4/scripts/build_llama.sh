#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# CUDA (SM120) + CPU build of a fresh llama.cpp for DeepSeek-V4-Pro. Nice'd; no GPU is used to build.
export PATH=/data/tools/heteroflash/venv/bin:/usr/local/cuda-13.4/bin:$PATH
cd /data/dsv4/llama.cpp || exit 1
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DGGML_NATIVE=ON -DGGML_RPC=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc > build.log 2>&1 &&
nice -n 19 cmake --build build -j 4 --target llama-server llama-cli llama-bench llama-perplexity llama-gguf-split llama-quantize >> build.log 2>&1 && echo BUILD_OK >> build.log || echo BUILD_FAIL >> build.log
