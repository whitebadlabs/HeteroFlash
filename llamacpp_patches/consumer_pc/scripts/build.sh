#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
set -e
cd /data/pc/src/llama.cpp
cmake -S . -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=ON -DLLAMA_BUILD_TESTS=OFF > /data/pc/logs/cmake.log 2>&1
cmake --build build -j 10 --target llama-bench llama-perplexity llama-server llama-cli llama-quantize llama-gguf-split llama-imatrix llama-completion 2>&1 | tail -5
