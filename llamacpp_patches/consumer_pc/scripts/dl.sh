#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
set -e
export HF_HOME=/data/pc/.hf
cd /data/pc
venv/bin/hf download ggml-org/gpt-oss-120b-GGUF --revision f59990363fbbb67f01bce03e5e7bf0929e3e320b --include "eagle3-gpt-oss-120b-Q8_0.gguf" --local-dir models/gpt-oss-120b
venv/bin/hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
venv/bin/hf download ggml-org/gpt-oss-120b-GGUF --revision f59990363fbbb67f01bce03e5e7bf0929e3e320b --include "gpt-oss-120b-MXFP4.gguf" --local-dir models/gpt-oss-120b
cd models && sha256sum gpt-oss-120b/*.gguf Qwen3-0.6B/model.safetensors > ../logs/dl.sha256
echo DL_DONE
