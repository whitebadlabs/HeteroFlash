#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Convert the truncated V4-Pro dir to GGUF in a memory-capped cgroup (page cache cannot evict es), 4 threads, nice 19, no GPU.
IN=$1; OUT=$2
systemd-run --user --unit=dsv4-conv --wait --collect --pipe -p MemoryMax=16G -p MemorySwapMax=0 \
  --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 --setenv=PYTHONPATH=/data/dsv4/llama.cpp-conv/gguf-py \
  --setenv=HF_HOME=/data/dsv4/hf-home --setenv=TMPDIR=/data/dsv4/tmp --setenv=CUDA_VISIBLE_DEVICES= \
  nice -n 19 ionice -c3 /data/tools/heteroflash/venv/bin/python /data/dsv4/llama.cpp-conv/convert_hf_to_gguf.py "$IN" --outfile "$OUT" --use-temp-file
echo "CONVERT_RC=$?"
