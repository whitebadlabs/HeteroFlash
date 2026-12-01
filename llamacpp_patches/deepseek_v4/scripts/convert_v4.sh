#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Convert a V4-Pro HF dir to GGUF in a memory-capped cgroup (page cache cannot evict es), nice 19 / ionice idle, no GPU.
# usage: convert_v4.sh IN OUT UNIT MEMMAX STREAM(1|0) [extra converter args...]
IN=$1; OUT=$2; UNIT=$3; MEM=$4; STREAM=$5; shift 5
EXTRA=(); [ "$STREAM" = 1 ] || EXTRA=(--use-temp-file)
systemd-run --user --unit=$UNIT --wait --collect --pipe -p MemoryMax=$MEM -p MemorySwapMax=0 \
  --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 --setenv=PYTHONPATH=/data/dsv4/llama.cpp-conv/gguf-py \
  --setenv=HF_HOME=/data/dsv4/hf-home --setenv=TMPDIR=/data/dsv4/tmp --setenv=CUDA_VISIBLE_DEVICES= \
  --setenv=DSV4_STREAM_EXPERTS=$STREAM \
  nice -n 19 ionice -c3 /data/tools/heteroflash/venv/bin/python /data/dsv4/llama.cpp-conv/convert_hf_to_gguf.py "$IN" --outfile "$OUT" "${EXTRA[@]}" "$@"
echo "CONVERT_RC=$?"
