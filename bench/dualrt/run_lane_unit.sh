#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 hook_lane unit test (GPU container hf-lane-test): test_lane.py against hook_lane/hf_drt.cu. Output: $1 (json last line)
D=/data/heteroflash/repo/bench/dualrt; C=/data/heteroflash/cache
timeout -k 30 1500 docker run --rm --name hf-lane-test --gpus all --ipc=host -e TORCH_EXTENSIONS_DIR=/ext -v $C/hf_ext:/ext -v $D:/drt:ro \
  --entrypoint python3 local/hf-spark-native:1 /drt/test_lane.py /drt/hook_lane/hf_drt.cu > $1 2>&1
tail -1 $1
