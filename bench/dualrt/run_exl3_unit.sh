#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-19 hook_exl3 unit test + kernel microbenchmark (bench/dualrt/test_exl3.py) in the serving image, container
# hf-exl3-test. Refuses while any other container runs (never touches hf-drt).
H=/data/heteroflash/repo; C=/data/heteroflash/cache
X3=${X3:-/data/heteroflash/models/exl3/GLM-5.3-Flash-EXL3-TR3-3.5bpw}
if docker ps --format '{{.Names}}' | grep -q .; then echo "refusing: containers running"; docker ps --format '{{.Names}}'; exit 3; fi
docker run --rm --name hf-exl3-test --gpus all --ipc=host -e TORCH_EXTENSIONS_DIR=/ext -v $C/hf_ext:/ext \
  -v $H/bench/dualrt:/drt:ro -v $X3:/exl3:ro -v /data/heteroflash/models/gguf:/gguf:ro -v $C/exl3hf:/cache/exl3hf \
  -v $H/results/2026-11-17-dualrt:/out:ro -e OUT=/cache/exl3hf/${OUTNAME:-test_exl3}.json -e SPES=${SPES:-4,6,8,12} \
  --entrypoint python3 ${IMG:-local/hf-spark-native:1} /drt/test_exl3.py
