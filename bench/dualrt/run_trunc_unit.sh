#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-23 hook_trunc unit test + trunc kernel microbenchmark (bench/dualrt/test_trunc.py) in the serving image, container
# hf-trunc-test. Refuses while any other container runs. Truncated copies: /data/heteroflash/cache/trunc/out (-> /trunc).
H=/data/heteroflash/repo; C=/data/heteroflash/cache
if docker ps --format '{{.Names}}' | grep -q .; then echo "refusing: containers running"; docker ps --format '{{.Names}}'; exit 3; fi
docker run --rm --name hf-trunc-test --gpus all --ipc=host -e TORCH_EXTENSIONS_DIR=/ext -v $C/hf_ext:/ext \
  -v $H/bench/dualrt:/drt:ro -v /data/heteroflash/models/gguf:/gguf:ro -v $C/exl3hf:/cache/exl3hf:ro -v $C/trunc:/cache/trunc \
  -v $C/trunc/out:/trunc:ro -v $H/results/2026-11-17-dualrt:/out:ro -e OUT=/cache/trunc/${OUTNAME:-test_trunc}.json \
  --entrypoint python3 ${IMG:-local/hf-spark-native:1} /drt/test_trunc.py
