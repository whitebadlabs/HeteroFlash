#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 hook_iq2t unit test + IQ2 kernel microbenchmark (bench/dualrt/test_iq2t.py) in the serving image, container
# hf-iq2t-test. Refuses while any other container runs.
H=/data/heteroflash/repo; C=/data/heteroflash/cache
SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd
if docker ps --format '{{.Names}}' | grep -q .; then echo "refusing: containers running"; docker ps --format '{{.Names}}'; exit 3; fi
docker run --rm --name hf-iq2t-test --gpus all --ipc=host -e TORCH_EXTENSIONS_DIR=/ext -v $C/hf_ext:/ext \
  -v $H/bench/dualrt:/drt:ro -v $SD:/m:ro -v /data/heteroflash/models/gguf:/gguf:ro -v $C/exl3hf:/cache/exl3hf:ro -v $C/iq2t:/cache/iq2t \
  -v $H/results/2026-11-17-dualrt:/out:ro -e OUT=/cache/iq2t/${OUTNAME:-test_iq2t}.json \
  --entrypoint python3 ${IMG:-local/hf-spark-native:1} /drt/test_iq2t.py
