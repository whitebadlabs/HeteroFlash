#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# G4 part 2: router picks of the first 6 layers (3 hash + 3 learned) on CPU, 4 threads, memory-capped, no GPU.
systemd-run --user --unit=dsv4-route --wait --collect --pipe -p MemoryMax=24G -p MemorySwapMax=0 --setenv=CUDA_VISIBLE_DEVICES= \
  nice -n 19 ionice -c3 /data/dsv4/scripts/route_dump /data/dsv4/gguf/dsv4pro-trunc6.gguf /data/dsv4/logs/g4_tokens.i32 4096 \
  /data/dsv4/logs/g4_routes_trunc6.bin 4
echo "ROUTE_RC=$?"
