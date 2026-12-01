#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Download DeepSeek-V4-Pro-0813 (official, MIT) pinned to revision 72e1d32, inside a memory-capped cgroup
# so its page cache cannot evict the HeteroFlash es cache. Caches live under /data/dsv4.
REV=72e1d3230f6c080a530b0a1d46f8eb4602340597
export HF_HOME=/data/dsv4/hf-home HF_XET_CACHE=/data/dsv4/hf-home/xet HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p $HF_HOME /data/models/deepseek-v4-pro
echo "$REV" > /data/models/deepseek-v4-pro.REVISION
date -u +"start %FT%TZ"
systemd-run --user --unit=dsv4-dl --wait --collect --pipe -p MemoryMax=8G -p MemorySwapMax=0 --setenv=HF_HOME --setenv=HF_XET_CACHE \
  --setenv=HF_XET_CHUNK_CACHE_SIZE_BYTES --setenv=HF_HUB_ENABLE_HF_TRANSFER \
  nice -n 10 ionice -c2 -n7 /data/tools/heteroflash/venv/bin/hf download deepseek-ai/DeepSeek-V4-Pro-0813 \
  --revision $REV --local-dir /data/models/deepseek-v4-pro --max-workers 8
rc=$?; date -u +"end %FT%TZ rc=$rc"
