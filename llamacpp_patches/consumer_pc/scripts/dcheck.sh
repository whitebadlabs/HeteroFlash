#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# dcheck.sh TAG "<env>" args...  -> out/dc-TAG.json
TAG=$1; ENVS=$2; shift 2
cd /data/pc
[ -s out/dc-$TAG.json ] && exit 0
DE=""; for kv in $ENVS; do DE="$DE -e $kv"; done
docker rm -f genrig-srv >/dev/null 2>&1; venv/bin/python -I scripts/evict.py models/*/*.gguf
docker run -d --gpus all --name genrig-srv --memory=12g --memory-swap=12g --user 1000:1000 --network=host -e HOME=/data/pc $DE \
  -v /data/pc:/data/pc -w /data/pc local/genrig-cuda:1 src/llama.cpp/build/bin/llama-server --host 127.0.0.1 --port 18192 --jinja -np 1 --no-webui "$@" >/dev/null
venv/bin/python -I scripts/dcheck.py 18192 out/dc-$TAG.json
docker rm -f genrig-srv >/dev/null 2>&1; venv/bin/python -I scripts/evict.py models/*/*.gguf
