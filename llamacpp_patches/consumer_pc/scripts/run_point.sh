#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# run_point.sh TAG MEM "<env KEY=VAL ...>" <llama-server args...>
# starts llama-server in the genrig container, benches it, records VRAM + cgroup memory peak, stops it.
TAG=$1; MEMCAP=$2; ENVS=$3; shift 3
cd /data/pc
OUT=out/srv-$TAG.json
[ -f $OUT ] && { echo "skip $TAG (done)"; exit 0; }
PORT=18190
DE=""; for kv in $ENVS; do DE="$DE -e $kv"; done
docker rm -f genrig-srv >/dev/null 2>&1
venv/bin/python -I scripts/evict.py models/*/*.gguf
docker run -d --gpus all --name genrig-srv --stop-signal SIGINT --memory=$MEMCAP --memory-swap=$MEMCAP --user 1000:1000 --network=host \
  -e HOME=/data/pc $DE -v /data/pc:/data/pc -v /data/models:/data/models:ro -w /data/pc local/genrig-cuda:1 \
  ${SRVBIN:-src/llama.cpp/build/bin/llama-server} --host 127.0.0.1 --port $PORT --jinja -np 1 --no-webui "$@" > /dev/null
CID=$(docker inspect -f '{{.Id}}' genrig-srv)
( while docker inspect genrig-srv >/dev/null 2>&1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) > logs/vram-$TAG.txt &
( while docker inspect genrig-srv >/dev/null 2>&1; do P=$(pgrep -f "llama-server --host 127.0.0.1 --port $PORT" | head -1); [ -n "$P" ] && grep -E "VmRSS|RssAnon|RssFile" /proc/$P/status | tr -s " " | tr "\n" " " && echo; sleep 2; done ) > logs/rss-$TAG.txt &
RP=$!
VP=$!
venv/bin/python -I scripts/bench_server.py $PORT out/tmp-$TAG.json ${NPRED:-192} > logs/bench-$TAG.log 2>&1 &
BP=$!
while kill -0 $BP 2>/dev/null; do
  if [ "$(docker inspect -f '{{.State.Running}}' genrig-srv 2>/dev/null)" != "true" ]; then sleep 2; kill $BP 2>/dev/null; echo "server exited: $(docker inspect -f 'oom={{.State.OOMKilled}} code={{.State.ExitCode}}' genrig-srv)" >> logs/bench-$TAG.log; break; fi
  sleep 5
done
wait $BP; RC=$?
PEAK=$(cat /sys/fs/cgroup/system.slice/docker-$CID.scope/memory.peak 2>/dev/null)
docker stop -t 30 genrig-srv >/dev/null 2>&1
docker logs genrig-srv > logs/srv-$TAG.log 2>&1
docker rm -f genrig-srv >/dev/null 2>&1
venv/bin/python -I scripts/evict.py models/*/*.gguf
kill $VP $RP 2>/dev/null
RMAX=$(awk '{print $2}' logs/rss-$TAG.txt | sort -n | tail -1); AMAX=$(awk '{print $5}' logs/rss-$TAG.txt | sort -n | tail -1)
VMAX=$(sort -n logs/vram-$TAG.txt | tail -1)
if [ $RC -eq 0 ]; then
  venv/bin/python -I -c "import json,sys; d=json.load(open('out/tmp-$TAG.json')); d['tag']='$TAG'; d['vram_mib_max']=int('${VMAX:-0}'); d['ram_peak_bytes']=int('${PEAK:-0}'); d['rss_kb_max']=int('${RMAX:-0}'); d['rss_anon_kb_max']=int('${AMAX:-0}'); d['args']=sys.argv[1]; d['env']='$ENVS'; json.dump(d,open('$OUT','w'),indent=1)" "$*"
  \rm -f out/tmp-$TAG.json
  echo "done $TAG: $(grep SUMMARY logs/bench-$TAG.log) vram=$VMAX rss_kb=$RMAX anon_kb=$AMAX"
else
  echo "FAIL $TAG rc=$RC"; tail -5 logs/bench-$TAG.log; tail -5 logs/srv-$TAG.log
fi
