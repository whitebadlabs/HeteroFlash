#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# srv_point.sh TAG "ENV K=V ..." <llama-server args>   (BIN=stock|hf, default hf). Resumable: skips if out/srv-TAG.json exists.
TAG=$1; ENVS=$2; shift 2
cd /data/dsv4; mkdir -p out
OUT=out/srv-$TAG.json; [ -s $OUT ] && { echo "skip $TAG"; exit 0; }
if [ "${BIN:-hf}" = stock ]; then B=/data/dsv4/stock-bin/llama-server; LDP="--setenv=LD_LIBRARY_PATH=/data/dsv4/stock-bin"; else B=/data/dsv4/llama.cpp/build/bin/llama-server; LDP=""; fi
SE=""; for kv in $ENVS; do SE="$SE --setenv=$kv"; done
PORT=18290
systemctl --user reset-failed dsv4-srv 2>/dev/null
systemd-run --user --unit=dsv4-srv --collect -p KillSignal=SIGINT -p TimeoutStopSec=60 $LDP $SE \
  bash -c "exec $B --host 127.0.0.1 --port $PORT --jinja -np 1 --no-webui $* > /data/dsv4/logs/phaseb/srv-$TAG.log 2>&1"
( while systemctl --user is-active -q dsv4-srv; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ') $(grep -E '^(Cached|MemFree)' /proc/meminfo | tr -s ' ' | cut -d' ' -f2 | tr '\n' ' ') $(systemctl --user show dsv4-srv -p MemoryCurrent --value)"; sleep 5; done ) > logs/phaseb/mon-$TAG.txt &
MP=$!
T0=$(date +%s)
/data/tools/heteroflash/venv/bin/python -I scripts/bench_dsv4.py $PORT out/tmp-$TAG.json > logs/phaseb/bench-$TAG.log 2>&1 &
BP=$!
while kill -0 $BP 2>/dev/null; do systemctl --user is-active -q dsv4-srv || { sleep 2; kill $BP 2>/dev/null; echo "server exited" >> logs/phaseb/bench-$TAG.log; break; }; sleep 5; done
wait $BP; RC=$?
systemctl --user stop dsv4-srv; kill $MP 2>/dev/null
VMAX=$(awk '{print $2+$3}' logs/phaseb/mon-$TAG.txt | sort -n | tail -1)
if [ $RC = 0 ] && [ -s out/tmp-$TAG.json ]; then
  /data/tools/heteroflash/venv/bin/python -I -c "import json,sys; d=json.load(open('out/tmp-$TAG.json')); d.update(tag='$TAG', env='$ENVS', args=sys.argv[1], vram_mib_max=int('${VMAX:-0}'), wall_s=$(( $(date +%s)-T0 ))); json.dump(d,open('$OUT','w'),indent=1)" "$*"
  rm -f out/tmp-$TAG.json; echo "done $TAG $(grep SUMMARY logs/phaseb/bench-$TAG.log) vram=$VMAX"
else echo "FAIL $TAG rc=$RC"; tail -3 logs/phaseb/bench-$TAG.log; grep -iE "error|fail|abort" logs/phaseb/srv-$TAG.log | tail -5; fi
