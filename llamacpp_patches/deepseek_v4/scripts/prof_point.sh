#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# prof_point.sh TAG "ENV K=V ..." <llama-server args>  (BIN=stock|hf). Starts the server, runs prof_decode.py, perf report, stops.
TAG=$1; ENVS=$2; shift 2
cd /data/dsv4; OUT=out/prof-$TAG.json; [ -s $OUT ] && { echo "skip $TAG"; exit 0; }
if [ "${BIN:-hf}" = stock ]; then B=/data/dsv4/stock-bin/llama-server; LDP="--setenv=LD_LIBRARY_PATH=/data/dsv4/stock-bin"; else B=/data/dsv4/llama.cpp/build/bin/llama-server; LDP=""; fi
SE=""; for kv in $ENVS; do SE="$SE --setenv=$kv"; done
PORT=18290
systemctl --user reset-failed dsv4-srv 2>/dev/null
systemd-run --user --unit=dsv4-srv --collect -p KillSignal=SIGINT -p TimeoutStopSec=60 -p WorkingDirectory=/data/dsv4 $LDP $SE \
  bash -c "exec $B --host 127.0.0.1 --port $PORT --jinja -np 1 --no-webui $* > /data/dsv4/logs/phaseb/srv-prof-$TAG.log 2>&1"
sleep 5; PID=$(systemctl --user show dsv4-srv -p MainPID --value)
timeout 3000 /data/tools/heteroflash/venv/bin/python -I scripts/prof_decode.py $PORT $PID $OUT ${NPRED:-96} > logs/phaseb/prof-$TAG.log 2>&1; RC=$?
systemctl --user stop dsv4-srv
if [ -f $OUT.perf ]; then sudo -n perf report -i $OUT.perf --stdio --no-children --sort dso,sym 2>/dev/null | grep -E "^ +[0-9]" | head -40 > logs/phaseb/perf-$TAG.txt; fi
echo "prof $TAG rc=$RC $(grep PROF logs/phaseb/prof-$TAG.log | cut -c1-400)"
