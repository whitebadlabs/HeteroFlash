#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-29 gate G3 (supplement): spec boot as G2 (TAG gg2 file names) to redo ref humaneval (the G2 ref pass sent 5 stop strings; server max 4 -> HTTP 400).
# results/2026-11-26-toolval tv1): B1 generation smoke at every point, prefix-cache repeat of ref, request-level generation-path faults
H=/data/heteroflash/repo; FO=${FO:-$H/results/2026-11-28-gate}; D=$H/bench/dualrt; GD=$H/bench/gate; OUT=$H/results/2026-11-17-dualrt
B=/data/heteroflash/cache/llmbench/src; IMG=local/hf-spark-native:1; TAG=gg2; L=$FO/chain.log; R=$FO/runs; mkdir -p $R
t() { date -u +%H:%M:%SZ; }
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
setp() {  # $1 DROP $2 LD
  echo "1 0 0" > $OUT/drt_gates.req; echo "0.5 -1" > $OUT/drt_ab.req; echo "$1" > $OUT/drt_drop.req; echo "none $2 1" > $OUT/drt_defer.req
  for i in $(seq 60); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_drop.req ] || [ -e $OUT/drt_defer.req ] || break; done; }
tooleval() {  # $1 name $2 DROP $3 LD $4 parallel
  local RT=$FO/tooleval_$1; [ -s $RT/benchmark_results.json ] && grep -q '"final_score"' $RT/benchmark_results.json && return 0
  rm -rf $RT; mkdir -p $RT; setp "$2" "$3"
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $RT/stats0.json
  echo "$(t) tool-eval $1 (parallel $4) start" >> $L
  timeout 9000 docker run --rm --name hf-gate-tooleval --network host -v $B:/b:ro -v $RT:/r -w /r -e LLM_BENCH_NO_UPDATE_CHECK=1 --entrypoint bash $IMG -c \
    "pip install -q httpx rich psutil >/dev/null 2>&1; python3 /b/llm_decode_bench.py --host 127.0.0.1 --port 8095 --model GLM-5.3-Flash \
     --tool-eval --tool-eval-parallel $4 --display-mode plain" > $RT/tooleval.log 2>&1
  local rc=$?; touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $RT/stats1.json
  echo "$(t) tool-eval $1 exit $rc: $(grep -m1 -o "[0-9]*/100[^│]*" $RT/tooleval.log | head -1)" >> $L; }
export HF_SPLIT_GO=kvb,nvg HF_SPLIT_RW=kvb=2,eh=4,nvq=2,nvo=4 OPT=1,1,3,0 FOREIGN_OK="jupyter|perfproj-dl"
rm -f $OUT/$TAG.stop
bash $D/boot_lane.sh $TAG > $FO/${TAG}_boot.log 2>&1 & BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "$(t) BOOT FAILED $TAG" >> $L; touch $OUT/$TAG.stop; exit 1; }
echo "$(t) $TAG ready" >> $L
setp "4 0 0 1 1 0 0 0" 0
f=$R/${TAG}_ref_humaneval.jsonl; rm -f $f $R/${TAG}_ref_humaneval_exec.jsonl
python3 -I $GD/gate_tasks.py run humaneval $f >> $R/${TAG}_tasks.err 2>&1
echo "$(t) G3 task ref humaneval: $(wc -l < $f) / 164" >> $L
docker run --rm --name hf-gate-exec --network none --user $(id -u):$(id -g) -v $H:/data/heteroflash/repo \
  --entrypoint python3 $IMG -I $GD/gate_tasks.py exec $f $R/${TAG}_ref_humaneval_exec.jsonl >> $L 2>&1
touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1
touch $FO/G3.done; echo "$(t) G3 done"
