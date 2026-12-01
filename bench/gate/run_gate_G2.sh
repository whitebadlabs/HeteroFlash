#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-28 gate G2: spec boot (same settings as G1) for task anchoring: gsm8k 150, humaneval 164 (executed in a --network none container), ifeval 100, longkv 30 at ref, ref (repeat = self-flip floor), k8, L46, L32, k2. Resumable per item.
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
fwait() {  # 2026-11-29: wait (poll, log every 30 min) while any container other than jupyter / perfproj-dl / our own is up
  local i=0 o
  while o=$(docker ps --format '{{.Names}}' | grep -vxE 'jupyter|perfproj-dl|hf-drt|hf-gate-tooleval|hf-gate-exec') && [ -n "$o" ]; do
    [ $((i % 60)) = 0 ] && echo "$(date -u +%H:%M:%SZ) waiting for foreign container(s): $(echo $o | tr '\n' ' ')" >> $L; i=$((i + 1)); sleep 30; done; }
export HF_SPLIT_GO=kvb,nvg HF_SPLIT_RW=kvb=2,eh=4,nvq=2,nvo=4 OPT=1,1,3,0 FOREIGN_OK="jupyter|perfproj-dl"
fwait
rm -f $OUT/$TAG.stop
bash $D/boot_lane.sh $TAG > $FO/${TAG}_boot.log 2>&1 & BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "$(t) BOOT FAILED $TAG" >> $L; touch $OUT/$TAG.stop; exit 1; }
echo "$(t) $TAG ready" >> $L
R4="4 0 0 1 1 0 0 0"; K3="3 0 0 1 1 0 0 0"; K8="8 0 0 1 1 0 0 0"; K2="2 0 0 1 1 0 0 0"
task() {  # $1 point $2 DROP $3 LD
  setp "$2" "$3"
  for k in gsm8k humaneval ifeval longkv; do
    f=$R/${TAG}_$1_$k.jsonl; n=$(wc -l < $GD/../../data/gate/tasks/$k.jsonl)
    [ "$(wc -l < $f 2>/dev/null)" = "$n" ] || python3 -I $GD/gate_tasks.py run $k $f >> $R/${TAG}_tasks.err 2>&1
    echo "$(t) task $1 $k: $(wc -l < $f) / $n, ok $(grep -c ok: true $f)" >> $L
  done
  [ -s $R/${TAG}_$1_humaneval_exec.jsonl ] || docker run --rm --name hf-gate-exec --network none --user $(id -u):$(id -g) -v $H:/data/heteroflash/repo \
    --entrypoint python3 $IMG -I $GD/gate_tasks.py exec $R/${TAG}_$1_humaneval.jsonl $R/${TAG}_$1_humaneval_exec.jsonl >> $L 2>&1; }
task ref "$R4" 0; task k8 "$K8" 0; task L32 "$K3" 2; task L46 "$R4" 2; task k2 "$K2" 0; task ref2 "$R4" 0
touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; cp $OUT/${TAG}_serve.log $R/ 2>/dev/null
# 2026-11-29 added after gf1: the 16K clean repeat (lb_clean2) was NOT identical to lb_clean (direct KL 0.056). gl1 = agree boot (MML 16448)
# with 3 back-to-back clean 16K passes, then kv 1.0, then clean again: separates run-to-run nondeterminism from fault-state carry-over.
R="4 0 0 1 1 0 0 0"; TC="tcov none"
for i in $(seq 60); do docker ps -q --filter name=^hf-drt$ | grep -q . || break; sleep 5; done
fwait
MML=16448 TAG=gl1 timeout -k 60 3h bash $GD/run_gate_quality.sh "lb_r1|$R|$TC|0 1 3 0|0|1|none|lb2" "lb_r2|$R|$TC|0 1 3 0|0|1|none|lb2" \
  "lb_r3|$R|$TC|0 1 3 0|0|1|none|lb2" "lb_rkv|$R|$TC|0 1 3 0|0|1|kv 1.0|lb2" "lb_r4|$R|$TC|0 1 3 0|0|1|none|lb2" > $FO/gl1_run.log 2>&1
echo "$(t) gl1: $(grep -h "DONE gl1\|FAILED" $FO/gl1_run.log | tr "\n" " ")" >> $L
echo "$(t) G2 script end"
