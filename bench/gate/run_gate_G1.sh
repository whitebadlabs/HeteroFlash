#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-28 gate G1: one spec-mode boot (boot_lane.sh = production hook_lane, SD checkpoint, MTP-3, CUDA graphs, lt1 settings as
# results/2026-11-26-toolval tv1): B1 generation smoke at every point, prefix-cache repeat of ref, request-level generation-path faults
# on ref, then tool-eval-bench (leaderboard, seed 42): ref x2 parallel 4 + ref x1 parallel 1 (repeat floor), L32 / L46 / k8 / k2 parallel 4.
# Resumable: finished outputs are skipped (gen: runs/gg1_NAME_gen.jsonl with 32 lines; tool-eval: tooleval_NAME/benchmark_results.json).
H=/data/heteroflash/repo; FO=${FO:-$H/results/2026-11-28-gate}; D=$H/bench/dualrt; GD=$H/bench/gate; OUT=$H/results/2026-11-17-dualrt
B=/data/heteroflash/cache/llmbench/src; IMG=local/hf-spark-native:1; TAG=gg1; L=$FO/chain.log; R=$FO/runs; mkdir -p $R
t() { date -u +%H:%M:%SZ; }
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
setp() {  # $1 DROP $2 LD
  echo "1 0 0" > $OUT/drt_gates.req; echo "0.5 -1" > $OUT/drt_ab.req; echo "$1" > $OUT/drt_drop.req; echo "none $2 1" > $OUT/drt_defer.req
  for i in $(seq 60); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_drop.req ] || [ -e $OUT/drt_defer.req ] || break; done; }
gen() {  # $1 name $2 DROP $3 LD [env TEMP MODE]
  local f=$R/${TAG}_$1_gen.jsonl; [ "$(grep -c '"workload"' $f 2>/dev/null)" = 32 ] && return 0
  setp "$2" "$3"; touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $R/${TAG}_$1_stats0.json
  python3 -I $GD/gen_client.py > $f.part 2>> $R/${TAG}_gen.err && mv $f.part $f
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $R/${TAG}_$1_stats1.json
  echo "$(t) gen $1: $(grep -c workload $f 2>/dev/null) requests" >> $L; }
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
export HF_SPLIT_GO=kvb,nvg HF_SPLIT_RW=kvb=2,eh=4,nvq=2,nvo=4 OPT=1,1,3,0 FOREIGN_OK=jupyter
rm -f $OUT/$TAG.stop
bash $D/boot_lane.sh $TAG > $FO/${TAG}_boot.log 2>&1 & BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "$(t) BOOT FAILED $TAG" >> $L; touch $OUT/$TAG.stop; exit 1; }
echo "$(t) $TAG ready" >> $L
R4="4 0 0 1 1 0 0 0"; K3="3 0 0 1 1 0 0 0"; K8="8 0 0 1 1 0 0 0"; K2="2 0 0 1 1 0 0 0"
gen warm "$R4" 0; gen ref "$R4" 0; gen ref_pc "$R4" 0      # ref_pc = same prompts again: prefix-cache hits (invariance)
gen L32 "$K3" 2; gen L46 "$R4" 2; gen k8 "$K8" 0; gen k2 "$K2" 0
TEMP=0.3 gen g_temp0.3 "$R4" 0; TEMP=0.7 gen g_temp0.7 "$R4" 0; TEMP=1.5 gen g_temp1.5 "$R4" 0
MODE=raw gen g_raw "$R4" 0; MODE=eos gen g_eos "$R4" 0
gen ref2 "$R4" 0
tooleval ref_p4a "$R4" 0 4; tooleval ref_p4b "$R4" 0 4; tooleval ref_p1 "$R4" 0 1
tooleval L32 "$K3" 2 4; tooleval L46 "$R4" 2 4; tooleval k8 "$K8" 0 4; tooleval k2 "$K2" 0 4
echo "$(t) pend misses: $(docker logs hf-drt 2>&1 | grep -c "deferral: no pending layer")" >> $L
touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; cp $OUT/${TAG}_serve.log $R/ 2>/dev/null
touch $FO/G1.done; echo "$(t) G1 done"
