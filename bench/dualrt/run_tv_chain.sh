#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 tool-eval + quality validation of the late-pick points (unattended; tmux -L htv). Log results/2026-11-26-toolval/chain.log, ends TV_ALL_DONE.
# 1 wait Spark free   2 speed boot tv1 (boot_late.sh, lt1 settings): warm-up + 3 interleaved rounds ref / L32, then tool-eval-bench
#   (leaderboard settings, parallel 4, pinned 570951a; server max-num-seqs 1 so requests queue, as 11-19 / 11-20) on L32 then ref
# 3 quality boot tvq (run_late_quality.sh FULL=1): ref + L46, 41 chunks
H=/data/heteroflash/repo; R=$H/results/2026-11-26-toolval; D=$H/bench/dualrt; L=$R/chain.log; OUT=$H/results/2026-11-17-dualrt
B=/data/heteroflash/cache/llmbench/src; IMG=local/hf-spark-native:1; TAG=tv1
mkdir -p $R; export FO=$R
t() { date -u +%H:%M:%SZ; }
fin() { touch $OUT/$TAG.stop; sleep 2; docker rm -f hf-drt hf-tv-tooleval >/dev/null 2>&1
  for p in $(cat $R/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $R/.memguard_pids
  echo "$(t) TV_ALL_DONE (Spark freed: hf-drt removed)" >> $L; }
echo "$(t) tv chain start" >> $L
busy() {
  docker ps --format "{{.Names}}" | grep -q . && { echo "containers $(docker ps --format '{{.Names}}' | tr '\n' ' ')"; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do ps -o args= -p $p | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" || echo "$p:$m"; done)
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  return 1; }
for i in $(seq 1080); do b=$(busy) || break; [ $((i % 60)) = 1 ] && echo "$(t) waiting: $b" >> $L; sleep 10; done
busy >/dev/null && { echo "$(t) Spark not free after 3 h, giving up" >> $L; echo "$(t) TV_ALL_DONE (nothing run)" >> $L; exit 1; }
trap fin EXIT; trap "exit 143" TERM INT HUP
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
setp() {  # $1 DROP $2 LD
  echo "1 0 0" > $OUT/drt_gates.req; echo "0.5 -1" > $OUT/drt_ab.req; echo "$1" > $OUT/drt_drop.req; echo "none $2" > $OUT/drt_defer.req
  for i in $(seq 60); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_drop.req ] || [ -e $OUT/drt_defer.req ] || break; done
  echo "$(t) set: $(docker logs hf-drt 2>&1 | grep -h "deferral set" | tail -1) | $(docker logs hf-drt 2>&1 | grep -h "expert drop set\|drop set" | tail -1)" >> $L; }
tooleval() {  # $1 name $2 DROP $3 LD
  local RT=$R/tooleval_$1; mkdir -p $RT; setp "$2" "$3"
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $RT/stats0.json
  echo "$(t) tool-eval $1 start" >> $L
  timeout 9000 docker run --rm --name hf-tv-tooleval --network host -v $B:/b:ro -v $RT:/r -w /r -e LLM_BENCH_NO_UPDATE_CHECK=1 --entrypoint bash $IMG -c \
    "pip install -q httpx rich psutil >/dev/null 2>&1; python3 /b/llm_decode_bench.py --host 127.0.0.1 --port 8095 --model GLM-5.3-Flash \
     --tool-eval --display-mode plain" > $RT/tooleval.log 2>&1
  local rc=$?
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $RT/stats1.json
  echo "$(t) tool-eval $1 exit $rc: $(grep -m1 -o "[0-9]*/100[^│]*" $RT/tooleval.log | head -1)" >> $L; }
# ---- speed boot tv1
bash $D/memguard.sh & echo $! >> $R/.memguard_pids
export HF_SPLIT_GO=kvb,nvg HF_SPLIT_RW=kvb=2,eh=4,nvq=2,nvo=4 OPT=1,1,3,0
rm -f $OUT/$TAG.stop
bash $D/boot_late.sh $TAG > $R/${TAG}_boot.log 2>&1 &
BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $R/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
grep -q "READY $TAG" $R/${TAG}_boot.log || { echo "$(t) BOOT FAILED tv1" >> $L; exit 1; }
echo "$(t) tv1 ready; speed warm-up + 3 rounds ref / L32" >> $L
REF="4 0 0 1 1 0 0 0"; K3="3 0 0 1 1 0 0 0"
bash $D/late_point.sh $TAG warmup "$REF" 0 "0.5 -1" > /dev/null 2>&1
for r in 1 2 3; do
  bash $D/late_point.sh $TAG ref_r$r "$REF" 0 "0.5 -1" >> $R/tv1_points.log 2>&1
  bash $D/late_point.sh $TAG L32_r$r "$K3" 2 "0.5 -1" >> $R/tv1_points.log 2>&1
done
python3 $D/late_agg.py table $R $TAG ref L32 > $R/tv1_table.md 2>> $R/tv1_points.log; cat $R/tv1_table.md >> $L
tooleval L32 "$K3" 2
tooleval ref "$REF" 0
echo "$(t) pend misses: $(docker logs hf-drt 2>&1 | grep -c "deferral: no pending layer")" >> $L
touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1
cp $OUT/${TAG}_serve.log $R/tv1_serve.log 2>/dev/null
echo "$(t) tv1 done; quality boot tvq (FULL, ref + L46)" >> $L
# ---- full quality boot tvq
for p in $(cat $R/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $R/.memguard_pids
for i in $(seq 1080); do b=$(busy) || break; [ $((i % 60)) = 1 ] && echo "$(t) waiting before tvq: $b" >> $L; sleep 10; done
busy >/dev/null && { echo "$(t) Spark not free for tvq after 3 h, skipping quality" >> $L; exit 1; }
bash $D/memguard.sh & echo $! >> $R/.memguard_pids
FULL=1 TAG=tvq GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 4h bash $D/run_late_quality.sh \
  "ref|$REF|tcov none|0 1 3 0|0" "L46|$REF|tcov none|0 1 3 0|2" > $R/tvq_run.log 2>&1
echo "$(t) tvq: $(grep -h "DONE tvq\|FAILED" $R/tvq_run.log | tr "\n" " ")" >> $L
python3 $D/late_qtable.py $R tvq | tee $R/tvq_table.md >> $L 2>&1
