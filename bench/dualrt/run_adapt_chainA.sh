#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 adapt chain part A (unattended, ends by itself; waits for chain B): adaptive MTP draft length on one boot.
# hook_adapt (= hook_mtp4 + adaptive-verification policy patch), MTP-3 scheduled, enable_adaptive_verification true,
# use_local_argmax_reduction false, reference memory config (KV 8181829386, NRES 112, N1 96), gpuopt final config.
# Points interleaved per round (warm-up + 5 rounds): f3 fixed 3 | f2 fixed 2 (draft 3 skipped) | p30/p50/p70 pre-threshold on
# q1*q2 (skip draft 3 + verify 2 below) | ps3 presync 3 (sync cost) | po45 post-threshold on q1*q2*q3 (verify saving only).
# Ends with ADAPT_ALL_DONE in chain.log (also on error) and frees the Spark (hf-drt removed).
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-adapt; D=$H/bench/dualrt; L=$FO/chain.log
t() { date -u +%H:%M:%SZ; }
fin() { docker rm -f hf-drt >/dev/null 2>&1; echo "$(t) ADAPT_ALL_DONE (Spark freed: hf-drt removed)" >> $L; }
trap fin EXIT
echo "$(t) chain A start (waiting for chain B)" >> $L
for i in $(seq 2160); do grep -q "chain B done" $L && break; sleep 10; done
grep -q "chain B done" $L || { echo "$(t) chain B never finished, giving up" >> $L; exit 1; }
for i in $(seq 1080); do docker ps -q | grep -q . || break; [ $((i % 60)) = 1 ] && echo "$(t) waiting for containers: $(docker ps --format "{{.Names}}" | tr "\n" " ")" >> $L; sleep 10; done
docker ps -q | grep -q . && { echo "$(t) Spark not free after 3 h, giving up" >> $L; exit 1; }
P="1 1 3 0|1 0 0"
echo "$(t) boot ra (hook_adapt, adaptive verification)" >> $L
HOOKDIR=hook_adapt MTP_N=3 THIST=1 HF_SPLIT_ADAPT=1 SPEC_X=", \"enable_adaptive_verification\": true, \"use_local_argmax_reduction\": false" \
  GO=kvb,nvg OPT=1,1,3,0 RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=${ROUNDS:-5} \
  bash $D/run_adapt_speed.sh ra "f3|$P|adapt:fixed 3" "f2|$P|adapt:fixed 2" "p30|$P|adapt:pre 0.3" "p50|$P|adapt:pre 0.5" \
       "p70|$P|adapt:pre 0.7" "ps3|$P|adapt:presync 3" "po45|$P|adapt:post 0.45" > $FO/ra_run.log 2>&1
echo "$(t) ra exit $? : $(grep -h "SPEED_DONE\|FAILED\|MISMATCH\|refusing\|not consumed" $FO/ra_run.log | tr "\n" " ")" >> $L
grep -h "hf-adapt" $FO/ra_serve.log 2>/dev/null | sort | uniq -c | head -20 >> $L
python3 $D/adapt_agg.py ra:f3 ra:f2 ra:p30 ra:p50 ra:p70 ra:ps3 ra:po45 >> $L 2>&1
python3 $D/adapt_sum.py >> $L 2>&1
