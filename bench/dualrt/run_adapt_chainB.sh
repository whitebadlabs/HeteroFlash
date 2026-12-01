#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 adapt chain part B (unattended, ends by itself): KV reserve 3e9 + Q4_K pool NRES 132 (part 1 = hot ranks 112-131; 140 did not fit: 19.0 GB free before part 1 < 16.6 + 6 GB margin),
# interleaved per round: n132 (q4kB 1, pool 132/layer) vs n112 (q4kB 0, part 1 freed -> the reference 112/layer placement).
# hook_gpuopt, MTP-3, gpuopt final config. Quality: drop "4 0 0 1 1 0 0 0" has D 0, so the RES mask is unused and NRES only
# changes placement (slot_of). Falls back to NRES 124 if the 140 boot fails. Log chain.log.
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-adapt; D=$H/bench/dualrt; L=$FO/chain.log
t() { date -u +%H:%M:%SZ; }
echo "$(t) chain B start" >> $L
waitfree() {
  for i in $(seq 1080); do docker ps -q | grep -q . || return 0; [ $((i % 60)) = 1 ] && echo "$(t) waiting for containers: $(docker ps --format "{{.Names}}" | tr "\n" " ")" >> $L; sleep 10; done
  echo "$(t) Spark not free after 3 h, giving up" >> $L; return 1; }
bootB() {  # TAG NRES
  waitfree || return 1
  echo "$(t) boot $1 (hook_gpuopt MTP-3 KVB 3e9 NRES $2 N1 112)" >> $L
  HOOKDIR=hook_gpuopt MTP_N=3 NRES=$2 N1=112 KVB=3000000000 GO=kvb,nvg OPT=1,1,3,0 RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=5 \
    bash $D/run_adapt_speed.sh $1 "n$2|1 1 3 0|1 0 0|tier:q4kB 1" "n112|1 1 3 0|1 0 0|tier:q4kB 0" > $FO/$1_run.log 2>&1
  local rc=$?
  echo "$(t) $1 exit $rc : $(grep -h "SPEED_DONE\|FAILED\|MISMATCH\|refusing\|not consumed" $FO/$1_run.log | tr "\n" " ")" >> $L
  docker rm -f hf-drt >/dev/null 2>&1
  return $rc
}
bootB rb 132 || { tail -3 $H/results/2026-11-24-gpuopt/memguard.log >> $L; bootB rb2 124; }
python3 $D/adapt_agg.py rb:n132 rb:n112 rb2:n124 rb2:n112 >> $L 2>&1
echo "$(t) chain B done" >> $L
