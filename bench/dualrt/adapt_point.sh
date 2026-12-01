#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 adapt: one speed point on a held boot = an optional pre-switch, then gpuopt_point.sh (FO = results/2026-11-25-adapt).
#   adapt_point.sh TAG NAME "OPT" "GATES" PRE
#   PRE: "-" | "tier:<drt_tier.req commands>" (waits for drt_tier.done) | "adapt:<drt_adapt.req line>" (waits until consumed)
TAG=$1; NAME=$2; OPTV=$3; G=$4; PRE=${5:--}
H=/data/heteroflash/repo; OUT=$H/results/2026-11-17-dualrt; export FO=$H/results/2026-11-25-adapt
poke() { curl -s -m 120 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Count: 1 2 3\",\"max_tokens\":24}" >/dev/null; }
case "$PRE" in
  tier:*) rm -f $OUT/drt_tier.done; echo "${PRE#tier:}" > $OUT/drt_tier.req
          for i in $(seq 120); do poke; [ -e $OUT/drt_tier.req ] || break; done
          [ -e $OUT/drt_tier.req ] && { echo "tier request not consumed"; exit 1; }
          echo "$(date -u +%H:%M:%SZ) $NAME tier: $(cat $OUT/drt_tier.done)" >> $FO/${TAG}_pre.log
          grep -q FAILED $OUT/drt_tier.done && { echo "tier request FAILED"; exit 1; } ;;
  adapt:*) echo "${PRE#adapt:}" > $OUT/drt_adapt.req
          for i in $(seq 60); do poke; [ -e $OUT/drt_adapt.req ] || break; done
          [ -e $OUT/drt_adapt.req ] && { echo "adapt request not consumed"; exit 1; }
          echo "$(date -u +%H:%M:%SZ) $NAME adapt: $(cat $OUT/drt_adapt.done 2>/dev/null)" >> $FO/${TAG}_pre.log ;;
esac
[ -e $OUT/drt_adapt.stat ] && cp $OUT/drt_adapt.stat $FO/${TAG}_${NAME}_adapt0.json
bash $H/bench/dualrt/gpuopt_point.sh $TAG $NAME "$OPTV" "$G"
case "$PRE" in adapt:*)   # same mode again: the hook dumps its counters + per-cycle ring on every (re)switch
  echo "${PRE#adapt:}" > $OUT/drt_adapt.req; for i in $(seq 60); do poke; [ -e $OUT/drt_adapt.req ] || break; done
  cp $OUT/drt_adapt.stat $FO/${TAG}_${NAME}_adapt1.json; cp $OUT/drt_adapt.ring.npy $FO/${TAG}_${NAME}_ring.npy 2>/dev/null ;;
esac
exit 0
