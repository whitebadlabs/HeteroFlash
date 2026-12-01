#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 late weak picks: one speed point on a held hook_late boot.
#   late_point.sh TAG NAME "DROP" "LD" "A B" ["TIER cmds"]
# DROP = drt_drop.req (K TAU RN UNION SUB D RES TR); LD = late depth (drt_defer.req "none LD"); TIER = drt_tier.req commands (e.g. "res 112").
TAG=$1; NAME=$2; DROP=$3; LD=$4; AB=$5; TIER=${6:-}
H=/data/heteroflash/repo; OUT=$H/results/2026-11-17-dualrt; export FO=${FO:-$H/results/2026-11-25-late}; mkdir -p $FO
if [ -n "$TIER" ]; then rm -f $OUT/drt_tier.done; echo "$TIER" > $OUT/drt_tier.req
  for i in $(seq 40); do curl -s -m 60 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Hi\",\"max_tokens\":2}" >/dev/null
    [ -e $OUT/drt_tier.req ] || break; done
  for i in $(seq 30); do [ -s $OUT/drt_tier.done ] && break; sleep 1; done; echo "tier: $(cat $OUT/drt_tier.done 2>/dev/null)"; fi
DEFER="none $LD" bash $H/bench/dualrt/frontier_point.sh $TAG $NAME "1 0 0" "$AB" "$DROP" none ${ONLY:-essay,chat,hermes} 1 | tail -1
python3 $H/bench/dualrt/waits.py $FO/${TAG}_${NAME}_stats0.json $FO/${TAG}_${NAME}_stats1.json $FO/${TAG}_${NAME}_client.jsonl > $FO/${TAG}_${NAME}_waits.json 2>&1
python3 $H/bench/dualrt/late_agg.py point $FO/${TAG}_${NAME}
