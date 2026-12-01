#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 late lane: one speed point on a held hook_lane boot (late_point.sh + LANE: drt_defer.req "none LD LANE").
#   lane_point.sh TAG NAME "DROP" "LD" "A B" "TIER" LANE
TAG=$1; NAME=$2; DROP=$3; LD=$4; AB=$5; TIER=${6:-}; LANE=${7:-1}
H=/data/heteroflash/repo; OUT=$H/results/2026-11-17-dualrt; export FO=${FO:-$H/results/2026-11-26-lane}; mkdir -p $FO
if [ -n "$TIER" ]; then rm -f $OUT/drt_tier.done; echo "$TIER" > $OUT/drt_tier.req
  for i in $(seq 40); do curl -s -m 60 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Hi\",\"max_tokens\":2}" >/dev/null
    [ -e $OUT/drt_tier.req ] || break; done
  for i in $(seq 30); do [ -s $OUT/drt_tier.done ] && break; sleep 1; done; echo "tier: $(cat $OUT/drt_tier.done 2>/dev/null)"; fi
DEFER="none $LD $LANE" bash $H/bench/dualrt/frontier_point.sh $TAG $NAME "1 0 0" "$AB" "$DROP" none ${ONLY:-essay,chat,hermes} 1 | tail -1
python3 $H/bench/dualrt/waits.py $FO/${TAG}_${NAME}_stats0.json $FO/${TAG}_${NAME}_stats1.json $FO/${TAG}_${NAME}_client.jsonl > $FO/${TAG}_${NAME}_waits.json 2>&1
python3 $H/bench/dualrt/lane_agg.py point $FO/${TAG}_${NAME}
