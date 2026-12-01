#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 expert budget: one speed point on a held hook_budget boot.
#   budget_point.sh TAG NAME "DROP" "LD" "A B" "KX"     (KX = drt_kx.req: none | csv /out/budget_kx/X.csv)
TAG=$1; NAME=$2; DROP=$3; LD=$4; AB=$5; KX=${6:-none}
H=/data/heteroflash/repo; OUT=$H/results/2026-11-17-dualrt; export FO=${FO:-$H/results/2026-11-26-budget}; mkdir -p $FO
echo "$KX" > $OUT/drt_kx.req
for i in $(seq 40); do curl -s -m 60 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Hi\",\"max_tokens\":2}" >/dev/null
  [ -e $OUT/drt_kx.req ] || break; done
DEFER="none $LD" bash $H/bench/dualrt/frontier_point.sh $TAG $NAME "1 0 0" "$AB" "$DROP" none ${ONLY:-essay,chat,hermes} 1 | tail -1
python3 $H/bench/dualrt/waits.py $FO/${TAG}_${NAME}_stats0.json $FO/${TAG}_${NAME}_stats1.json $FO/${TAG}_${NAME}_client.jsonl > $FO/${TAG}_${NAME}_waits.json 2>&1
python3 $H/bench/dualrt/budget_agg.py point $FO/${TAG}_${NAME}
