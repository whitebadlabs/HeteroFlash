#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 gpuopt speed point on a held boot: set drt_opt.req (hook_gpuopt switches), wait until the hook consumed it,
# then frontier_point.sh with the dg1 config (A 0.5 B -1, top-4 + union + mean, defer none) and the given gates.
#   gpuopt_point.sh TAG NAME "OPT" "LMH KDA FRS"
TAG=$1; NAME=$2; OPTV=$3; G=$4
H=/data/heteroflash/repo; OUT=$H/results/2026-11-17-dualrt; export FO=${FO:-$H/results/2026-11-24-gpuopt}; mkdir -p $FO
echo "$OPTV" > $OUT/drt_opt.req
for i in $(seq 40); do curl -s -m 60 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hi","max_tokens":2}' >/dev/null
  [ -e $OUT/drt_opt.req ] || break; done
[ -e $OUT/drt_opt.req ] && { echo "opt request not consumed"; exit 1; }
DEFER="none 0" bash $H/bench/dualrt/frontier_point.sh $TAG $NAME "$G" "0.5 -1" "4 0 0 1 1 0 0 0" none ${ONLY:-essay,chat,hermes} 1 | tail -1
python3 $H/bench/dualrt/waits.py $FO/${TAG}_${NAME}_stats0.json $FO/${TAG}_${NAME}_stats1.json $FO/${TAG}_${NAME}_client.jsonl > $FO/${TAG}_${NAME}_waits.json 2>&1
python3 -c "import json;w=json.load(open('$FO/${TAG}_${NAME}_waits.json'));s=json.load(open('$FO/${TAG}_${NAME}_stats1.json'));print(json.dumps({'point':'$NAME','opt':s.get('opt'),'ostat':s.get('ostat_tier_verify_windows_bad'),**{k:w[k] for k in ('tok_s','committed_per_cycle','ms_per_cycle_incl_prefill','moe_blocked_ms_per_window','dense_blocked_ms_per_window')}}))"
