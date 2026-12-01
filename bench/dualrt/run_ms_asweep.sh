#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 multistream follow-up (same ms boot): balance rule A at batch 2/4 (GPU expert kernel is the limiter at
# T 8/16, so shift experts to the workstation). Entries "NAME|CFG|N|A B".
H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; FO=$H/results/2026-11-20-multistream; TAG=ms; D=$H/bench/dualrt
hi() { curl -s -m 120 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hi","max_tokens":2}' >/dev/null; }
for e in "$@"; do
  IFS='|' read NAME CFG N AB <<< "$e"
  [ $CFG = A ] && DR="5 0 0 1 1" || DR="4 0 0 1 1"
  echo "1 0 0" > $OUT/drt_gates.req; echo "$AB" > $OUT/drt_ab.req; echo "$DR" > $OUT/drt_drop.req
  for i in $(seq 40); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_drop.req ] || break; done
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/${TAG}_${NAME}_stats0.json
  N=$N MAXTOK=512 python3 -I $D/multistream.py > $FO/${TAG}_${NAME}_client.jsonl 2>> $FO/${TAG}_client.err
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/${TAG}_${NAME}_stats1.json
  python3 $D/ms_agg.py $FO/${TAG}_${NAME}_stats0.json $FO/${TAG}_${NAME}_stats1.json $FO/${TAG}_${NAME}_client.jsonl > $FO/${TAG}_${NAME}_agg.json
  echo "$(date -u +%H:%M:%SZ) $NAME [$CFG N$N A $AB] $(cat $FO/${TAG}_${NAME}_agg.json)"
done
echo "1 0 0" > $OUT/drt_gates.req; echo "0.5 -1" > $OUT/drt_ab.req; for i in $(seq 20); do hi; [ -e $OUT/drt_ab.req ] || break; done
echo "$(date -u +%H:%M:%SZ) ASWEEP_DONE"
