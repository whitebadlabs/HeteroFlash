#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 multistream decode speed on one held hook_ms boot (TAG ms, --max-num-seqs 4): anchors (frontier_point.sh,
# client.py batch-1 pool, configs A/B), warm-up (every point once), then 3 interleaved rounds of A/B x N 1/2/4
# (multistream.py, 8 prompts x 512 tokens per point). A = "5 0 0 1 1" (top-5 + union + mean), B = "4 0 0 1 1"; ab "0.5 -1".
H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; export FO=$H/results/2026-11-20-multistream
TAG=ms; D=$H/bench/dualrt
hi() { curl -s -m 120 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hi","max_tokens":2}' >/dev/null; }
drop_of() { [ $1 = A ] && echo "5 0 0 1 1" || echo "4 0 0 1 1"; }
setcfg() {
  echo "1 0 0" > $OUT/drt_gates.req; echo "0.5 -1" > $OUT/drt_ab.req; echo "$(drop_of $1)" > $OUT/drt_drop.req
  for i in $(seq 40); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_drop.req ] || return 0; done
  echo "REQ_NOT_CONSUMED"; return 1
}
point() {  # NAME CFG N
  setcfg $2 || exit 1
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/${TAG}_$1_stats0.json
  N=$3 MAXTOK=${MAXTOK:-512} python3 -I $D/multistream.py > $FO/${TAG}_$1_client.jsonl 2>> $FO/${TAG}_client.err
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/${TAG}_$1_stats1.json
  python3 $D/ms_agg.py $FO/${TAG}_$1_stats0.json $FO/${TAG}_$1_stats1.json $FO/${TAG}_$1_client.jsonl > $FO/${TAG}_$1_agg.json
  echo "$(date -u +%H:%M:%SZ) $1 $(cat $FO/${TAG}_$1_agg.json)"
}
if [ "${ANCHOR:-1}" = 1 ]; then
  for c in A B; do
    echo "$(date -u +%H:%M:%SZ) anchor $c (client.py batch-1 pool)"
    DEFER="none 0" bash $D/frontier_point.sh $TAG anchor$c "1 0 0" "0.5 -1" "$(drop_of $c)" none essay,chat,hermes 1 | tail -1
    python3 $D/waits.py $FO/${TAG}_anchor${c}_stats0.json $FO/${TAG}_anchor${c}_stats1.json $FO/${TAG}_anchor${c}_client.jsonl > $FO/${TAG}_anchor${c}_waits.json 2>&1
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if k not in ('per_layer','dense')})" $FO/${TAG}_anchor${c}_waits.json
  done
fi
ORD1="A1 B1 A2 B2 A4 B4"; ORD2="B4 A4 B2 A2 B1 A1"
[ "${WARMUP:-1}" = 1 ] && for p in $ORD1; do point warmup_$p ${p:0:1} ${p:1}; done
for r in 1 2 3; do
  [ $r = 2 ] && O=$ORD2 || O=$ORD1
  for p in $O; do point ${p}_r$r ${p:0:1} ${p:1}; done
done
echo "$(date -u +%H:%M:%SZ) MULTISTREAM_DONE"
