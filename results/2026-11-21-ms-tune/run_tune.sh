#!/bin/bash
# 2026-11-21 multistream tune: one hook_ms boot (TAG mt, --max-num-seqs 4, x64 mean table,
# same as the 11-20 ms boot), config B (drop "4 0 0 1 1"), balance rule ab swept at N 1/2/4. Point body = run_ms_asweep.sh's
# (same req files, same multistream.py / ms_agg.py), output prefix ms_ so ms_table.py pools it. Warm-up + 3 interleaved
# rounds (r1 forward, r2 reversed, r3 forward). Entries "NAME|N|A B"; "0 k" = fixed GPU cap of k experts per layer-window.
H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; FO=$H/results/2026-11-21-ms-tune; TAG=mt; D=$H/bench/dualrt
SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd
t() { date -u +%H:%M:%SZ; }
[ -n "$(docker ps -q)" ] && { echo "$(t) Spark busy, abort"; docker ps; exit 1; }
echo "$(t) boot $TAG"
HF_SPLIT_MEAN=/out/expert_mean_imx5_x64.npy M=$SD KDA_HC=0 HF_HOOK_DIR=hook_ms \
  EXTRA_ARGS="--kv-cache-memory-bytes 8181829386 --max-num-seqs 4" bash $D/boot_frontier.sh $TAG > $FO/mt.log 2>&1 &
until grep -q "READY $TAG" $FO/mt.log; do grep -q "DONE $TAG" $FO/mt.log && { echo "$(t) boot died"; exit 1; }; sleep 15; done
echo "$(t) $(tail -2 $FO/mt.log | tr '\n' ' ')"
hi() { curl -s -m 120 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hi","max_tokens":2}' >/dev/null; }
point() {  # NAME N "A B"
  echo "1 0 0" > $OUT/drt_gates.req; echo "$3" > $OUT/drt_ab.req; echo "4 0 0 1 1" > $OUT/drt_drop.req
  for i in $(seq 40); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_drop.req ] || break; done
  [ -e $OUT/drt_ab.req ] && echo "$(t) $1 REQ_NOT_CONSUMED"
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/ms_$1_stats0.json
  N=$2 MAXTOK=512 python3 -I $D/multistream.py > $FO/ms_$1_client.jsonl 2>> $FO/ms_client.err
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/ms_$1_stats1.json
  python3 $D/ms_agg.py $FO/ms_$1_stats0.json $FO/ms_$1_stats1.json $FO/ms_$1_client.jsonl > $FO/ms_$1_agg.json
  echo "$(t) $1 [N$2 ab $3] $(cat $FO/ms_$1_agg.json)"
}
P=("B1a050|1|0.5 -1" "B2a020|2|0.20 -1" "B2a025|2|0.25 -1" "B2a030|2|0.30 -1" "B2a035|2|0.35 -1" "B2c5|2|0 5"
   "B4a010|4|0.10 -1" "B4a015|4|0.15 -1" "B4a020|4|0.20 -1" "B4a025|4|0.25 -1" "B4c5|4|0 5" "B4c7|4|0 7")
run() { IFS='|' read NAME N AB <<< "$1"; point "$NAME$2" "$N" "$AB"; }
for e in "${P[@]}"; do run "$e" _warmup; done
for r in 1 2 3; do
  if [ $r = 2 ]; then for ((i=${#P[@]}-1; i>=0; i--)); do run "${P[$i]}" _r$r; done
  else for e in "${P[@]}"; do run "$e" _r$r; done; fi
done
echo "1 0 0" > $OUT/drt_gates.req; echo "0.5 -1" > $OUT/drt_ab.req; for i in $(seq 20); do hi; [ -e $OUT/drt_ab.req ] || break; done
python3 $D/ms_table.py $FO > $FO/ms_table.jsonl
touch $OUT/$TAG.stop; wait
cp $OUT/${TAG}_serve.log $FO/mt_serve.log 2>/dev/null
echo "$(t) TUNE_DONE; docker ps: $(docker ps -q | wc -l)"
