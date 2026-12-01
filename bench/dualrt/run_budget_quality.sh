#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 expert budget quality passes on ONE agree-mode boot (copy of run_late_quality.sh: hook_budget; 6th field KX = drt_kx.req,
# "none" or "csv /out/budget_kx/NAME.csv"). Entries "name|DROP|COV|OPT|LD|KX"; first entry = same-boot reference (paired KL vs it).
# PHASE2=1: after the given entries, budget_cal.py cal (BANDS json) -> budget_model.py alloc (CPU container) -> phase-2 entries
# (FO/TAG_phase2.txt; names in LATE2 also get a "<name>L2" copy with late depth 2) run on the same boot.
# Env: TAG, FULL=1 (41 chunks), FO, GO/OPT0/RW, BANDS, LATE2.
set -u
TAG=${TAG:-bq1}; H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; FO=${FO:-$H/results/2026-11-26-budget}; D=$H/bench/dualrt
IMG=local/hf-spark-native:1; SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd; C=/data/heteroflash/cache
CAP=$C/dualrt/cap_$TAG; REF=/data/heteroflash/models/gguf/kld/base_q8_0_bal.kld
mkdir -p $FO $OUT/budget_kx; rm -rf $CAP; mkdir -p $CAP; chmod 777 $CAP
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=0 HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_F32=0 HF_SPLIT_DEFER=1 \
  HF_SPLIT_MEAN=/out/expert_mean_imx5_x64.npy HF_SPLIT_TRUNC_DIR=/trunc HF_HOOK_DIR=hook_budget HF_SPLIT_LATE=1 HF_SPLIT_GO=${GO:-kvb,eh,nvg} HF_SPLIT_OPT=${OPT0:-0,3,3,3} HF_SPLIT_RW=${RW:-} M=$SD
export HF_SPLIT=1 HF_SPLIT_CAPTURE=/cap HF_SPLIT_STATS=/out/${TAG}_stats.json MNBT=4
if [ "${FULL:-0}" != 1 ]; then TOKENS=$H/data/q_eval_balanced_v1.sub7.tokens.json; export HF_CHUNKS=0,6,12,18,24,30,36; else TOKENS=$H/data/q_eval_balanced_v1.tokens.json; export HF_CHUNKS=; fi
echo stop > $CAP/capture.cur
EXTRA_DOCKER="--cap-add NET_ADMIN -v $CAP:/cap -v $C/trunc/out:/trunc:ro" bash $H/bench/dualrt/serve.sh $TAG agree || { docker rm -f hf-drt >/dev/null 2>&1; exit 1; }
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
req() {  # $1 file stem, $2 content: write, wait for consumption (and .done if $3 = done)
  rm -f $OUT/$1.done; echo "$2" > $OUT/$1.req
  for i in $(seq 400); do hi; [ -e $OUT/$1.req ] || break; sleep 1; done
  [ "${3:-}" = done ] && { for i in $(seq 200); do [ -s $OUT/$1.done ] && break; sleep 3; done; cat $OUT/$1.done; }
}
rm -f $OUT/drt_load.done; req drt_load "" done
echo "$(date -u +%H:%M:%SZ) tier load: $(req drt_tier "${TRUNC_LOAD:-trunc 256 all}" done)"
grep -q FAILED $OUT/drt_tier.done && { echo TRUNC_LOAD_FAILED; docker rm -f hf-drt; exit 1; }
KEEP=""; DONE_NAMES=" "
runpass() {
  IFS="|" read NAME DROP COV OPTV LD KX <<< "$1"; [ -z "$KEEP" ] && KEEP=$NAME
  case "$DONE_NAMES" in *" $NAME "*) echo "skip duplicate $NAME"; return;; esac; DONE_NAMES="$DONE_NAMES$NAME "
  echo "1 0 0" > $OUT/drt_gates.req; echo "none ${LD:-0}" > $OUT/drt_defer.req; echo "0.5 -1" > $OUT/drt_ab.req
  echo "$(date -u +%H:%M:%SZ) tier: $(req drt_tier "$COV" done)"
  grep -q FAILED $OUT/drt_tier.done && { echo "TIER_FAILED $NAME"; return; }
  req drt_kx "${KX:-none}"; echo "kx: $(docker logs hf-drt 2>&1 | grep "per-expert K table set\|bad kx" | tail -1)"
  req drt_drop "$DROP"; req drt_opt "${OPTV:-0 3 3 3}"; echo "opt: $(docker logs hf-drt 2>&1 | grep "gpuopt switches set" | tail -1)"
  echo "drop: $(docker logs hf-drt 2>&1 | grep "expert drop set\|bad drop" | tail -1 | cut -c1-400)"
  for i in $(seq 30); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_defer.req ] || [ -e $OUT/drt_ab.req ] || break; done
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/q_${TAG}_${NAME}_stats0.json
  echo "$(date -u +%H:%M:%SZ) pass $NAME: drop [${DROP:0:80}] kx [${KX:-none}] late depth [${LD:-0}] ($(docker logs hf-drt 2>&1 | grep "deferral set" | tail -1 | cut -c1-120))"
  python3 -I $H/bench/dualrt/quality_client.py $TOKENS http://127.0.0.1:8095/v1/completions $CAP > $FO/q_${TAG}_${NAME}_client.log 2>&1
  echo stop > $CAP/capture.cur; hi; sleep 3
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/q_${TAG}_${NAME}_stats1.json
  mkdir -p $CAP/$NAME; mv $CAP/logits_*.npy $CAP/$NAME/ 2>/dev/null; cp $CAP/capture_rows.json $FO/q_${TAG}_${NAME}_capture_rows.json 2>/dev/null
  echo "$(date -u +%H:%M:%SZ) $NAME logits files: $(ls $CAP/$NAME/logits_*.npy 2>/dev/null | wc -l)"
  docker run --rm -e HF_CHUNKS=${HF_CHUNKS:-} -e HF_PERTOKEN=/h/${FO#$H/}/q_${TAG}_${NAME}_pertoken.npz -v $H:/h -v $CAP:/cap -v $(dirname $REF):/ref:ro \
    --entrypoint python3 $IMG /h/bench/dualrt/compare_q8.py /ref/$(basename $REF) /cap/$NAME /h/data/q_eval_balanced_v1.manifest.json \
    /h/${FO#$H/}/q_${TAG}_${NAME}_vs_q8_bal.json 2>&1 | tail -1
  RK=$CAP/../keep_${TAG}_$KEEP
  if [ -d $RK ] && [ "$KEEP" != "$NAME" ]; then
    docker run --rm -v $H:/h -v $CAP:/cap -v $RK:/refcap:ro --entrypoint python3 $IMG /h/bench/dualrt/kld_pair.py /refcap /cap/$NAME \
      /h/${FO#$H/}/q_${TAG}_${NAME}_vs_$KEEP.json 2>&1 | tail -1
  fi
  [ "$KEEP" = "$NAME" ] && mv $CAP/$NAME $RK || rm -rf $CAP/$NAME
}
for P in "$@"; do runpass "$P"; done
if [ "${PHASE2:-0}" = 1 ]; then
  python3 $D/budget_cal.py cal $FO $TAG $BANDS $FO/${TAG}_cal.json
  mkdir -p $FO/alloc_$TAG
  docker run --rm --name hf-budget-alloc --cpus 2 --memory 12g -v $D:/drt:ro -v $C/budget:/b:ro -v $FO:/fo --entrypoint python3 $IMG -I /drt/budget_model.py alloc \
    /b/sim_tables.npz /b/expert_map.csv /b/layer_summary.json /fo/${TAG}_cal.json /fo/alloc_$TAG > $FO/${TAG}_phase2_raw.txt 2> $FO/${TAG}_alloc.err
  cp $FO/alloc_$TAG/*_kx.csv $OUT/budget_kx/ 2>/dev/null
  : > $FO/${TAG}_phase2.txt
  while IFS= read -r l; do [ -z "$l" ] && continue; echo "$l" >> $FO/${TAG}_phase2.txt
    IFS="|" read N DR CV OP LDv KXv <<< "$l"
    for n2 in ${LATE2:-}; do [ "$N" = "$n2" ] && echo "${N}L2|$DR|$CV|$OP|2|$KXv" >> $FO/${TAG}_phase2.txt; done
  done < $FO/${TAG}_phase2_raw.txt
  echo "$(date -u +%H:%M:%SZ) phase 2 entries: $(cut -d'|' -f1 $FO/${TAG}_phase2.txt | tr '\n' ' ')"
  mapfile -t P2 < $FO/${TAG}_phase2.txt
  for P in "${P2[@]}"; do runpass "$P"; done
fi
docker logs hf-drt > $FO/${TAG}_serve.log 2>&1; docker rm -f hf-drt >/dev/null 2>&1
rm -rf $(dirname $CAP)/keep_${TAG}_$KEEP $CAP
echo "$(date -u +%H:%M:%SZ) DONE $TAG"
