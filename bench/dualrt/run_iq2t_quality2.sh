#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 hook_iq2t quality passes on ONE agree-mode boot (eager, MNBT 4, every position a 4-token decode window).
# Ceiling boot (NRES 0): no GPU Q4_K pool, every exact pick on the workstation (placement does not change quality: dq1),
# IQ2 copies of hot ranks [IQ2_R0, 288) loaded after the b12x IQ2 tensors are released; residency for the RES rule is
# emulated per pass with "cov N W layers". Entries "name|DROP|COV" (DROP = "K TAU RN UNION SUB D RES IQ2", COV = tier commands, e.g. "mean /out/x.npy; cov 112 0" or "covcsv /out/iq2t_policy/p.csv").
# First entry = KEEPCAP same-boot reference. Env: TAG, FULL=1 (41 chunks), IQ2_R0 (64).
set -u
TAG=${TAG:-iq1}; H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; FO=$H/results/2026-11-20-iq2tier
IMG=local/hf-spark-native:1; SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd
CAP=/data/heteroflash/cache/dualrt/cap_$TAG; REF=/data/heteroflash/models/gguf/kld/base_q8_0_bal.kld
mkdir -p $FO; rm -rf $CAP; mkdir -p $CAP; chmod 777 $CAP
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=0 HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_F32=0 HF_SPLIT_DEFER=1 \
  HF_SPLIT_MEAN=/out/expert_mean_imx5.npy HF_HOOK_DIR=hook_iq2t M=$SD
export HF_SPLIT=1 HF_SPLIT_CAPTURE=/cap HF_SPLIT_STATS=/out/${TAG}_stats.json MNBT=4
if [ "${FULL:-0}" != 1 ]; then TOKENS=$H/data/q_eval_balanced_v1.sub7.tokens.json; export HF_CHUNKS=0,6,12,18,24,30,36; else TOKENS=$H/data/q_eval_balanced_v1.tokens.json; export HF_CHUNKS=; fi
echo stop > $CAP/capture.cur
EXTRA_DOCKER="--cap-add NET_ADMIN -v $CAP:/cap" bash $H/bench/dualrt/serve.sh $TAG agree || { docker rm -f hf-drt >/dev/null 2>&1; exit 1; }
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
req() {  # $1 file stem, $2 content: write, wait for consumption (and .done if $3 = done)
  rm -f $OUT/$1.done; echo "$2" > $OUT/$1.req
  for i in $(seq 400); do hi; [ -e $OUT/$1.req ] || break; sleep 1; done
  [ "${3:-}" = done ] && { for i in $(seq 60); do [ -s $OUT/$1.done ] && break; sleep 2; done; cat $OUT/$1.done; }
}
rm -f $OUT/drt_load.done; req drt_load "" done
echo "$(date -u +%H:%M:%SZ) tier load: $(req drt_tier "${IQ2_LOAD:-iq2 64 224}" done)"
grep -q FAILED $OUT/drt_tier.done && { echo IQ2_LOAD_FAILED; docker rm -f hf-drt; exit 1; }
KEEP=""
for P in "$@"; do
  IFS='|' read NAME DROP COV <<< "$P"; [ -z "$KEEP" ] && KEEP=$NAME
  echo "1 0 0" > $OUT/drt_gates.req; echo "none 0" > $OUT/drt_defer.req; echo "0.5 -1" > $OUT/drt_ab.req
  echo "$(date -u +%H:%M:%SZ) cov: $(req drt_tier "$COV" done)"
  req drt_drop "$DROP"
  for i in $(seq 30); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_defer.req ] || [ -e $OUT/drt_ab.req ] || break; done
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/q_${TAG}_${NAME}_stats0.json
  echo "$(date -u +%H:%M:%SZ) pass $NAME: drop [$DROP] cov [$COV]"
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
done
docker logs hf-drt > $FO/${TAG}_serve.log 2>&1; docker rm -f hf-drt >/dev/null 2>&1
rm -rf $(dirname $CAP)/keep_${TAG}_$KEEP $CAP
echo "$(date -u +%H:%M:%SZ) DONE $TAG"
