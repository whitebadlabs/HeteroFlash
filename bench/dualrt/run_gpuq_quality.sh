#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 gpuq: copy of run_lane_quality.sh with the checkpoint as CKPT (default full_iq2xxs_fp8), FO default results/2026-11-26-gpuq, NOLANE=1 option.
# 2026-11-26 hook_lane quality passes (run_late_quality.sh + 6th field LANE -> drt_defer.req "none LD LANE"; hook_lane, HF_SPLIT_LANE_PORT;
# serve_lane.sh with FOREIGN_OK). Was: 2026-11-25 hook_late quality passes (copy of run_gq_quality.sh: hook_late, HF_SPLIT_LATE=1, 5th field LD = late depth -> drt_defer.req "none LD").
# was: 2026-11-24 hook_gpuopt quality passes (run_dg4_quality.sh + OPT field: name|DROP|TIER|OPT, opt = tier kvb eh nvg) on ONE agree-mode boot (eager, MNBT 4, every position a 4-token decode window).
# Ceiling boot (NRES 0, as iq1/iq2): no GPU Q4_K pool, every exact pick on the workstation (placement does not change quality,
# dq1); truncated copies (gate/up rows + refit down + bias) loaded on the GPU from /trunc; x64 mean table from the start.
# Entries "name|DROP|TIER" (DROP = "K TAU RN UNION SUB D RES TR", TIER = drt_tier.req commands, e.g. "trunc 512 all; tcov all").
# First entry = same-boot reference (paired KL of later passes vs it). Env: TAG, FULL=1 (41 chunks), TRUNC_LOAD (first tier cmd).
set -u
TAG=${TAG:-tq1}; H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; FO=${FO:-$H/results/2026-11-26-gpuq}
IMG=local/hf-spark-native:1; SD=${CKPT:-/data/heteroflash/models/mixed/full_iq2xxs_fp8}; C=/data/heteroflash/cache
CAP=$C/dualrt/cap_$TAG; REF=/data/heteroflash/models/gguf/kld/base_q8_0_bal.kld
mkdir -p $FO
# relaunch 2026-11-26 (after the 18:48Z outage): resumable -- skip passes whose q_TAG_NAME_vs_q8_bal.json is valid JSON; STOP_INSIDE=1
# stops after the first pass inside the bar (KL <= 0.042, dNLL <= 0.0148, top-1 >= 0.940).
okjson() { python3 -c "import json,sys; json.load(open(sys.argv[1]))['_overall']" "$1" 2>/dev/null; }
TODO=(); for P in "$@"; do IFS="|" read NAME _ <<< "$P"; if okjson $FO/q_${TAG}_${NAME}_vs_q8_bal.json; then echo "skip $NAME (done)"; else TODO+=("$P"); fi; done
[ ${#TODO[@]} = 0 ] && { echo "$(date -u +%H:%M:%SZ) DONE $TAG (all passes already done)"; exit 0; }
set -- "${TODO[@]}"
rm -rf "${CAP:?}"; mkdir -p $CAP; chmod 777 $CAP
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=0 HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_F32=0 HF_SPLIT_DEFER=1 \
  HF_SPLIT_MEAN=/out/expert_mean_imx5_x64.npy HF_SPLIT_TRUNC_DIR=/trunc HF_HOOK_DIR=hook_lane HF_SPLIT_LANE=1 HF_SPLIT_LATE=1 HF_SPLIT_GO=${GO:-kvb,eh,nvg} HF_SPLIT_OPT=${OPT0:-0,3,3,3} HF_SPLIT_RW=${RW:-} M=$SD
[ "${NOLANE:-0}" = 1 ] || export HF_SPLIT_LANE_PORT=${LANE_PORT:-47202}
export HF_SPLIT=1 HF_SPLIT_CAPTURE=/cap HF_SPLIT_STATS=/out/${TAG}_stats.json MNBT=4
if [ "${FULL:-0}" != 1 ]; then TOKENS=$H/data/q_eval_balanced_v1.sub7.tokens.json; export HF_CHUNKS=0,6,12,18,24,30,36; else TOKENS=$H/data/q_eval_balanced_v1.tokens.json; export HF_CHUNKS=; fi
echo stop > $CAP/capture.cur
EXTRA_DOCKER="--cap-add NET_ADMIN -v $CAP:/cap -v $C/trunc/out:/trunc:ro" bash $H/bench/dualrt/serve_lane.sh $TAG agree || { docker rm -f hf-drt >/dev/null 2>&1; exit 1; }
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
req() {  # $1 file stem, $2 content: write, wait for consumption (and .done if $3 = done)
  rm -f $OUT/$1.done; echo "$2" > $OUT/$1.req
  for i in $(seq 400); do hi; [ -e $OUT/$1.req ] || break; sleep 1; done
  [ "${3:-}" = done ] && { for i in $(seq 200); do [ -s $OUT/$1.done ] && break; sleep 3; done; cat $OUT/$1.done; }
}
rm -f $OUT/drt_load.done; req drt_load "" done
echo "$(date -u +%H:%M:%SZ) tier load: $(req drt_tier "${TRUNC_LOAD:-trunc 256 all}" done)"
grep -q FAILED $OUT/drt_tier.done && { echo TRUNC_LOAD_FAILED; docker rm -f hf-drt; exit 1; }
KEEP=""
for P in "$@"; do
  IFS="|" read NAME DROP COV OPTV LD LN <<< "$P"; [ -z "$KEEP" ] && KEEP=$NAME
  echo "1 0 0" > $OUT/drt_gates.req; echo "none ${LD:-0} ${LN:-1}" > $OUT/drt_defer.req; echo "0.5 -1" > $OUT/drt_ab.req
  echo "$(date -u +%H:%M:%SZ) tier: $(req drt_tier "$COV" done)"
  grep -q FAILED $OUT/drt_tier.done && { echo "TIER_FAILED $NAME"; continue; }
  req drt_drop "$DROP"; req drt_opt "${OPTV:-0 3 3 3}"; echo "opt: $(docker logs hf-drt 2>&1 | grep "gpuopt switches set" | tail -1)"
  for i in $(seq 30); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_defer.req ] || [ -e $OUT/drt_ab.req ] || break; done
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/q_${TAG}_${NAME}_stats0.json
  echo "$(date -u +%H:%M:%SZ) pass $NAME: drop [$DROP] tier [$COV] late depth [${LD:-0}] lane [${LN:-1}] ($(docker logs hf-drt 2>&1 | grep "deferral set" | tail -1))"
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
  [ "$KEEP" = "$NAME" ] && mv $CAP/$NAME $RK || rm -rf "${CAP:?}/${NAME:?}"
  if [ "${STOP_INSIDE:-0}" = 1 ] && python3 -c "import json,sys; o=json.load(open(sys.argv[1]))['_overall']; sys.exit(0 if o['kld_mean'] <= 0.042 and o['dnll_mean'] <= 0.0148 and o['same_top'] >= 0.940 else 1)" $FO/q_${TAG}_${NAME}_vs_q8_bal.json 2>/dev/null; then
    echo "$(date -u +%H:%M:%SZ) $NAME inside the bar: STOP_INSIDE, remaining passes skipped"; break; fi
done
docker logs hf-drt > $FO/${TAG}_serve.log 2>&1; docker rm -f hf-drt >/dev/null 2>&1
rm -rf "$(dirname "${CAP:?}")/keep_${TAG:?}_${KEEP:?}" "${CAP:?}"
echo "$(date -u +%H:%M:%SZ) DONE $TAG"
