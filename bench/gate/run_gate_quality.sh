#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-28 gate phase 1: one agree-mode quality boot (copy of bench/dualrt/run_gpuq_quality.sh: hook_fault instead of hook_lane, SD
# checkpoint default, per-entry token set + fault switch, scorer bench/gate/score_gate.py; resumable: skips entries whose json exists).
#   run_gate_quality.sh "name|DROP|TIER|OPT|LD|LANE|FAULT|SET" ...
#   FAULT = "none" or "CLASS S" (drt_fault.req);  SET = s14 | s14_tok1 | s14_tok2 | s14_tok3 | lb2 | full | ext (v2, 43 chunks) | long32 (v2, 2 x 32K docs)
#   lb2 entries are scored in direct mode against the boot's first lb2 entry (must be the clean pass; its capture is kept until the end).
# env: TAG, FO (results dir), CKPT, MML (max-model-len; default 8192 = serve.sh agree default), GO/OPT0/RW as run_gpuq_quality.sh
set -u
TAG=${TAG:-gq1}; H=/data/heteroflash/repo; cd $H; OUT=$H/results/2026-11-17-dualrt; FO=${FO:-$H/results/2026-11-28-gate}
IMG=local/hf-spark-native:1; SD=${CKPT:-/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd}; C=/data/heteroflash/cache
CAP=$C/dualrt/cap_$TAG; REF=/data/heteroflash/models/gguf/kld/base_q8_0_bal.kld; G=$H/data/gate
S14=0,3,6,9,12,15,18,21,24,27,30,33,36,39; ALL=$(seq -s, 0 40)
mkdir -p $FO/runs
okjson() { python3 -c "import json,sys; json.load(open(sys.argv[1]))['kld_mean']" "$1" 2>/dev/null; }
TODO=(); for P in "$@"; do IFS="|" read NAME _ <<< "$P"; if okjson $FO/runs/${TAG}_${NAME}.json; then echo "skip $NAME (done)"; else TODO+=("$P"); fi; done
[ ${#TODO[@]} = 0 ] && { echo "$(date -u +%H:%M:%SZ) DONE $TAG (all passes already done)"; exit 0; }
# an lb2 pass needs the clean lb2 capture of THIS boot: if any lb2 entry is pending, redo the clean one too
if printf '%s\n' "${TODO[@]}" | grep -q '|lb2$'; then for P in "$@"; do case "$P" in *"|none|lb2") printf '%s\n' "${TODO[@]}" | grep -qxF "$P" || TODO=("$P" "${TODO[@]}"); break;; esac; done; fi
set -- "${TODO[@]}"
rm -rf "${CAP:?}"; mkdir -p $CAP; chmod 777 $CAP
export GPU_UTIL=0.84 HF_SPLIT_MODE=1 HF_SPLIT_NRES=0 HF_SPLIT_HOT=/out/hotset_calib.json HF_SPLIT_A=0.5 HF_SPLIT_B=-1 \
  HF_SPLIT_LMHEAD_VG=84992 HF_SPLIT_KDA_HC=0 HF_SPLIT_KEEPALIVE_US=50 HF_SPLIT_DROP=1 HF_SPLIT_F32=0 HF_SPLIT_DEFER=1 \
  HF_SPLIT_MEAN=/out/expert_mean_imx5_x64.npy HF_SPLIT_TRUNC_DIR=/trunc HF_HOOK_DIR=hook_fault HF_SPLIT_LANE=1 HF_SPLIT_LATE=1 \
  HF_SPLIT_GO=${GO:-kvb,eh,nvg} HF_SPLIT_OPT=${OPT0:-0,1,3,0} HF_SPLIT_RW=${RW:-kvb=2,eh=4,nvq=2,nvo=4} M=$SD HF_SPLIT_LANE_PORT=47202
export HF_SPLIT=1 HF_SPLIT_CAPTURE=/cap HF_SPLIT_STATS=/out/${TAG}_stats.json MNBT=4 FOREIGN_OK="${FOREIGN_OK:-jupyter}|perfproj-dl"
[ -n "${MML:-}" ] && export EXTRA_ARGS="--max-model-len $MML"
echo stop > $CAP/capture.cur; rm -f $OUT/drt_fault.req $OUT/drt_fault.done
EXTRA_DOCKER="--cap-add NET_ADMIN -v $CAP:/cap -v $C/trunc/out:/trunc:ro" bash $H/bench/dualrt/serve_lane.sh $TAG agree || { docker rm -f hf-drt >/dev/null 2>&1; echo "BOOT_FAILED $TAG"; exit 1; }
docker logs hf-drt 2>&1 | grep -h "fault hooks\|cuda free\|late lane\|gpuopt" | head -8
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
req() {  # $1 file stem, $2 content: write, wait for consumption (and .done if $3 = done)
  rm -f $OUT/$1.done; echo "$2" > $OUT/$1.req
  for i in $(seq 400); do hi; [ -e $OUT/$1.req ] || break; sleep 1; done
  [ "${3:-}" = done ] && { for i in $(seq 200); do [ -s $OUT/$1.done ] && break; sleep 3; done; cat $OUT/$1.done; }
}
rm -f $OUT/drt_load.done; req drt_load "" done
echo "$(date -u +%H:%M:%SZ) tier load: $(req drt_tier "${TRUNC_LOAD:-trunc 256 all}" done)"
grep -q FAILED $OUT/drt_tier.done && { echo TRUNC_LOAD_FAILED; docker rm -f hf-drt; exit 1; }
LBK=""
for P in "$@"; do
  IFS="|" read NAME DROP COV OPTV LD LN FAULT SET <<< "$P"
  echo "1 0 0" > $OUT/drt_gates.req; echo "none ${LD:-0} ${LN:-1}" > $OUT/drt_defer.req; echo "0.5 -1" > $OUT/drt_ab.req
  echo "$(date -u +%H:%M:%SZ) tier: $(req drt_tier "$COV" done)"
  grep -q FAILED $OUT/drt_tier.done && { echo "TIER_FAILED $NAME"; continue; }
  req drt_drop "$DROP"; req drt_opt "${OPTV:-0 1 3 0}"; req drt_fault "${FAULT:-none}" done
  for i in $(seq 30); do hi; [ -e $OUT/drt_gates.req ] || [ -e $OUT/drt_defer.req ] || [ -e $OUT/drt_ab.req ] || break; done
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/runs/${TAG}_${NAME}_stats0.json
  case $SET in full) TOK=$H/data/q_eval_balanced_v1.tokens.json; IDS=$ALL;; s14) TOK=$G/s14.tokens.json; IDS=$S14;;
    s14_tok*) TOK=$G/$SET.tokens.json; IDS=$S14;; s1) TOK=$G/s1.tokens.json; IDS=0;; lb2) TOK=$G/lb2.tokens.json; IDS="";;
    ext) TOK=$G/v2ext.tokens.json; IDS=$(seq -s, 0 42);; long32) TOK=$G/v2long.tokens.json; IDS=0,1;; *) echo "bad SET $SET"; continue;; esac
  REFF=$REF; [ $SET = ext ] && REFF=$(dirname $REF)/base_q8_0_v2ext.kld; [ $SET = long32 ] && REFF=$(dirname $REF)/base_q8_0_v2long.kld
  echo "$(date -u +%H:%M:%SZ) pass $NAME: drop [$DROP] opt [$OPTV] late [$LD] lane [$LN] fault [$FAULT] set $SET ($(cat $OUT/drt_fault.done 2>/dev/null))"
  python3 -I $H/bench/dualrt/quality_client.py $TOK http://127.0.0.1:8095/v1/completions $CAP > $FO/runs/${TAG}_${NAME}_client.log 2>&1
  echo stop > $CAP/capture.cur; hi; sleep 3
  touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $FO/runs/${TAG}_${NAME}_stats1.json
  mkdir -p $CAP/$NAME; mv $CAP/logits_*.npy $CAP/$NAME/ 2>/dev/null; cp $CAP/capture_rows.json $FO/runs/${TAG}_${NAME}_capture_rows.json 2>/dev/null
  echo "$(date -u +%H:%M:%SZ) $NAME logits files: $(ls $CAP/$NAME/logits_*.npy 2>/dev/null | wc -l)"
  if [ $SET = lb2 ]; then
    if [ -z "$LBK" ]; then LBK=$NAME; mv $CAP/$NAME $CAP/keep_lb; fi
    docker run --rm --user $(id -u):$(id -g) -v $H:/h -v $CAP:/cap --entrypoint python3 $IMG /h/bench/gate/score_gate.py direct /cap/keep_lb /cap/$( [ "$LBK" = "$NAME" ] && echo keep_lb || echo $NAME) \
      /h/data/gate/lb2.tokens.json /h/${FO#$H/}/runs/${TAG}_${NAME} 2>&1 | tail -1
  else
    docker run --rm --user $(id -u):$(id -g) -v $H:/h -v $CAP:/cap -v $(dirname $REF):/ref:ro --entrypoint python3 $IMG /h/bench/gate/score_gate.py ref \
      /ref/$(basename $REFF) /cap/$NAME $IDS /h/${FO#$H/}/runs/${TAG}_${NAME} 2>&1 | tail -1
  fi
  rm -rf "${CAP:?}/${NAME:?}"
done
docker logs hf-drt > $FO/runs/${TAG}_serve.log 2>&1; docker rm -f hf-drt >/dev/null 2>&1
rm -rf "${CAP:?}"
echo "$(date -u +%H:%M:%SZ) DONE $TAG"
