#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-19 EXL3 vs Q4_K GPU-expert speed points on one held boot_exl3.sh boot. Same protocol as d6 (warm-up point, then
# ROUNDS interleaved rounds through frontier_point.sh + waits.py, DEFER "none 0"). Entries "name|DROP|A B|FMT NRES"
# (FMT q4k|exl3): the resident pool is switched through drt_fmt.req only when "FMT NRES" changes. Every point asserts
# that the hook reports the expected format and that the GPU computed experts (no silent all-workstation fallback).
TAG=${TAG:-x1}; H=/data/heteroflash/repo; FP=$H/bench/dualrt/frontier_point.sh; OUT=$H/results/2026-11-17-dualrt
export FO=${FO:-$H/results/2026-11-19-exl3}; mkdir -p $FO
cur="${FMT_START:-q4k 112}"
hi() { curl -s -m 120 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hi","max_tokens":2}' >/dev/null; }
setfmt() {
  [ "$1" = "$cur" ] && return 0
  rm -f $OUT/drt_fmt.done; echo "$1" > $OUT/drt_fmt.req
  for i in $(seq 300); do hi; [ -s $OUT/drt_fmt.done ] && break; sleep 2; done
  local m; m=$(cat $OUT/drt_fmt.done 2>/dev/null)
  echo "$(date -u +%H:%M:%SZ) fmt -> [$1]: $m"
  case "$m" in *FAILED*|"") echo "FMT_SWITCH_FAILED"; return 1;; esac
  cur="$1"
}
check() {   # stats1, expected fmt, stats0
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
a, b = json.load(open(sys.argv[3])), json.load(open(sys.argv[1]))
pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
c = sum(pb[k][0] - pa[k][0] for k in pa) or 1; gpu = sum(pb[k][2] - pa[k][2] for k in pa) / c
ok = b.get("fmt") == sys.argv[2] and gpu > 0.5
print(f"CHECK fmt={b.get('fmt')} nres={b.get('nres')} gpu_experts/layer-window={gpu:.2f} -> {'ok' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
PY
}
if [ "${WARMUP:-1}" = 1 ]; then echo "$(date -u +%H:%M:%SZ) warm-up"; DEFER="none 0" bash $FP $TAG warmup "1 0 0" "0.7 -1" "8 0 0" none essay,chat,hermes 1; fi
for r in $(seq ${R0:-1} $(( ${R0:-1} + ${ROUNDS:-3} - 1 ))); do
  for p in "$@"; do
    IFS='|' read N D AB F <<< "$p"
    setfmt "$F" || exit 1
    echo "$(date -u +%H:%M:%SZ) round $r point $N [$F] A [$AB]"
    DEFER="none 0" bash $FP $TAG ${N}_r$r "1 0 0" "$AB" "$D" none essay,chat,hermes 1
    python3 $H/bench/dualrt/waits.py $FO/${TAG}_${N}_r${r}_stats0.json $FO/${TAG}_${N}_r${r}_stats1.json $FO/${TAG}_${N}_r${r}_client.jsonl > $FO/${TAG}_${N}_r${r}_waits.json 2>&1
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if k not in ('per_layer','dense')})" $FO/${TAG}_${N}_r${r}_waits.json 2>&1 | tail -1
    check $FO/${TAG}_${N}_r${r}_stats1.json "${F%% *}" $FO/${TAG}_${N}_r${r}_stats0.json || { echo "POINT_CHECK_FAILED $N r$r"; exit 1; }
  done
done
echo "$(date -u +%H:%M:%SZ) EXL3_POINTS_DONE"
