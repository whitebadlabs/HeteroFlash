#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 hook_trunc speed points (copy of run_iq2t_points.sh) on one held boot_iq2t.sh boot (d6 protocol: warm-up, ROUNDS interleaved rounds,
# frontier_point.sh + waits.py, DEFER "none 0"). Entries "name|DROP|A B|POOL" with POOL "full" (Q4_K 112/layer, no IQ2) or
# literal drt_tier.req commands (e.g. "q4kB 0; iq2csv P; covcsv P"); the pool is switched only when POOL changes.
# Per point: health gate (decode round trip <= 1.10 x d6 fit of the workstation experts actually sent, stats field 7).
TAG=${TAG:-trs}; H=/data/heteroflash/repo; FP=$H/bench/dualrt/frontier_point.sh; OUT=$H/results/2026-11-17-dualrt
export FO=${FO:-$H/results/2026-11-23-trunc}; N1=${N1:-80}; mkdir -p $FO
cur="full"
hi() { curl -s -m 120 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hi","max_tokens":2}' >/dev/null; }
setpool() {
  [ "$1" = "$cur" ] && return 0
  local cmd want="$1"
  if [ "$1" = full ]; then cmd="q4kB 1; res 112"; else cmd="$1"; fi   # else: literal tier commands
  rm -f $OUT/drt_tier.done; echo "$cmd" > $OUT/drt_tier.req
  for i in $(seq 400); do hi; [ -s $OUT/drt_tier.done ] && break; sleep 2; done
  local m; m=$(cat $OUT/drt_tier.done 2>/dev/null); echo "$(date -u +%H:%M:%SZ) pool -> [$cmd]: $m"
  case "$m" in *FAILED*|"") echo "POOL_SWITCH_FAILED"; return 1;; esac
  cur="$want"
}
gate() {
  python3 - "$@" <<'PY'
import json, sys
w = json.load(open(sys.argv[1])); a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
c = sum(pb[k][0] - pa[k][0] for k in pa) or 1
f = lambda i: round(sum(pb[k][i] - pa[k][i] for k in pa) / c, 2)
cpu = f(7); fit = 0.272 + 0.0706 * cpu; rt = w["decode_round_trip_ms"]
print("GATE " + json.dumps({"tok_s": w["tok_s"], "committed": w.get("committed_per_cycle"), "U": f(1), "gpu_q4k": f(2), "R": f(3), "forced": f(4),
      "trunc": f(5), "mean_picks": f(6), "cpu": cpu, "rt_ms": rt, "fit_ms": round(fit, 3), "ratio": round(rt / fit, 3), "gate": "ok" if rt <= 1.10 * fit else "FAIL"}))
PY
}
if [ "${WARMUP:-1}" = 1 ]; then echo "$(date -u +%H:%M:%SZ) warm-up"; DEFER="none 0" bash $FP $TAG warmup "1 0 0" "0.5 -1" "5 0 0 1 1 0 0 0" none essay,chat,hermes 1; fi
for r in $(seq ${R0:-1} $(( ${R0:-1} + ${ROUNDS:-3} - 1 ))); do
  for p in "$@"; do
    IFS='|' read N D AB PL <<< "$p"
    setpool "$PL" || exit 1
    echo "$(date -u +%H:%M:%SZ) round $r point $N [$PL] drop [$D] A [$AB]"
    DEFER="none 0" bash $FP $TAG ${N}_r$r "1 0 0" "$AB" "$D" none essay,chat,hermes 1 | tail -1
    python3 $H/bench/dualrt/waits.py $FO/${TAG}_${N}_r${r}_stats0.json $FO/${TAG}_${N}_r${r}_stats1.json $FO/${TAG}_${N}_r${r}_client.jsonl > $FO/${TAG}_${N}_r${r}_waits.json 2>&1
    gate $FO/${TAG}_${N}_r${r}_waits.json $FO/${TAG}_${N}_r${r}_stats0.json $FO/${TAG}_${N}_r${r}_stats1.json | tee $FO/${TAG}_${N}_r${r}_gate.json
  done
done
echo "$(date -u +%H:%M:%SZ) TRUNC_POINTS_DONE"
