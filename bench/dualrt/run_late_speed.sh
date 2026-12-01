#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 late weak picks: one hook_late speed boot (boot_late.sh) + warm-up + interleaved rounds.
#   run_late_speed.sh TAG "name|DROP|LD|A B|TIER" ...     (first point = reference and warm-up)
# env: GO (HF_SPLIT_GO), OPT (boot opt), RW (HF_SPLIT_RW), ROUNDS (5), PHASE2 = "name|DROP|LD|A B|TIER;..." extra points for
# ROUNDS2 more interleaved rounds (with the reference) on the same boot, read from file $FO/${TAG}_phase2.txt if it exists
# after phase 1 (written by a decider between phases). Summary table: FO/TAG_table.md
TAG=$1; shift
H=/data/heteroflash/repo; FO=${FO:-$H/results/2026-11-25-late}; OUT=$H/results/2026-11-17-dualrt; D=$H/bench/dualrt
mkdir -p $FO
docker ps -q --filter name=^hf-drt$ | grep -q . && { echo "refusing: hf-drt running"; exit 3; }
bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
export HF_SPLIT_GO=${GO:-kvb,nvg} HF_SPLIT_RW=${RW:-kvb=2,eh=4,nvq=2,nvo=4} OPT=${OPT:-1,1,3,0}
rm -f $OUT/$TAG.stop
bash $D/boot_late.sh $TAG > $FO/${TAG}_boot.log 2>&1 &
BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
stopit() { touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; kill $MG 2>/dev/null; }
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "BOOT FAILED"; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "gpuopt post-load\|nvg:\|gpuopt switches\|cuda free\|mailbox up\|pool" | head -20 > $FO/${TAG}_sites.log
cat $FO/${TAG}_sites.log
pt() { IFS='|' read N DR LD AB TI <<< "$2"; echo "$(date -u +%H:%M:%SZ) $1 $N"; bash $D/late_point.sh $TAG $1 "$DR" "$LD" "$AB" "$TI"; }
IFS='|' read N0 _ <<< "$1"
pt warmup "$1"
NAMES=()
for p in "$@"; do IFS='|' read N _ <<< "$p"; NAMES+=($N); done
for r in $(seq ${ROUNDS:-5}); do for p in "$@"; do IFS='|' read N _ <<< "$p"; pt ${N}_r$r "$p"; done
  if [ $r = 1 ]; then   # liveness: every late point must have sent late requests, else the path is not active -> abort
    for p in "$@"; do IFS='|' read N DR LD _ <<< "$p"; [ "$LD" -gt 0 ] || continue
      python3 -c "import json,sys;sys.exit(0 if json.load(open('$FO/${TAG}_${N}_r1_late.json')).get('late_live') else 1)" || { echo "LATE NOT LIVE at $N (no late requests)"; docker logs hf-drt 2>&1 | grep -h "deferral\|late" | tail -5; stopit; exit 2; }
    done
    echo "late path live: $(docker logs hf-drt 2>&1 | grep -h "deferral set" | tail -1)"
    echo "pend misses: $(docker logs hf-drt 2>&1 | grep -c "deferral: no pending layer")"
  fi
done
python3 $D/late_agg.py table $FO $TAG "${NAMES[@]}" | tee $FO/${TAG}_table.md
if [ -n "${DECIDE2:-}" ]; then
  python3 $D/late_decide.py phase2 $FO $TAG "$@" > $FO/${TAG}_phase2.txt 2>> $FO/${TAG}_decide.err
  echo "phase 2 points: $(cat $FO/${TAG}_phase2.txt)"
fi
if [ -s $FO/${TAG}_phase2.txt ]; then
  mapfile -t P2 < $FO/${TAG}_phase2.txt
  N2=($N0); for p in "${P2[@]}"; do IFS='|' read N _ <<< "$p"; N2+=($N); done
  for r in $(seq 6 $((5 + ${ROUNDS2:-3}))); do pt ${N0}_r$r "$1"; for p in "${P2[@]}"; do IFS='|' read N _ <<< "$p"; pt ${N}_r$r "$p"; done; done
  # phase-2 table: rounds 6.. only (same-boot, interleaved with the reference)
  python3 - $FO $TAG "${N2[@]}" <<'PY' | tee $FO/${TAG}_table2.md
import json, glob, re, statistics, sys
fo, tag, names = sys.argv[1], sys.argv[2], sys.argv[3:]
ref = None
print("| point (phase 2, rounds 6+) | rounds | tok/s med (per round) | vs ref | committed | ms/cycle | MoE blocked ms/win | late blocked | late server ms | main server ms |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"{fo}/{tag}_{n}_r*_late.json")) if (m := re.search(rf"/{tag}_{n}_r(\d+)_late.json$", f)) and int(m.group(1)) >= 6]
    if not rs: continue
    md = lambda k: statistics.median(r[k] for r in rs)
    t = md("tok_s"); ref = ref or t
    print(f"| {n} | {len(rs)} | {t:.2f} ({' / '.join(f'{r['tok_s']:.1f}' for r in rs)}) | {100*(t/ref-1):+.1f}% | {md('committed'):.3f} | {md('ms_cycle'):.1f} | {md('moe_blocked_ms_win'):.2f} | {md('late_blocked_ms_win'):.2f} | {md('late_server_ms'):.3f} | {md('main_server_ms'):.3f} |")
PY
fi
docker logs hf-drt 2>&1 | grep -h "deferral set\|expert drop set\|tier\b\|res \|late\|Error\|error" | sort | uniq -c | sort -rn | head -40 > $FO/${TAG}_hooklog.txt
stopit
cp $OUT/${TAG}_serve.log $FO/${TAG}_serve.log 2>/dev/null
echo "$(date -u +%H:%M:%SZ) SPEED_DONE $TAG"
