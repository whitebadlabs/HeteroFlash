#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 gpuq: copy of run_lane_speed.sh booting boot_gpuq.sh (CKPT, NOLANE). Was: one hook_lane speed boot + warm-up + interleaved rounds.
#   run_lane_speed.sh TAG "name|DROP|LD|A B|TIER|LANE" ...     (first point = reference and warm-up)
# LANE 1 = late requests on the second lane, 0 = hook_late single-lane order (same boot). env: GO, OPT, RW, ROUNDS (5), FOREIGN_OK.
# Summary table: FO/TAG_table.md (lane_agg.py)
TAG=$1; shift
H=/data/heteroflash/repo; FO=${FO:-$H/results/2026-11-26-gpuq}; OUT=$H/results/2026-11-17-dualrt; D=$H/bench/dualrt
export FO; mkdir -p $FO
docker ps -q --filter name=^hf-drt$ | grep -q . && { echo "refusing: hf-drt running"; exit 3; }
bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
export HF_SPLIT_GO=${GO:-kvb,nvg} HF_SPLIT_RW=${RW:-kvb=2,eh=4,nvq=2,nvo=4} OPT=${OPT:-1,1,3,0}
rm -f $OUT/$TAG.stop
bash $D/boot_gpuq.sh $TAG > $FO/${TAG}_boot.log 2>&1 &
BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
stopit() { touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; kill $MG 2>/dev/null; }
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "BOOT FAILED"; tail -5 $FO/${TAG}_boot.log; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "gpuopt post-load\|nvg:\|gpuopt switches\|cuda free\|mailbox up\|pool\|late lane\|SO_BUSY" | head -20 > $FO/${TAG}_sites.log
cat $FO/${TAG}_sites.log
pt() { IFS='|' read N DR LD AB TI LN <<< "$2"; echo "$(date -u +%H:%M:%SZ) $1 $N (docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))"; bash $D/lane_point.sh $TAG $1 "$DR" "$LD" "$AB" "$TI" "${LN:-1}"; }
pt warmup "$1"
NAMES=()
for p in "$@"; do IFS='|' read N _ <<< "$p"; NAMES+=($N); done
for r in $(seq ${ROUNDS:-5}); do for p in "$@"; do IFS='|' read N _ <<< "$p"; pt ${N}_r$r "$p"; done
  if [ $r = 1 ]; then   # liveness: late points must send late requests; lane points must use the lane, single-lane points must not
    for p in "$@"; do IFS='|' read N DR LD AB TI LN <<< "$p"; [ "$LD" -gt 0 ] || continue
      python3 - $FO/${TAG}_${N}_r1_late.json ${LN:-1} <<'PY' || { echo "LIVENESS FAILED at $N"; docker logs hf-drt 2>&1 | grep -h "deferral\|late" | tail -5; stopit; exit 2; }
import json, sys
d = json.load(open(sys.argv[1])); ln = int(sys.argv[2])
ok = d.get("late_live") and (d.get("lane_live") if ln else not d.get("lane_live"))
print("liveness", d["point"], "late", d.get("late_live"), "lane", d.get("lane_live"), "want lane", ln, "ok", bool(ok))
sys.exit(0 if ok else 1)
PY
    done
    echo "late lane: $(docker logs hf-drt 2>&1 | grep -h "late lane:" | tail -1)"
    echo "pend misses: $(docker logs hf-drt 2>&1 | grep -c "deferral: no pending layer")"
  fi
done
python3 $D/lane_agg.py table $FO $TAG "${NAMES[@]}" | tee $FO/${TAG}_table.md
docker logs hf-drt 2>&1 | grep -h "deferral set\|expert drop set\|tier\b\|res \|late\|Error\|error" | sort | uniq -c | sort -rn | head -40 > $FO/${TAG}_hooklog.txt
stopit
cp $OUT/${TAG}_serve.log $FO/${TAG}_serve.log 2>/dev/null
echo "$(date -u +%H:%M:%SZ) SPEED_DONE $TAG"
