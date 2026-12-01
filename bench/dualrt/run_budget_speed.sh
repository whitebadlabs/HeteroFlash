#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 expert budget: one hook_budget speed boot (boot_budget.sh) + warm-up + interleaved rounds.
#   run_budget_speed.sh TAG "name|DROP|LD|A B|KX" ...     (first point = reference and warm-up)
# env: GO, OPT (boot opt 1,1,3,0), RW, ROUNDS (5). Table FO/TAG_table.md. Round-1 liveness: kx points must report their table,
# late points late requests, else abort.
TAG=$1; shift
H=/data/heteroflash/repo; FO=${FO:-$H/results/2026-11-26-budget}; OUT=$H/results/2026-11-17-dualrt; D=$H/bench/dualrt
mkdir -p $FO
docker ps -q --filter name=^hf-drt$ | grep -q . && { echo "refusing: hf-drt running"; exit 3; }
bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
export HF_SPLIT_GO=${GO:-kvb,nvg} HF_SPLIT_RW=${RW:-kvb=2,eh=4,nvq=2,nvo=4} OPT=${OPT:-1,1,3,0}
rm -f $OUT/$TAG.stop
bash $D/boot_budget.sh $TAG > $FO/${TAG}_boot.log 2>&1 &
BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
stopit() { touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; kill $MG 2>/dev/null; }
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "BOOT FAILED"; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "gpuopt post-load\|nvg:\|gpuopt switches\|cuda free\|mailbox up\|pool" | head -20 > $FO/${TAG}_sites.log
pt() { IFS='|' read N DR LD AB KX <<< "$2"; echo "$(date -u +%H:%M:%SZ) $1 $N"; bash $D/budget_point.sh $TAG $1 "$DR" "$LD" "$AB" "${KX:-none}"; }
pt warmup "$1"
NAMES=()
for p in "$@"; do IFS='|' read N _ <<< "$p"; NAMES+=($N); done
for r in $(seq ${ROUNDS:-5}); do for p in "$@"; do IFS='|' read N _ <<< "$p"; pt ${N}_r$r "$p"; done
  if [ $r = 1 ]; then
    for p in "$@"; do IFS='|' read N DR LD AB KX <<< "$p"
      if [ "$LD" -gt 0 ]; then python3 -c "import json,sys;sys.exit(0 if json.load(open('$FO/${TAG}_${N}_r1_late.json')).get('late_live') else 1)" || { echo "LATE NOT LIVE at $N"; stopit; exit 2; }; fi
      if [ "${KX:-none}" != none ]; then python3 -c "import json,sys;sys.exit(0 if json.load(open('$FO/${TAG}_${N}_r1_late.json')).get('kx') else 1)" || { echo "KX NOT LIVE at $N"; docker logs hf-drt 2>&1 | grep -h "kx\|K table" | tail -3; stopit; exit 2; }; fi
    done
    echo "liveness ok"
  fi
done
python3 $D/budget_agg.py table $FO $TAG "${NAMES[@]}" | tee $FO/${TAG}_table.md
docker logs hf-drt 2>&1 | grep -h "deferral set\|expert drop set\|K table\|bad \|Error\|error" | cut -c1-300 | sort | uniq -c | sort -rn | head -40 > $FO/${TAG}_hooklog.txt
stopit
echo "$(date -u +%H:%M:%SZ) SPEED_DONE $TAG"
