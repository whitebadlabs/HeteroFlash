#!/bin/bash
# 2026-11-25 probe boot mtpp2 (after the Q4_K ordering fix): GO=kvb,nvg, boot opt 1,1,3,0,0,0,1 (= reference), warm-up + 3 rounds.
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-mtp; D=$H/bench/dualrt; L=$FO/chain.log
echo "$(date -u +%H:%M:%SZ) probe boot mtpp2 started" >> $L
G="1 0 0"
GO=kvb,nvg OPT=1,1,3,0,0,0,1 RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=3 bash $D/run_mtp_speed.sh mtpp2 \
  "ref|1 1 3 0 0 0 1|$G" "q4k|1 1 3 0 1 0 1|$G" "q4ks|1 1 3 0 2 0 1|$G" "bf|1 1 3 0 0 1 1|$G" "all|1 1 3 0 1 1 0|$G" > $FO/mtpp2_run.log 2>&1
python3 $D/mtp_agg.py mtpp2 ref q4k q4ks bf all >> $L 2>&1
docker rm -f hf-drt >/dev/null 2>&1
echo "$(date -u +%H:%M:%SZ) PROBE2_DONE" >> $L
