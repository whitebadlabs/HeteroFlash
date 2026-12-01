#!/bin/bash
# 2026-11-25 probe boot mtpp: GO=kvb,nvg (final gpuopt config), boot opt 1,1,3,0,0,0,1 (= reference), warm-up + 4 interleaved rounds.
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-mtp; D=$H/bench/dualrt; L=$FO/chain.log
echo "$(date -u +%H:%M:%SZ) probe boot mtpp started" >> $L
G="1 0 0"
GO=kvb,nvg OPT=1,1,3,0,0,0,1 RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 bash $D/run_mtp_speed.sh mtpp \
  "ref|1 1 3 0 0 0 1|$G" "q4k|1 1 3 0 1 0 1|$G" "bf|1 1 3 0 0 1 1|$G" "all|1 1 3 0 1 1 0|$G" > $FO/mtpp_run.log 2>&1
python3 $D/mtp_agg.py mtpp ref q4k bf all >> $L 2>&1
docker rm -f hf-drt >/dev/null 2>&1
echo "$(date -u +%H:%M:%SZ) PROBE_DONE" >> $L
