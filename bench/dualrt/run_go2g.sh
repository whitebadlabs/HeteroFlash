#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 gpuopt go2g: re-measure of the final config after the noisy go2f boot (runs after run_go2_chain.sh's GO2_ALL_DONE).
# One boot, GO=kvb,eh,nvg, boot opt 1,1,0,0 (eh captured on rgemv), warm-up + 5 interleaved rounds:
#   fin  = opt 1 1 0 (tier + kvb MXFP8 + nvg; eh BF16 rgemv = same bytes as the original, 297 vs 296 us)
#   fineh= opt 1 1 2 (+ eh NVFP4)      k0 = opt 1 0 0 (kvb BF16 rgemv, lossless)
# Appends to chain_final.log; ends with a second GO2_ALL_DONE line.
H=/data/heteroflash/repo; FO=$H/results/2026-11-24-gpuopt; D=$H/bench/dualrt; L=$FO/chain_final.log
for i in $(seq 1440); do grep -q GO2_ALL_DONE $L && break; sleep 10; done
echo "$(date -u +%H:%M:%SZ) go2g re-measure boot started (final results: wait for the second GO2_ALL_DONE)" >> $L
for i in $(seq 60); do docker ps -q | grep -q . || break; sleep 10; done
G="1 0 0"
GO=kvb,eh,nvg OPT=1,1,0,0 RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=5 bash $D/run_go_speed.sh go2g "fin|1 1 0|$G" "fineh|1 1 2|$G" "k0|1 0 0|$G" > $FO/go2g_run.log 2>&1
python3 $D/robust_ms.py | grep "^go2g" >> $L
docker rm -f hf-drt >/dev/null 2>&1
echo "$(date -u +%H:%M:%SZ) GO2G_DONE" >> $L
echo "$(date -u +%H:%M:%SZ) GO2_ALL_DONE" >> $L
