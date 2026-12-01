#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 gpuopt quality boot gq1 (7-chunk subset): ref (all sites original) vs kvb BF16/MXFP8/NVFP4 rgemv and nvg rgemv.
# eh is not exercised (agree mode has no MTP). Memory guard on for the run. Log: results/2026-11-24-gpuopt/gq1.log
H=/data/heteroflash/repo; FO=$H/results/2026-11-24-gpuopt
docker ps -q | grep -q . && { echo "refusing: containers running"; exit 3; }
bash $H/bench/dualrt/memguard.sh & MG=$!
D="4 0 0 1 1 0 0 0"
TAG=${TAG:-gq1} GO=kvb,eh,nvg OPT0="0,3,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" bash $H/bench/dualrt/run_gq_quality.sh \
  "ref|$D|tcov none|0 3 3 3" "kvb0|$D|tcov none|0 0 3 3" "kvb1|$D|tcov none|0 1 3 3" "kvb2|$D|tcov none|0 2 3 3" "nvg|$D|tcov none|0 3 3 0"
kill $MG 2>/dev/null; docker rm -f hf-drt >/dev/null 2>&1
grep -h "gpuopt post-load\|path active\|stash\|switches set\|refused\|bad opt\|FAILED" $FO/${TAG:-gq1}_serve.log | head -40
echo "$(date -u +%H:%M:%SZ) GQ1_DONE"
