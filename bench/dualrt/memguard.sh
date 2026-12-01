#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 gpuopt memory guard: stop hf-drt if MemAvailable < 4 GiB or swap use grows by > 8 GiB (2 GiB tripped on a normal boot: swap +3 GiB at 32 GiB available) over the start value.
L=/data/heteroflash/repo/results/2026-11-24-gpuopt/memguard.log
s0=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print t-f}' /proc/meminfo)
echo "$(date -u +%H:%M:%SZ) guard start swap_used_kb=$s0" >> $L
while true; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo); s=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print t-f}' /proc/meminfo)
  if [ $a -lt 4194304 ] || [ $((s - s0)) -gt 8388608 ]; then
    echo "$(date -u +%H:%M:%SZ) GUARD TRIP avail_kb=$a swap_used_kb=$s; stopping hf-drt" >> $L; docker rm -f hf-drt >/dev/null 2>&1; docker rm -f hf-gpuopt-test >/dev/null 2>&1; exit 1
  fi
  sleep 3
done
