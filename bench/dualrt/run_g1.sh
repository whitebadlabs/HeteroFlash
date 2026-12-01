#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 gpuopt boot go1: item 1 (parallel tier, opt[0]) + item 2 (FR-Spec draft head, gates[2]) against the same-boot ref.
# warm-up with opt 2 (in-kernel verify of the parallel tier on live windows; abort unless windows > 0 and bad == 0), then
# 3 interleaved rounds; each point aborts if the hook's opt does not match the request.
H=/data/heteroflash/repo; GP=$H/bench/dualrt/gpuopt_point.sh; TAG=${TAG:-go1}; FO=$H/results/2026-11-24-gpuopt
echo "$(date -u +%H:%M:%SZ) warmup (verify)"; bash $GP $TAG warmup_verify "2" "1 0 0"
python3 -c "import json,sys;s=json.load(open('$FO/${TAG}_warmup_verify_stats1.json'));v=s['ostat_tier_verify_windows_bad'];print('verify',v);sys.exit(0 if v[0]>0 and v[1]==0 else 1)" || { echo "VERIFY FAILED"; exit 1; }
P=("ref|0|1 0 0" "tier|1|1 0 0" "frs|0|1 0 1" "tier_frs|1|1 0 1")
for r in 1 2 3; do for p in "${P[@]}"; do IFS='|' read N O G <<< "$p"
  echo "$(date -u +%H:%M:%SZ) round $r $N"; bash $GP $TAG ${N}_r$r "$O" "$G"
  python3 -c "import json,sys;s=json.load(open('$FO/${TAG}_${N}_r${r}_stats1.json'));sys.exit(0 if s['opt'][0]==$O else 1)" || { echo "OPT MISMATCH at $N"; exit 1; }
done; done
echo "$(date -u +%H:%M:%SZ) G1_DONE"
