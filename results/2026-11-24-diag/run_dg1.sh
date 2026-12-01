#!/bin/bash
# Diag 1: best config (top-4 + union + x64 mean, A 0.5, full Q4_K pool 112/layer) on the held dg1 boot.
# warm-up, then 3 rounds of the ref point (essay, chat, hermes); workstation es sampled during round 2.
H=/data/heteroflash/repo; FP=$H/bench/dualrt/frontier_point.sh; export FO=$H/results/2026-11-24-diag
DEFER="none 0" bash $FP dg1 warmup "1 0 0" "0.5 -1" "4 0 0 1 1 0 0 0" none essay,chat,hermes 1 | tail -1
for r in 1 2 3; do
  echo "$(date -u +%H:%M:%SZ) round $r"
  DEFER="none 0" bash $FP dg1 ref_r$r "1 0 0" "0.5 -1" "4 0 0 1 1 0 0 0" none essay,chat,hermes 1 | tail -1
  python3 $H/bench/dualrt/waits.py $FO/dg1_ref_r${r}_stats0.json $FO/dg1_ref_r${r}_stats1.json $FO/dg1_ref_r${r}_client.jsonl > $FO/dg1_ref_r${r}_waits.json 2>&1
  python3 -c "import json;w=json.load(open(\"$FO/dg1_ref_r${r}_waits.json\"));print({k:v for k,v in w.items() if k!=\"per_layer\"})"
done
echo "$(date -u +%H:%M:%SZ) DG1_DONE"
