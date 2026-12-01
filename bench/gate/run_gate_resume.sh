#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-29 gate: resume G2 (task anchoring; resumable per item) + gl1 (16K repeat boot) after the 20:42Z abort. tmux -L hgate gresume.
# Marker GATE1_G2_COMPLETE only if every task file is complete and gl1 scored all 5 passes.
H=/data/heteroflash/repo; FO=$H/results/2026-11-28-gate; GD=$H/bench/gate; D=$H/bench/dualrt; L=$FO/chain.log; R=$FO/runs
t() { date -u +%H:%M:%SZ; }
for i in $(seq 720); do docker ps -q --filter name=^hf-drt$ | grep -q . || break; [ $((i % 60)) = 1 ] && echo "$(t) resume: waiting for hf-drt to go" >> $L; sleep 30; done
for p in 47201 47202; do timeout 3 bash -c "</dev/tcp/$WS_IP/$p" 2>/dev/null || { echo "$(t) resume: es port $p closed; stopping" >> $L; exit 1; }; done
echo "$(t) resume G2 + gl1 start (docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L
bash $D/memguard.sh & MG=$!
FO=$FO timeout -k 60 12h bash $GD/run_gate_G2.sh > $FO/G2b_run.log 2>&1; rc=$?
kill $MG 2>/dev/null
echo "$(t) resume G2 exit $rc" >> $L
miss=""
for pt in ref k8 L32 L46 k2 ref2; do
  for k in gsm8k:150 humaneval_exec:164 ifeval:100 longkv:$([ $pt = ref ] && echo 30 || echo 15); do
    f=$R/gg2_${pt}_${k%%:*}.jsonl; [ "$(wc -l < $f 2>/dev/null)" = "${k##*:}" ] || miss="$miss ${pt}/${k%%:*}($(wc -l < $f 2>/dev/null || echo 0)/${k##*:})"; done; done
n=$(ls $R/gl1_*_pertoken.npz 2>/dev/null | wc -l); [ "$n" = 5 ] || miss="$miss gl1($n/5)"
python3 $GD/gate_calib.py $FO >> $FO/calib.log 2>&1
if [ -z "$miss" ]; then echo "$(t) GATE1_G2_COMPLETE (all task files complete, gl1 5/5)" >> $L; else echo "$(t) resume INCOMPLETE:$miss (no completion marker)" >> $L; fi
