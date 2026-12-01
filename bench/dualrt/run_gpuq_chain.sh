#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 gpuq chain (Spark, tmux -L hgq): fastest setting inside the two-GPU EXL3 control bar. Log results/2026-11-26-gpuq/chain.log,
# ends with GQ_ALL_DONE (always, EXIT trap, after removing hf-drt). Does not touch es on the workstation (uses whatever the lane chain left).
# 0 wait for LANE_ALL_DONE (lane chain) + Spark free; lane on iff lane_decision.json keep_v6 and the late port answers
# 1 subset quality gpqs (FP8 ckpt, 7 chunks) + sanity gate  2 speed gps1 (FP8 ckpt)  3 speed gps2 (NVFP4-attn SD ckpt, today's stack)
# 4 full 41-chunk gpqf for gpuq_decide.py full picks  5 gpuq_decide.py final -> PROGRESS.md
H=/data/heteroflash/repo; FO=$H/results/2026-11-26-gpuq; D=$H/bench/dualrt; L=$FO/chain.log; LF=$H/results/2026-11-26-lane
SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd; FP8=/data/heteroflash/models/mixed/full_iq2xxs_fp8
export FO; mkdir -p $FO; rm -f $FO/.reported
LANEINFO="(not decided)"
t() { date -u +%H:%M:%SZ; }
report() { [ -e $FO/.reported ] && return 0; touch $FO/.reported
  { echo; echo "## Chain results $(t) (appended by run_gpuq_chain.sh)"; echo "lane: $LANEINFO"
    echo "### Subset quality gpqs (7 chunks, FP8 ckpt; paired KL vs k8)"; cat $FO/gpqs_table.md 2>/dev/null || echo "(not run)"
    grep -h "sanity" $L
    echo "### Speed gps1 (FP8 ckpt)"; cat $FO/gps1_table.md 2>/dev/null || echo "(not run)"
    echo "### Speed gps2 (NVFP4-attn SD ckpt)"; cat $FO/gps2_table.md 2>/dev/null || echo "(not run)"
    echo "### Full selection"; python3 -c "import json; d=json.load(open('$FO/gpuq_decide_full.json')); print('estimates', json.dumps(d['estimate'])); print('predicted inside', d['predicted_inside'], 'full passes', d['full_passes'])" 2>/dev/null || echo "(none)"
    echo "### Full quality gpqf (41 chunks, FP8 ckpt; paired KL vs first pass)"; cat $FO/gpqf_table.md 2>/dev/null || echo "(not run)"
    echo "### Summary (gpuq_decide.py final)"; python3 $D/gpuq_decide.py final $FO gps1 gpqs gpqf gps2 2>&1; } >> $FO/PROGRESS.md; }
fin() { report; docker rm -f hf-drt >/dev/null 2>&1
  for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids
  echo "$(t) GQ_ALL_DONE (hf-drt removed, Spark free)" >> $L; }
trap fin EXIT; trap "exit 143" TERM INT HUP
busy() {   # as run_lane_chain.sh
  docker ps -q --filter name=^hf-drt$ | grep -q . && { echo hf-drt; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do ps -o args= -p $p | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" || echo "$p:$m"; done)
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  ok=""; heavy=""
  while read n cpu mem; do [ -z "$n" ] && continue; [ "$n" = hf-drt ] && continue
    c=${cpu%\%}; case "$mem" in *GiB) mg=${mem%GiB};; *) mg=0;; esac
    if awk -v c="$c" -v m="$mg" 'BEGIN{exit !(c > 100 || m > 8)}'; then heavy="$heavy $n($cpu,$mem)"; else ok="$ok|$n"; fi
  done < <(docker stats --no-stream --format "{{.Name}} {{.CPUPerc}} {{.MemUsage}}" 2>/dev/null | awk '{print $1, $2, $3}')
  [ -n "$heavy" ] && { echo "foreign heavy:$heavy"; return 0; }
  export FOREIGN_OK="${ok#|}"; [ -z "$FOREIGN_OK" ] && export FOREIGN_OK='^$'
  return 1; }
waitfree() { local n=0 i=0 b
  while [ $i -lt $1 ]; do
    if b=$(busy); then n=0; [ $((i % 1800)) = 0 ] && echo "$(t) waiting: $b" >> $L; else n=$((n + 1)); [ $n -ge 3 ] && { busy > /dev/null; return 0; }; fi
    sleep 30; i=$((i + 30)); done
  return 1; }
guard() { bash $D/memguard.sh & echo $! >> $FO/.memguard_pids; }
unguard() { for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids; }
clean() { docker rm -f hf-drt >/dev/null 2>&1; }
echo "$(t) gpuq chain start; waiting for LANE_ALL_DONE" >> $L
for i in $(seq 1440); do grep -q LANE_ALL_DONE $LF/chain.log 2>/dev/null && break; sleep 30; done
grep -q LANE_ALL_DONE $LF/chain.log || { echo "$(t) no LANE_ALL_DONE after 12 h, giving up" >> $L; exit 1; }
K=$(python3 -c "import json; print(int(bool(json.load(open('$LF/lane_decision.json')).get('keep_v6'))))" 2>/dev/null || echo 0)
PR=0; timeout 3 bash -c "exec 3<>/dev/tcp/$WS_IP/47202" 2>/dev/null && PR=1
if [ "$K" = 1 ] && [ "$PR" = 1 ]; then export NOLANE=0; LN=1; else export NOLANE=1; LN=0; fi
LANEINFO="lane_decision keep_v6=$K, late port 47202 probe=$PR -> NOLANE=$NOLANE, late points LANE=$LN"
echo "$(t) LANE_ALL_DONE seen; $LANEINFO" >> $L
waitfree 21600 || { echo "$(t) Spark not free after 6 h, giving up" >> $L; exit 1; }
# 1 subset quality (FP8): name|DROP|TIER|OPT (tier kvb eh nvg)|LD|LANE; first = paired base
Q=("k8|8 0 0 1 1 0 0 0|tcov none|0 1 3 3|0|$LN" "k7L1|7 0 0 1 1 0 0 0|tcov none|0 1 3 3|1|$LN" "k6L2|6 0 0 1 1 0 0 0|tcov none|0 1 3 3|2|$LN"
   "k5L3|5 0 0 1 1 0 0 0|tcov none|0 1 3 3|3|$LN" "k7m|7 0 0 1 1 0 0 0|tcov none|0 1 3 3|0|$LN" "k8kvb0|8 0 0 1 1 0 0 0|tcov none|0 0 3 3|0|$LN")
echo "$(t) subset quality gpqs (FP8; docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L; guard
CKPT=$FP8 TAG=gpqs GO=kvb OPT0="0,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 150m bash $D/run_gpuq_quality.sh "${Q[@]}" > $FO/gpqs_run.log 2>&1; unguard; clean
echo "$(t) gpqs: $(grep -h "DONE gpqs\|FAILED\|refusing\|NOT HEALTHY" $FO/gpqs_run.log | tr "\n" " ")" >> $L
python3 $D/late_qtable.py $FO gpqs > $FO/gpqs_table.md 2>&1; cat $FO/gpqs_table.md >> $L
# sanity gate (fixed before results): k8 subset must look like the 11-18 FP8 ref_k8 subset (KL 0.018, dNLL +0.0056, top-1 95.8%)
G=$(python3 -c "
import json; d=json.load(open('$FO/q_gpqs_k8_vs_q8_bal.json'))['_overall']
print('ok' if d['kld_mean'] <= 0.024 and d['same_top'] >= 0.950 else 'bad', round(d['kld_mean'], 4), round(d['dnll_mean'], 4), round(d['same_top'], 4))" 2>/dev/null || echo missing)
echo "$(t) sanity: k8 subset vs 11-18 ref_k8 (0.018/+0.0056/0.958; gate KL <= 0.024 and top-1 >= 0.950): $G" >> $L
case "$G" in ok*) ;; *) echo "$(t) SANITY GATE FAILED: stopping before the speed/full boots" >> $L; exit 1;; esac
# 2 speed FP8: name|DROP|LD|A B|TIER|LANE
E=("k8|8 0 0 1 1 0 0 0|0|0.5 -1||$LN" "k7m|7 0 0 1 1 0 0 0|0|0.5 -1||$LN" "k7L1|7 0 0 1 1 0 0 0|1|0.5 -1||$LN"
   "k6L2|6 0 0 1 1 0 0 0|2|0.5 -1||$LN" "k5L3|5 0 0 1 1 0 0 0|3|0.5 -1||$LN" "L32f|3 0 0 1 1 0 0 0|2|0.5 -1||$LN")
waitfree 7200 || { echo "$(t) Spark busy 2 h before gps1, giving up" >> $L; exit 1; }
echo "$(t) speed gps1 (FP8, ${#E[@]} points x 4 rounds)" >> $L
CKPT=$FP8 GO=kvb OPT="1,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 timeout -k 60 4h bash $D/run_gpuq_speed.sh gps1 "${E[@]}" > $FO/gps1_run.log 2>&1; clean
if grep -q "BOOT FAILED" $FO/gps1_run.log; then
  echo "$(t) gps1 boot failed ($(grep -h "NOT HEALTHY\|Error" $FO/gps1_boot.log | tail -2 | tr "\n" " ")); retry with KVB 4900000000 (KV size does not change decode speed)" >> $L
  mv $FO/gps1_run.log $FO/gps1_run_fail1.log; mv $FO/gps1_boot.log $FO/gps1_boot_fail1.log; sleep 30
  KVB=4900000000 CKPT=$FP8 GO=kvb OPT="1,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 timeout -k 60 4h bash $D/run_gpuq_speed.sh gps1 "${E[@]}" > $FO/gps1_run.log 2>&1; clean
fi
echo "$(t) gps1: $(grep -h "SPEED_DONE\|FAILED\|refusing" $FO/gps1_run.log | tr "\n" " ")" >> $L; cat $FO/gps1_table.md >> $L 2>/dev/null
# 3 speed SD (today's NVFP4-attn stack): top-8 and the top-3 + 2 late anchor
E2=("k8n|8 0 0 1 1 0 0 0|0|0.5 -1||$LN" "L32n|3 0 0 1 1 0 0 0|2|0.5 -1||$LN")
waitfree 7200 || { echo "$(t) Spark busy 2 h before gps2, giving up" >> $L; exit 1; }
echo "$(t) speed gps2 (SD, ${#E2[@]} points x 4 rounds)" >> $L
CKPT=$SD GO=kvb,nvg OPT="1,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 timeout -k 60 2h bash $D/run_gpuq_speed.sh gps2 "${E2[@]}" > $FO/gps2_run.log 2>&1; clean
echo "$(t) gps2: $(grep -h "SPEED_DONE\|FAILED\|refusing" $FO/gps2_run.log | tr "\n" " ")" >> $L; cat $FO/gps2_table.md >> $L 2>/dev/null
# 4 full 41-chunk passes
mapfile -t F < <(python3 $D/gpuq_decide.py full $FO gps1 gpqs $LN 2>> $FO/gpuq_decide.err)
echo "$(t) full passes: ${F[*]}" >> $L
if [ ${#F[@]} -gt 0 ]; then
  waitfree 7200 || { echo "$(t) Spark busy 2 h before gpqf, giving up" >> $L; exit 1; }
  guard
  FULL=1 CKPT=$FP8 TAG=gpqf GO=kvb OPT0="0,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 200m bash $D/run_gpuq_quality.sh "${F[@]}" > $FO/gpqf_run.log 2>&1; unguard; clean
  echo "$(t) gpqf: $(grep -h "DONE gpqf\|FAILED\|refusing\|NOT HEALTHY" $FO/gpqf_run.log | tr "\n" " ")" >> $L
  python3 $D/late_qtable.py $FO gpqf > $FO/gpqf_table.md 2>&1; cat $FO/gpqf_table.md >> $L
fi
python3 $D/gpuq_decide.py final $FO gps1 gpqs gpqf gps2 >> $L 2>&1
report
