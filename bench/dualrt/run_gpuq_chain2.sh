#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 gpuq chain, relaunch after the 18:48Z power outage (copy of run_gpuq_chain.sh; Spark, tmux -L hgq session gqchain2).
# Changes: no LANE_ALL_DONE wait (lane chain died; es v6 restarted by hand) -> lane on iff the late port 47202 answers;
# resumable (every stage skips finished work: speed boots by TAG_table.json, quality passes by valid q_TAG_NAME_vs_q8_bal.json, full
# picks by gpuq_decide_full.json); SD anchor boot gps2 first; sanity gate logs instead of stopping; gps1 failure -> proxy speed order;
# second full boot (gpuq_decide.py full2, STOP_INSIDE) if no first-round full pass is inside; gpqf timeout 300m.
# Log results/2026-11-26-gpuq/chain.log (append only), always ends with GQ_ALL_DONE (EXIT trap, after removing hf-drt).
# Relaunch (safe any time, e.g. after another outage):
#   tmux -L hgq new -d -s gqchain2 "bash /data/heteroflash/repo/bench/dualrt/run_gpuq_chain2.sh > /data/heteroflash/repo/results/2026-11-26-gpuq/chain2.out 2>&1"
H=/data/heteroflash/repo; FO=$H/results/2026-11-26-gpuq; D=$H/bench/dualrt; L=$FO/chain.log
SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd; FP8=/data/heteroflash/models/mixed/full_iq2xxs_fp8
export FO; mkdir -p $FO; rm -f $FO/.reported
LANEINFO="(not decided)"
t() { date -u +%H:%M:%SZ; }
report() { [ -e $FO/.reported ] && return 0; touch $FO/.reported
  { echo; echo "## Chain results $(t) (appended by run_gpuq_chain2.sh)"; echo "lane: $LANEINFO"
    echo "### Speed gps2 (NVFP4-attn SD ckpt, anchor vs ln1 L32 44.07 tok/s / 67.5 ms/cycle)"; cat $FO/gps2_table.md 2>/dev/null || echo "(not run)"
    echo "### Subset quality gpqs (7 chunks, FP8 ckpt; paired KL vs k8)"; cat $FO/gpqs_table.md 2>/dev/null || echo "(not run)"
    grep -h "sanity" $L | tail -1
    echo "### Speed gps1 (FP8 ckpt)"; cat $FO/gps1_table.md 2>/dev/null || echo "(not run)"
    echo "### Full selection"; python3 -c "import json; d=json.load(open('$FO/gpuq_decide_full.json')); print('estimates', json.dumps(d['estimate'])); print('predicted inside', d['predicted_inside'], 'full passes', d['full_passes'], 'proxy speed', d.get('proxy_speed'))" 2>/dev/null || echo "(none)"
    python3 -c "import json; d=json.load(open('$FO/gpuq_decide_full2.json')); print('second full round', d)" 2>/dev/null
    echo "### Full quality gpqf (41 chunks, FP8 ckpt; paired KL vs first pass of its boot)"; cat $FO/gpqf_table.md 2>/dev/null || echo "(not run)"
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
okq() { python3 -c "import json,sys; json.load(open(sys.argv[1]))['_overall']" "$1" 2>/dev/null; }
echo "$(t) gpuq chain2 start (relaunch after the 18:48Z outage; resumable)" >> $L
PR=0; timeout 3 bash -c "exec 3<>/dev/tcp/$WS_IP/47202" 2>/dev/null && PR=1
MP=0; timeout 3 bash -c "exec 3<>/dev/tcp/$WS_IP/47201" 2>/dev/null && MP=1
[ "$MP" = 1 ] || { echo "$(t) main expert port 47201 does not answer: stopping" >> $L; exit 1; }
if [ "$PR" = 1 ]; then export NOLANE=0; LN=1; else export NOLANE=1; LN=0; fi
LANEINFO="es v6 (restarted after the outage); late port 47202 probe=$PR -> NOLANE=$NOLANE, late points LANE=$LN"
echo "$(t) $LANEINFO" >> $L
# 1 speed SD (today's NVFP4-attn stack) first = anchor check vs ln1: top-8 and the top-3 + 2 late anchor
E2=("k8n|8 0 0 1 1 0 0 0|0|0.5 -1||$LN" "L32n|3 0 0 1 1 0 0 0|2|0.5 -1||$LN")
if [ -s $FO/gps2_table.json ]; then echo "$(t) gps2 done before, skipped" >> $L; else
  waitfree 7200 || { echo "$(t) Spark busy 2 h before gps2, giving up" >> $L; exit 1; }
  echo "$(t) speed gps2 (SD, ${#E2[@]} points x 4 rounds)" >> $L
  CKPT=$SD GO=kvb,nvg OPT="1,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 timeout -k 60 2h bash $D/run_gpuq_speed.sh gps2 "${E2[@]}" > $FO/gps2_run.log 2>&1; clean
  echo "$(t) gps2: $(grep -h "SPEED_DONE\|FAILED\|refusing" $FO/gps2_run.log | tr "\n" " ")" >> $L; cat $FO/gps2_table.md >> $L 2>/dev/null
fi
echo "$(t) anchor: $(python3 -c "import json; d=json.load(open('$FO/gps2_table.json'))['L32n']; print('L32n %.2f tok/s %.1f ms/cycle vs ln1 L32 44.07 / 67.5 -> %+.1f%%' % (d['med_tok_s'], d['med_ms_cycle'], 100 * (d['med_tok_s'] / 44.07 - 1)))" 2>&1)" >> $L
# 2 subset quality (FP8): name|DROP|TIER|OPT (tier kvb eh nvg)|LD|LANE; first = paired base
Q=("k8|8 0 0 1 1 0 0 0|tcov none|0 1 3 3|0|$LN" "k7L1|7 0 0 1 1 0 0 0|tcov none|0 1 3 3|1|$LN" "k6L2|6 0 0 1 1 0 0 0|tcov none|0 1 3 3|2|$LN"
   "k5L3|5 0 0 1 1 0 0 0|tcov none|0 1 3 3|3|$LN" "k7m|7 0 0 1 1 0 0 0|tcov none|0 1 3 3|0|$LN" "k8kvb0|8 0 0 1 1 0 0 0|tcov none|0 0 3 3|0|$LN")
waitfree 7200 || { echo "$(t) Spark busy 2 h before gpqs, giving up" >> $L; exit 1; }
echo "$(t) subset quality gpqs (FP8; docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L; guard
CKPT=$FP8 TAG=gpqs GO=kvb OPT0="0,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 150m bash $D/run_gpuq_quality.sh "${Q[@]}" >> $FO/gpqs_run.log 2>&1; unguard; clean
echo "$(t) gpqs: $(grep -h "DONE gpqs\|FAILED\|refusing\|NOT HEALTHY" $FO/gpqs_run.log | tail -3 | tr "\n" " ")" >> $L
python3 $D/late_qtable.py $FO gpqs > $FO/gpqs_table.md 2>&1; cat $FO/gpqs_table.md >> $L
G=$(python3 -c "
import json; d=json.load(open('$FO/q_gpqs_k8_vs_q8_bal.json'))['_overall']
print('ok' if d['kld_mean'] <= 0.024 and d['same_top'] >= 0.950 else 'bad', round(d['kld_mean'], 4), round(d['dnll_mean'], 4), round(d['same_top'], 4))" 2>/dev/null || echo missing)
echo "$(t) sanity: k8 subset vs 11-18 ref_k8 (0.018/+0.0056/0.958; gate KL <= 0.024 and top-1 >= 0.950): $G" >> $L
case "$G" in ok*) ;; *) echo "$(t) SANITY GATE FAILED: calibration x1.40 not trusted; continuing (full evals decide)" >> $L;; esac
# 3 speed FP8: name|DROP|LD|A B|TIER|LANE
E=("k8|8 0 0 1 1 0 0 0|0|0.5 -1||$LN" "k7m|7 0 0 1 1 0 0 0|0|0.5 -1||$LN" "k7L1|7 0 0 1 1 0 0 0|1|0.5 -1||$LN"
   "k6L2|6 0 0 1 1 0 0 0|2|0.5 -1||$LN" "k5L3|5 0 0 1 1 0 0 0|3|0.5 -1||$LN" "L32f|3 0 0 1 1 0 0 0|2|0.5 -1||$LN")
if [ -s $FO/gps1_table.json ]; then echo "$(t) gps1 done before, skipped" >> $L; else
  waitfree 7200 || { echo "$(t) Spark busy 2 h before gps1, giving up" >> $L; exit 1; }
  echo "$(t) speed gps1 (FP8, ${#E[@]} points x 4 rounds)" >> $L
  CKPT=$FP8 GO=kvb OPT="1,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 timeout -k 60 4h bash $D/run_gpuq_speed.sh gps1 "${E[@]}" > $FO/gps1_run.log 2>&1; clean
  if grep -q "BOOT FAILED" $FO/gps1_run.log; then
    echo "$(t) gps1 boot failed ($(grep -h "NOT HEALTHY\|Error" $FO/gps1_boot.log | tail -2 | tr "\n" " ")); retry with KVB 4900000000 (KV size does not change decode speed)" >> $L
    mv $FO/gps1_run.log $FO/gps1_run_fail1.log; mv $FO/gps1_boot.log $FO/gps1_boot_fail1.log; sleep 30
    KVB=4900000000 CKPT=$FP8 GO=kvb OPT="1,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=4 timeout -k 60 4h bash $D/run_gpuq_speed.sh gps1 "${E[@]}" > $FO/gps1_run.log 2>&1; clean
  fi
  echo "$(t) gps1: $(grep -h "SPEED_DONE\|FAILED\|refusing" $FO/gps1_run.log | tr "\n" " ")" >> $L; cat $FO/gps1_table.md >> $L 2>/dev/null
fi
# 4 full 41-chunk passes (round 1 = gpuq_decide.py full, reused if decided before)
if [ -s $FO/gpuq_decide_full.json ]; then
  mapfile -t F < <(python3 -c "
import json; C={'k8':('8 0 0 1 1 0 0 0',0),'k7m':('7 0 0 1 1 0 0 0',0),'k7L1':('7 0 0 1 1 0 0 0',1),'k6L2':('6 0 0 1 1 0 0 0',2),'k5L3':('5 0 0 1 1 0 0 0',3)}
for n in json.load(open('$FO/gpuq_decide_full.json'))['full_passes']: print(f'{n}|{C[n][0]}|tcov none|0 1 3 3|{C[n][1]}|$LN')")
  echo "$(t) full passes (decided before): ${F[*]}" >> $L
else
  mapfile -t F < <(python3 $D/gpuq_decide.py full $FO gps1 gpqs $LN 2>> $FO/gpuq_decide.err)
  echo "$(t) full passes: ${F[*]}" >> $L
fi
fullboot() {   # $@ = entries; STOP_INSIDE from env
  waitfree 7200 || { echo "$(t) Spark busy 2 h before gpqf, giving up" >> $L; exit 1; }
  echo "$(t) full boot gpqf: $*" >> $L; guard
  FULL=1 CKPT=$FP8 TAG=gpqf GO=kvb OPT0="0,1,3,3" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 300m bash $D/run_gpuq_quality.sh "$@" >> $FO/gpqf_run.log 2>&1; unguard; clean
  echo "$(t) gpqf: $(grep -h "DONE gpqf\|FAILED\|refusing\|NOT HEALTHY\|STOP_INSIDE" $FO/gpqf_run.log | tail -3 | tr "\n" " ")" >> $L
  python3 $D/late_qtable.py $FO gpqf > $FO/gpqf_table.md 2>&1; cat $FO/gpqf_table.md >> $L; }
[ ${#F[@]} -gt 0 ] && fullboot "${F[@]}"
# 5 second full round only if nothing full-evaluated is inside: remaining candidates fastest first, k8 last, stop at the first inside
mapfile -t F2 < <(python3 $D/gpuq_decide.py full2 $FO gps1 gpqs gpqf $LN 2>> $FO/gpuq_decide.err)
if [ ${#F2[@]} -gt 0 ]; then echo "$(t) no full pass inside yet; second full round: ${F2[*]}" >> $L; export STOP_INSIDE=1; fullboot "${F2[@]}"; fi
python3 $D/gpuq_decide.py final $FO gps1 gpqs gpqf gps2 >> $L 2>&1
report
