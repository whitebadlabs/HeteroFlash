#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 late lane chain, Spark side (unattended; tmux -L hln on the Spark). Log results/2026-11-26-lane/chain.log.
# Ends by touching FO/spark_done (always, via the EXIT trap, after removing hf-drt); the NAS orchestrator (run_lane_orch.sh) then
# keeps or restores the workstation expert server (es) and appends "LANE_ALL_DONE". es is already v6 (swapped and checked 14:11Z).
# 1 wait until the Spark is free (no hf-drt, no GPU apps but whisper :9300, foreign containers light: <= 100% CPU and <= 8 GiB)
# 2 unit test test_lane.py   3 in-situ v6 check (main lane vs v5 golden replies, late lane vs the same, both at once)
# 4 speed boot ln1 (8 points x 5 rounds)   5 subset quality boot lnq   6 full 41-chunk boot lnf (lane_decide.py full)   7 decision
H=/data/heteroflash/repo; FO=$H/results/2026-11-26-lane; D=$H/bench/dualrt; L=$FO/chain.log; ST=$FO/srvtest
export FO; mkdir -p $FO; rm -f $FO/spark_done $FO/insitu_ok $FO/.reported
t() { date -u +%H:%M:%SZ; }
report() {   # decision + PROGRESS.md section, once, on any exit after the speed boot produced a table
  [ -s $FO/ln1_table.json ] || return 0; [ -e $FO/.reported ] && return 0; touch $FO/.reported
  python3 $D/lane_decide.py final $FO ln1 lnq lnf > $FO/lane_decision.md 2>> $FO/lane_decide.err || echo "(lane_decide.py final failed: $(tail -1 $FO/lane_decide.err))" >> $FO/lane_decision.md
  cat $FO/lane_decision.md >> $L
  { echo; echo "## Chain results $(t) (appended by run_lane_chain.sh)"; echo "### In-situ v6 check"; echo '```'; cat $FO/insitu.out; echo '```'
    echo "### Speed ln1 (same boot, warm-up + 5 interleaved rounds; *s = lane off = hook_late single-lane order; late server ms = compute time, v6 lane and v5-style main lane alike)"; cat $FO/ln1_table.md 2>/dev/null
    echo "### Subset quality lnq (7 chunks; paired KL vs L46s)"; cat $FO/lnq_table.md 2>/dev/null || echo "(not run)"
    echo "### Full quality lnf"; cat $FO/lnf_table.md 2>/dev/null || echo "(not run)"
    cat $FO/lane_decision.md 2>/dev/null; } >> $FO/PROGRESS.md; }
fin() { report; docker rm -f hf-drt hf-lane-test >/dev/null 2>&1
  for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids
  echo "$(t) spark chain end (hf-drt removed, Spark free)" >> $L; touch $FO/spark_done; }
trap fin EXIT; trap "exit 143" TERM INT HUP
busy() {   # prints the reason when busy; exports FOREIGN_OK (regex of light foreign containers) when free
  docker ps -q --filter name=^hf-drt$ | grep -q . && { echo hf-drt; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do ps -o args= -p $p | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" || echo "$p:$m"; done)
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  ok=""; heavy=""
  while read n cpu mem; do [ -z "$n" ] && continue; [ "$n" = hf-drt ] && continue
    c=${cpu%\%}; case "$mem" in *GiB) mg=${mem%GiB};; *MiB) mg=0;; *) mg=0;; esac
    if awk -v c="$c" -v m="$mg" 'BEGIN{exit !(c > 100 || m > 8)}'; then heavy="$heavy $n($cpu,$mem)"; else ok="$ok|$n"; fi
  done < <(docker stats --no-stream --format "{{.Name}} {{.CPUPerc}} {{.MemUsage}}" 2>/dev/null | awk '{print $1, $2, $3}')
  [ -n "$heavy" ] && { echo "foreign heavy:$heavy"; return 0; }
  export FOREIGN_OK="${ok#|}"; [ -z "$FOREIGN_OK" ] && export FOREIGN_OK='^$'
  return 1; }
waitfree() {   # $1 max seconds; free = 3 consecutive free checks 30 s apart
  local n=0 i=0 b
  while [ $i -lt $1 ]; do
    if b=$(busy); then n=0; [ $((i % 1800)) = 0 ] && echo "$(t) waiting: $b" >> $L; else n=$((n + 1)); [ $n -ge 3 ] && { busy > /dev/null; return 0; }; fi
    sleep 30; i=$((i + 30)); done
  return 1; }
echo "$(t) lane chain start" >> $L
waitfree 21600 || { echo "$(t) Spark not free after 6 h, giving up" >> $L; exit 1; }
echo "$(t) Spark free (foreign ok: $FOREIGN_OK; docker: $(docker ps --format '{{.Names}}' | tr '\n' ' ')); unit test" >> $L
bash $D/run_lane_unit.sh $FO/test_lane.out >> $L
grep -q '"all_ok": true' $FO/test_lane.out || { echo "$(t) UNIT TEST FAILED (test_lane.out); stopping" >> $L; exit 1; }
# in-situ check of the production es (v6): main lane vs v5 golden replies, late lane vs the same, then both at once
export HF_PACK=$ST/dense_pack_header.bin
{ python3 -I $ST/test_v6.py main $WS_IP 47201 $ST/gold_v5.bin; python3 -I $ST/test_v6.py late $WS_IP 47202 $ST/gold_v5.bin
  python3 -I $ST/test_v6.py late $WS_IP 47202 $ST/gold_v5.bin > $FO/insitu_conc_late.out 2>&1 & P=$!
  python3 -I $ST/test_v6.py main $WS_IP 47201 $ST/gold_v5.bin; wait $P; cat $FO/insitu_conc_late.out; } > $FO/insitu.out 2>&1
cat $FO/insitu.out >> $L
[ "$(grep -c '"ok": true' $FO/insitu.out)" = 4 ] && touch $FO/insitu_ok || { echo "$(t) IN-SITU v6 CHECK FAILED; stopping" >> $L; exit 1; }
# speed entries: name|DROP (K TAU RN UNION SUB D RES TR)|LD|A B|TIER|LANE
E=("ref|4 0 0 1 1 0 0 0|0|0.5 -1||1"
   "refs|4 0 0 1 1 0 0 0|0|0.5 -1||0"
   "L32s|3 0 0 1 1 0 0 0|2|0.5 -1||0"
   "L32|3 0 0 1 1 0 0 0|2|0.5 -1||1"
   "L46s|4 0 0 1 1 0 0 0|2|0.5 -1||0"
   "L46|4 0 0 1 1 0 0 0|2|0.5 -1||1"
   "L36|3 0 0 1 1 0 0 0|3|0.5 -1||1"
   "L48|4 0 0 1 1 0 0 0|4|0.5 -1||1")
echo "$(t) speed boot ln1: ${#E[@]} points x ${ROUNDS:-5} rounds (docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L
ROUNDS=${ROUNDS:-5} timeout -k 60 5h bash $D/run_lane_speed.sh ln1 "${E[@]}" > $FO/ln1_run.log 2>&1
echo "$(t) ln1: $(grep -h "SPEED_DONE\|FAILED\|refusing" $FO/ln1_run.log | tr "\n" " ")" >> $L
cat $FO/ln1_table.md >> $L 2>/dev/null
grep -q "SPEED_DONE ln1" $FO/ln1_run.log || exit 1
# subset quality (7 chunks): L46s first (paired base: L46 lane vs single-lane should be ~0), then L46, ref, the new variants
Q=("L46s|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|2|0" "L46|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|2|1" "ref|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|0|1"
   "L36|3 0 0 1 1 0 0 0|tcov none|0 1 3 0|3|1" "L48|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|4|1")
waitfree 7200 || { echo "$(t) Spark busy for 2 h before the quality boot, giving up" >> $L; exit 1; }
echo "$(t) subset quality boot lnq (docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L
bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
TAG=lnq GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 3h bash $D/run_lane_quality.sh "${Q[@]}" > $FO/lnq_run.log 2>&1
kill $MG 2>/dev/null
echo "$(t) lnq: $(grep -h "DONE lnq\|FAILED" $FO/lnq_run.log | tr "\n" " ")" >> $L
python3 $D/late_qtable.py $FO lnq | tee $FO/lnq_table.md >> $L 2>&1
F=$(python3 $D/lane_decide.py full $FO ln1 lnq 2>> $FO/lane_decide.err) || echo "$(t) lane_decide.py full FAILED: $(tail -1 $FO/lane_decide.err)" >> $L
if [ -n "$F" ]; then
  waitfree 7200 || { echo "$(t) Spark busy for 2 h before the full boot, giving up" >> $L; exit 1; }
  echo "$(t) full 41-chunk boot lnf: $F" >> $L
  bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
  FULL=1 TAG=lnf GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 2h bash $D/run_lane_quality.sh "$F" > $FO/lnf_run.log 2>&1
  kill $MG 2>/dev/null
  echo "$(t) lnf: $(grep -h "DONE lnf\|FAILED" $FO/lnf_run.log | tr "\n" " ")" >> $L
  python3 $D/late_qtable.py $FO lnf | tee $FO/lnf_table.md >> $L 2>&1
else
  echo "$(t) no full eval: no new lane variant within the subset-estimated bar (lane_decide_full.json)" >> $L
fi
report
