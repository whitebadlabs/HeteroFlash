#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 late weak picks chain (unattended; tmux -L hlt). Log results/2026-11-25-late/chain.log, ends "LATE_ALL_DONE".
# 1 wait: adapt chain ADAPT_ALL_DONE + no hf-drt + no GPU compute apps (+ wb-delete75-build small or gone)
# 2 unit test test_late.py (container hf-late-test)    3 speed boot lt1 (5 rounds) + phase 2 (A 0.6 / 0.4 for the fastest late variant, 3 rounds)
# 4 subset quality boot lq1 (late_decide.py quality)  5 full 41-chunk boot lqf for the best variant (late_decide.py full), if any
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-late; D=$H/bench/dualrt; L=$FO/chain.log; C=/data/heteroflash/cache
AL=$H/results/2026-11-25-adapt/chain.log
mkdir -p $FO
t() { date -u +%H:%M:%SZ; }
fin() { docker rm -f hf-drt hf-late-test >/dev/null 2>&1
  for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids
  echo "$(t) LATE_ALL_DONE (Spark freed: hf-drt removed)" >> $L; }
echo "$(t) late chain start (waiting for ADAPT_ALL_DONE)" >> $L
for i in $(seq 4320); do grep -q ADAPT_ALL_DONE $AL 2>/dev/null && break; sleep 10; done
grep -q ADAPT_ALL_DONE $AL || { echo "$(t) adapt chain never finished (12 h), giving up" >> $L; echo "$(t) LATE_ALL_DONE (nothing run)" >> $L; exit 1; }
busy() {
  docker ps -q --filter name=^hf-drt$ | grep -q . && { echo hf-drt; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do ps -o args= -p $p | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" || echo "$p:$m"; done)   # whisper :9300 (2 GB, permanent) ignored
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  if docker ps --format "{{.Names}}" | grep -q "^wb-delete75-build$"; then
    m=$(docker stats --no-stream --format "{{.MemUsage}}" wb-delete75-build | awk "{print \$1}")
    case "$m" in *GiB) awk -v v="${m%GiB}" "BEGIN{exit !(v > 8)}" && { echo "wb-delete75-build $m"; return 0; };; esac
  fi
  return 1; }
for i in $(seq 1080); do b=$(busy) || break; [ $((i % 60)) = 1 ] && echo "$(t) waiting: $b" >> $L; sleep 10; done
busy >/dev/null && { echo "$(t) Spark not free after 3 h, giving up" >> $L; echo "$(t) LATE_ALL_DONE (nothing run)" >> $L; exit 1; }
trap fin EXIT; trap "exit 143" TERM INT HUP
echo "$(t) Spark free; unit test" >> $L
timeout -k 30 1500 docker run --rm --name hf-late-test --gpus all --ipc=host -e TORCH_EXTENSIONS_DIR=/ext -v $C/hf_ext:/ext -v $D:/drt:ro \
  --entrypoint python3 local/hf-spark-native:1 /drt/test_late.py /drt/hook_late/hf_drt.cu > $FO/test_late.out 2>&1
tail -1 $FO/test_late.out >> $L
grep -q '"all_ok": true' $FO/test_late.out || { echo "$(t) UNIT TEST FAILED (see test_late.out); stopping" >> $L; exit 1; }
# speed entries: name|DROP (K TAU RN UNION SUB D RES TR)|LD|A B|TIER
E=("ref|4 0 0 1 1 0 0 0|0|0.5 -1|"
   "L48|4 0 0 1 1 0 0 0|4|0.5 -1|"
   "L46|4 0 0 1 1 0 0 0|2|0.5 -1|"
   "L36|3 0 0 1 1 0 0 0|3|0.5 -1|"
   "L48c|4 0 0 1 1 4 1 0|4|0.5 -1|res 112"
   "L36c|3 0 0 1 1 3 1 0|3|0.5 -1|res 112"
   "k3|3 0 0 1 1 0 0 0|0|0.5 -1|")
echo "$(t) speed boot lt1: ${#E[@]} points x ${ROUNDS:-5} rounds + phase 2" >> $L
DECIDE2=1 ROUNDS=${ROUNDS:-5} ROUNDS2=${ROUNDS2:-3} timeout -k 60 5h bash $D/run_late_speed.sh lt1 "${E[@]}" > $FO/lt1_run.log 2>&1
echo "$(t) lt1: $(grep -h "SPEED_DONE\|FAILED\|refusing" $FO/lt1_run.log | tr "\n" " ")" >> $L
cat $FO/lt1_table.md >> $L 2>/dev/null; cat $FO/lt1_table2.md >> $L 2>/dev/null
grep -q "SPEED_DONE lt1" $FO/lt1_run.log || exit 1
mapfile -t Q < <(python3 $D/late_decide.py quality $FO lt1 "${E[@]}")
echo "$(t) subset quality boot lq1: ${Q[*]}" >> $L
for i in $(seq 60); do docker ps -q --filter name=^hf-drt$ | grep -q . || break; sleep 10; done
bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
TAG=lq1 GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 3h bash $D/run_late_quality.sh "${Q[@]}" > $FO/lq1_run.log 2>&1
kill $MG 2>/dev/null
echo "$(t) lq1: $(grep -h "DONE lq1\|FAILED" $FO/lq1_run.log | tr "\n" " ")" >> $L
python3 $D/late_qtable.py $FO lq1 | tee $FO/lq1_table.md >> $L 2>&1
F=$(python3 $D/late_decide.py full $FO lt1 lq1 "${E[@]}" 2>> $FO/lt1_decide.err)
if [ -n "$F" ]; then
  echo "$(t) full 41-chunk boot lqf: $F" >> $L
  bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
  FULL=1 TAG=lqf GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 2h bash $D/run_late_quality.sh "$F" > $FO/lqf_run.log 2>&1
  kill $MG 2>/dev/null
  echo "$(t) lqf: $(grep -h "DONE lqf\|FAILED" $FO/lqf_run.log | tr "\n" " ")" >> $L
  python3 $D/late_qtable.py $FO lqf | tee $FO/lqf_table.md >> $L 2>&1
else
  echo "$(t) no full eval: no late variant faster than the same-boot reference within the subset-estimated bar (lt1_decide_full.json)" >> $L
fi
{ echo; echo "## Chain results $(t) (appended by run_late_chain.sh)"; echo "### Speed lt1 phase 1"; cat $FO/lt1_table.md 2>/dev/null
  echo "### Speed lt1 phase 2"; cat $FO/lt1_table2.md 2>/dev/null || echo "(skipped: $(tail -1 $FO/lt1_decide.err 2>/dev/null))"
  echo "### Subset quality lq1"; cat $FO/lq1_table.md 2>/dev/null; echo "### Full quality lqf"; cat $FO/lqf_table.md 2>/dev/null || echo "(not run)"
  echo "### Decision"; cat $FO/lt1_decide_full.json 2>/dev/null; } >> $FO/PROGRESS.md
