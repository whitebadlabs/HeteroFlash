#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-28 gate phase 1 chain (unattended, resumable; tmux -L hgate session gchain on the Spark). Log results/2026-11-28-gate/chain.log.
# Stages (each skips finished passes): A floors (agree boot ga1) -> F faults (agree boot gf1, max-model-len 16448 for the 16K docs)
# -> G1 spec boot (generation smoke + generation faults + tool-eval) -> G2 spec boot (task anchoring) -> analysis (gate_calib.py).
# Before every boot: wait until the Spark is free (no hf-drt, no perfproj-* container, no foreign GPU app, foreign containers light;
# jupyter tolerated). Ends with "GATE1_ALL_DONE" in chain.log (EXIT trap), hf-drt removed.
# Relaunch (safe any time): tmux -L hgate new -d -s gchain "bash /data/heteroflash/repo/bench/gate/run_gate_chain.sh >> /data/heteroflash/repo/results/2026-11-28-gate/chain.out 2>&1"
H=/data/heteroflash/repo; FO=$H/results/2026-11-28-gate; GD=$H/bench/gate; D=$H/bench/dualrt; L=$FO/chain.log
export FO; mkdir -p $FO/runs
t() { date -u +%H:%M:%SZ; }
OWN=0   # 2026-11-29: set to 1 only once this chain starts a boot; the EXIT trap removes containers only then (an idle chain killed
#   on 11-29 20:42Z removed the G2 server it did not own)
fin() { [ $OWN = 1 ] && docker rm -f hf-drt hf-gate-tooleval hf-gate-exec >/dev/null 2>&1; touch $H/results/2026-11-17-dualrt/gg1.stop $H/results/2026-11-17-dualrt/gg2.stop
  for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids
  [ -x $GD/gate_calib.py ] || [ -f $GD/gate_calib.py ] && python3 $GD/gate_calib.py $FO >> $FO/calib.log 2>&1
  echo "$(t) GATE1_ALL_DONE (Spark freed: hf-drt removed)" >> $L; }
trap fin EXIT; trap "exit 143" TERM INT HUP
busy() {
  docker ps -q --filter name=^hf-drt$ | grep -q . && { echo hf-drt; return 0; }
  docker ps --format '{{.Names}}' | grep -q '^perfproj' && { echo "perfproj: $(docker ps --format '{{.Names}}' | grep '^perfproj' | tr '\n' ' ')"; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do
      ps -o args= -p $p 2>/dev/null | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" && continue
      docker ps -q --filter name=^jupyter$ | grep -q . && [ "$(docker top jupyter -eo pid 2>/dev/null | grep -cx " *$p")" -gt 0 ] && continue
      echo "$p:$m"; done)
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  heavy=""
  while read n cpu mem; do [ -z "$n" ] && continue; c=${cpu%\%}; case "$mem" in *GiB) mg=${mem%GiB};; *) mg=0;; esac
    [ "$n" = jupyter ] && { awk -v m="$mg" 'BEGIN{exit !(m > 12)}' && heavy="$heavy $n($mem)"; continue; }
    awk -v c="$c" -v m="$mg" 'BEGIN{exit !(c > 100 || m > 8)}' && heavy="$heavy $n($cpu,$mem)"
  done < <(docker stats --no-stream --format "{{.Name}} {{.CPUPerc}} {{.MemUsage}}" 2>/dev/null | awk '{print $1, $2, $3}')
  [ -n "$heavy" ] && { echo "foreign heavy:$heavy"; return 0; }
  return 1; }
waitfree() { local n=0 i=0 b
  while [ $i -lt $1 ]; do
    if b=$(busy); then n=0; [ $((i % 1800)) = 0 ] && echo "$(t) waiting: $b" >> $L; else n=$((n + 1)); [ $n -ge 3 ] && return 0; fi
    sleep 30; i=$((i + 30)); done; return 1; }
esok() { for p in 47201 47202; do timeout 3 bash -c "</dev/tcp/$WS_IP/$p" 2>/dev/null || return 1; done; }
guard() { OWN=1; bash $D/memguard.sh & echo $! >> $FO/.memguard_pids; }
unguard() { for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids; }
qboot() {  # $1 TAG, $2 timeout, rest entries; env MML
  local tag=$1 to=$2; shift 2
  waitfree 21600 || { echo "$(t) Spark not free after 6 h before $tag, giving up" >> $L; exit 1; }
  esok || { echo "$(t) es ports 47201/47202 closed before $tag; stopping (es is never restarted by this chain)" >> $L; exit 1; }
  echo "$(t) quality boot $tag: ${#@} entries (docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L
  guard; TAG=$tag timeout -k 60 $to bash $GD/run_gate_quality.sh "$@" > $FO/${tag}_run.log 2>&1; unguard
  echo "$(t) $tag: $(grep -h "DONE $tag\|FAILED\|refusing" $FO/${tag}_run.log | tr "\n" " ") | done jsons: $(ls $FO/runs/${tag}_*.json 2>/dev/null | grep -vc stats)" >> $L
  grep -h "^{" $FO/${tag}_run.log | python3 -c "import sys,json; [print('   ', round(json.loads(l)['kld_mean'],5), json.loads(l)['md5_kld_dnll_same'][:8]) for l in sys.stdin]" >> $L 2>/dev/null; }
echo "$(t) gate chain start (docker: $(docker ps --format '{{.Names}}' | tr '\n' ' '))" >> $L
R="4 0 0 1 1 0 0 0"; K3="3 0 0 1 1 0 0 0"; K8="8 0 0 1 1 0 0 0"; K2="2 0 0 1 1 0 0 0"; TC="tcov none"
# ---- A: known-good floors on S14 (+ fault-site smoke on 1 chunk)
A=("ref|$R|$TC|0 1 3 0|0|1|none|s14"
   "smk_none|$R|$TC|0 1 3 0|0|1|none|s1" "smk_scale|$R|$TC|0 1 3 0|0|1|scale 0.05|s1" "smk_drop|$R|$TC|0 1 3 0|0|1|drop 8|s1"
   "smk_router|$R|$TC|0 1 3 0|0|1|router 0.1|s1" "smk_pos|$R|$TC|0 1 3 0|0|1|pos 16|s1" "smk_mask|$R|$TC|0 1 3 0|0|1|mask 4|s1"
   "smk_kv|$R|$TC|0 1 3 0|0|1|kv 0.2|s1" "smk_num|$R|$TC|0 1 3 0|0|1|num 3|s1" "smk_none2|$R|$TC|0 1 3 0|0|1|none|s1"
   "refK|$R|$TC|0 3 3 3|0|1|none|s14" "kvb3|$R|$TC|0 3 3 0|0|1|none|s14" "nvg3|$R|$TC|0 1 3 3|0|1|none|s14" "tierP|$R|$TC|1 1 3 0|0|1|none|s14"
   "L32|$K3|$TC|0 1 3 0|2|1|none|s14" "L32s|$K3|$TC|0 1 3 0|2|0|none|s14" "L46|$R|$TC|0 1 3 0|2|1|none|s14" "L46s|$R|$TC|0 1 3 0|2|0|none|s14"
   "k8|$K8|$TC|0 1 3 0|0|1|none|s14" "k2|$K2|$TC|0 1 3 0|0|1|none|s14")
qboot ga1 6h "${A[@]}"
# ---- F: injected faults on the incumbent (top-4), S14; position/KV/mask also on the 16K docs (direct KL vs the clean 16K pass)
F=("ref|$R|$TC|0 1 3 0|0|1|none|s14" "lb_clean|$R|$TC|0 1 3 0|0|1|none|lb2")
for f in "scale 0.01" "scale 0.05" "scale 0.2" "drop 1" "drop 8" "drop 42" "router 0.02" "router 0.1" "router 0.5" \
         "pos 1" "pos 16" "pos 256" "mask 1" "mask 4" "mask 64" "kv 0.05" "kv 0.2" "kv 1.0" "num 5" "num 3" "num 1"; do
  F+=("f_${f/ /_}|$R|$TC|0 1 3 0|0|1|$f|s14"); done
for k in 1 2 3; do F+=("f_tok$k|$R|$TC|0 1 3 0|0|1|none|s14_tok$k"); done
for f in "pos 1" "pos 16" "pos 256" "mask 1" "mask 4" "mask 64" "kv 0.05" "kv 0.2" "kv 1.0"; do F+=("lb_${f/ /_}|$R|$TC|0 1 3 0|0|1|$f|lb2"); done
F+=("lb_clean2|$R|$TC|0 1 3 0|0|1|none|lb2")
MML=16448 qboot gf1 12h "${F[@]}"
# ---- G1 / G2: spec boots (scripts written separately; skipped if absent)
for g in G1 G2; do
  s=$GD/run_gate_${g}.sh
  [ -f $s ] || { echo "$(t) $g: $s missing, skipped" >> $L; continue; }
  [ -e $FO/${g}.done ] && { echo "$(t) $g already done" >> $L; continue; }
  waitfree 21600 || { echo "$(t) Spark not free after 6 h before $g, giving up" >> $L; exit 1; }
  esok || { echo "$(t) es ports closed before $g; stopping" >> $L; exit 1; }
  echo "$(t) $g start" >> $L; guard; timeout -k 60 14h bash $s > $FO/${g}_run.log 2>&1; rc=$?; unguard
  echo "$(t) $g exit $rc: $(tail -2 $FO/${g}_run.log | tr '\n' ' ')" >> $L
done
