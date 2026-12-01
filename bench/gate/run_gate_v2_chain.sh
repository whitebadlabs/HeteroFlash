#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-29 gate phase 1 v2 chain (after the Q8 v2 reference, ref_v2_orch.sh on the NAS): eval v2 ext (43 chunks) + 32K block captures.
# Stages: wait for REF_V2_DONE + es -> agree boot gv1 (max-model-len 32832): ext + long32 at ref, L32, L46, k8; 32K repeats; position/mask/KV faults on long32 -> gate_calib.py.
# tmux -L hgate session gv2chain; ends with "GATE1_ALL_DONE (v2)" in chain.log.
H=/data/heteroflash/repo; FO=$H/results/2026-11-28-gate; GD=$H/bench/gate; D=$H/bench/dualrt; L=$FO/chain.log
export FO FOREIGN_OK="jupyter|perfproj-dl"; mkdir -p $FO/runs
t() { date -u +%H:%M:%SZ; }
OWN=0   # 2026-11-29: set to 1 only once this chain starts a boot; the EXIT trap removes containers only then (an idle chain killed
#   on 11-29 20:42Z removed the G2 server it did not own)
fin() { [ $OWN = 1 ] && docker rm -f hf-drt hf-gate-tooleval hf-gate-exec >/dev/null 2>&1; touch $H/results/2026-11-17-dualrt/gg1.stop $H/results/2026-11-17-dualrt/gg2.stop
  for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids
  [ -x $GD/gate_calib.py ] || [ -f $GD/gate_calib.py ] && python3 $GD/gate_calib.py $FO >> $FO/calib.log 2>&1
  n=$(ls $FO/runs/gv1_*_pertoken.npz 2>/dev/null | wc -l)
  if [ "$n" -ge 19 ]; then echo "$(t) GATE1_ALL_DONE (v2 + 32K block: $n / 19 passes scored; Spark freed)" >> $L; else echo "$(t) v2 chain ended INCOMPLETE ($n / 19 gv1 passes scored); no DONE marker" >> $L; fi; }
trap fin EXIT; trap "exit 143" TERM INT HUP
busy() {
  docker ps -q --filter name=^hf-drt$ | grep -q . && { echo hf-drt; return 0; }
  docker ps --format '{{.Names}}' | grep -v '^perfproj-dl$' | grep -q '^perfproj' && { echo "perfproj: $(docker ps --format '{{.Names}}' | grep '^perfproj' | tr '\n' ' ')"; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do
      ps -o args= -p $p 2>/dev/null | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" && continue
      docker ps -q --filter name=^jupyter$ | grep -q . && [ "$(docker top jupyter -eo pid 2>/dev/null | grep -cx " *$p")" -gt 0 ] && continue
      echo "$p:$m"; done)
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  heavy=""
  while read n cpu mem; do [ -z "$n" ] && continue; c=${cpu%\%}; case "$mem" in *GiB) mg=${mem%GiB};; *) mg=0;; esac
    [ "$n" = perfproj-dl ] && continue   # 2026-11-29: download-only job, owner OK to run alongside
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
for i in $(seq 2880); do grep -q "REF_V2_COMPLETE" $L && [ -s $H/data/gate/v2long.tokens.json ] && break; sleep 30; done
grep -q "REF_V2_COMPLETE" $L || { echo "$(t) v2 chain: REF_V2_COMPLETE not seen after 24 h, giving up" >> $L; exit 1; }
waitfree 21600 || { echo "$(t) Spark not free after 6 h before gv1" >> $L; exit 1; }
esok || { echo "$(t) es ports closed before gv1; stopping" >> $L; exit 1; }
fwait() {  # 2026-11-29: wait (poll, log every 30 min) while any container other than jupyter / perfproj-dl / our own is up
  local i=0 o
  while o=$(docker ps --format '{{.Names}}' | grep -vxE 'jupyter|perfproj-dl|hf-drt|hf-gate-tooleval|hf-gate-exec') && [ -n "$o" ]; do
    [ $((i % 60)) = 0 ] && echo "$(date -u +%H:%M:%SZ) waiting for foreign container(s): $(echo $o | tr '\n' ' ')" >> $L; i=$((i + 1)); sleep 30; done; }
fwait
R="4 0 0 1 1 0 0 0"; K3="3 0 0 1 1 0 0 0"; K8="8 0 0 1 1 0 0 0"; TC="tcov none"
V=("e_ref|$R|$TC|0 1 3 0|0|1|none|ext" "l_ref|$R|$TC|0 1 3 0|0|1|none|long32" "l_ref2|$R|$TC|0 1 3 0|0|1|none|long32"
   "e_L32|$K3|$TC|0 1 3 0|2|1|none|ext" "l_L32|$K3|$TC|0 1 3 0|2|1|none|long32" "e_L46|$R|$TC|0 1 3 0|2|1|none|ext" "l_L46|$R|$TC|0 1 3 0|2|1|none|long32"
   "e_k8|$K8|$TC|0 1 3 0|0|1|none|ext" "l_k8|$K8|$TC|0 1 3 0|0|1|none|long32")
for f in "pos 1" "pos 16" "pos 256" "mask 1" "mask 4" "mask 64" "kv 0.05" "kv 0.2" "kv 1.0"; do V+=("lf_${f/ /_}|$R|$TC|0 1 3 0|0|1|$f|long32"); done
V+=("l_ref3|$R|$TC|0 1 3 0|0|1|none|long32")
echo "$(t) v2 boot gv1: ${#V[@]} entries (docker: $(docker ps --format {{.Names}} | tr n  ))" >> $L
guard; MML=32832 TAG=gv1 timeout -k 60 16h bash $GD/run_gate_quality.sh "${V[@]}" > $FO/gv1_run.log 2>&1; unguard
echo "$(t) gv1: $(grep -h "DONE gv1\|FAILED" $FO/gv1_run.log | tr "\n" " ") | jsons $(ls $FO/runs/gv1_*.json 2>/dev/null | grep -vc stats)" >> $L
