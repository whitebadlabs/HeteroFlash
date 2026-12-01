#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 lane work: restart the tmux -L hfrt session "es" (expert server) as v5 or v6. Same cwd and env as the saved v5 launch
# (v5_launch_cmd.txt). v5 = the exact saved command with "tee -a" (appends to es_d2.log); v6 = same + HF_LATE_PORT=47202
# (late lane), appending to es_d3.log. Refuses while a client is connected to 47201/47202 (es in use) unless FORCE=1.
#   es_swap.sh v5|v6|status
set -u
W=/data/ws/lane; CWD=/data/ws/runtime-v1; DR=/data/ws/dualrt
ENVS="HF_DENSE_PACK=$DR/dense_lmh_kda32.pack HF_BIND=$WS_IP OMP_NUM_THREADS=32 OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=active"
ARGS="serve 47201 /data/models/gguf/GLM-5.3-Flash-Q8attn-G0_q4kimexp.gguf q4k_experts.idx"
t() { date -u +%H:%M:%SZ; }
status() {
  local p; p=$(ss -Hltnp "( sport = :47201 )" | grep -o "pid=[0-9]*" | head -1 | cut -d= -f2)
  echo "$(t) es: $(tmux -L hfrt ls 2>&1 | tr '\n' ' ') | pid ${p:-none} bin $( [ -n "$p" ] && readlink /proc/$p/exe) | ports: $(ss -Hltn "( sport = :47201 or sport = :47202 )" | awk '{print $4}' | tr '\n' ' ') | $(grep ^Cached /proc/meminfo | tr -s ' ')"
}
case $1 in
  status) status; exit 0;;
  v5) BIN=$DR/expert_server_gguf_v5; LOG=$DR/es_d2.log; CMD="$ENVS $BIN $ARGS 2>&1 | tee -a $LOG"; NEED="listening on 47201";;
  v6) BIN=$DR/expert_server_gguf_v6; LOG=$DR/es_d3.log; CMD="HF_LATE_PORT=47202 $ENVS $BIN $ARGS 2>&1 | tee -a $LOG"; NEED="late lane listening on 47202";;
  *) echo "usage: es_swap.sh v5|v6|status"; exit 2;;
esac
if [ "${FORCE:-0}" != 1 ] && ss -Htn state established "( sport = :47201 or sport = :47202 )" | grep -q .; then
  echo "$(t) refusing: es has a live client:"; ss -Htn state established "( sport = :47201 or sport = :47202 )"; exit 3; fi
echo "$(t) swap to $1 (before: $(status))" >> $W/es_swap.log
tmux -L hfrt kill-session -t es 2>/dev/null
for i in $(seq 60); do ss -Hltn "( sport = :47201 or sport = :47202 )" | grep -q . || break; sleep 1; done
if ss -Hltn "( sport = :47201 or sport = :47202 )" | grep -q .; then
  p=$(ss -Hltnp "( sport = :47201 or sport = :47202 )" | grep -o 'expert_server_g",pid=[0-9]*' | head -1 | grep -o "[0-9]*$")
  [ -n "$p" ] && kill $p; sleep 3; fi
touch $LOG; n0=$(wc -l < $LOG)
tmux -L hfrt new-session -d -s es -c $CWD "$CMD"
ok=0; for i in $(seq 120); do tail -n +$((n0 + 1)) $LOG | grep -q "$NEED" && tail -n +$((n0 + 1)) $LOG | grep -q "listening on 47201" && { ok=1; break; }; sleep 1; done
echo "$(t) $1 start ok=$ok: $(status)" | tee -a $W/es_swap.log
tail -n +$((n0 + 1)) $LOG | head -8
[ $ok = 1 ] || exit 1
