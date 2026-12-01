#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 expert budget chain (unattended; tmux -L hbu). Log results/2026-11-26-budget/chain.log, ends "BUDGET_ALL_DONE".
# 1 wait: toolval TV_ALL_DONE + no hf-drt + no heavy GPU app (whisper :9300 ignored)
# 2 unit test test_budget.py   3 subset quality boot bq1: ref + band sweep (K3 / K5 per band) -> alloc -> phase 2 (a/am/b at 3 budgets + L2)
# 4 speed boot bs1 (budget_decide speed; warm-up + 5 interleaved rounds)   5 full 41-chunk boot bqf (budget_decide full), verdict
H=/data/heteroflash/repo; FO=$H/results/2026-11-26-budget; D=$H/bench/dualrt; L=$FO/chain.log; C=/data/heteroflash/cache
TL=$H/results/2026-11-26-toolval/chain.log
mkdir -p $FO
t() { date -u +%H:%M:%SZ; }
fin() { docker rm -f hf-drt hf-budget-test hf-budget-alloc >/dev/null 2>&1
  for p in $(cat $FO/.memguard_pids 2>/dev/null); do kill $p 2>/dev/null; done; rm -f $FO/.memguard_pids
  echo "$(t) BUDGET_ALL_DONE (Spark freed: hf-drt removed)" >> $L; }
echo "$(t) budget chain start (waiting for TV_ALL_DONE)" >> $L
for i in $(seq 4320); do grep -q TV_ALL_DONE $TL 2>/dev/null && break; sleep 10; done
grep -q TV_ALL_DONE $TL || { echo "$(t) toolval chain never finished (12 h), giving up" >> $L; echo "$(t) BUDGET_ALL_DONE (nothing run)" >> $L; exit 1; }
busy() {
  docker ps -q --filter name=^hf-drt$ | grep -q . && { echo hf-drt; return 0; }
  g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=", " read p m; do ps -o args= -p $p | grep -q "uvicorn server:app --host 0.0.0.0 --port 9300" || { [ "${m:-0}" -gt 4096 ] 2>/dev/null && echo "$p:$m"; }; done)
  [ -n "$g" ] && { echo "gpu-apps $g"; return 0; }
  return 1; }
for i in $(seq 1080); do b=$(busy) || break; [ $((i % 60)) = 1 ] && echo "$(t) waiting: $b" >> $L; sleep 10; done
busy >/dev/null && { echo "$(t) Spark not free after 3 h, giving up" >> $L; echo "$(t) BUDGET_ALL_DONE (nothing run)" >> $L; exit 1; }
trap fin EXIT; trap "exit 143" TERM INT HUP
echo "$(t) Spark free ($(docker ps --format '{{.Names}}' | tr '\n' ' ')); unit test" >> $L
timeout -k 30 1800 docker run --rm --name hf-budget-test --gpus all --ipc=host -e TORCH_EXTENSIONS_DIR=/ext -v $C/hf_ext:/ext -v $D:/drt:ro \
  -v $H/results/2026-11-17-dualrt/xcap_imx5:/xcap:ro --entrypoint python3 local/hf-spark-native:1 /drt/test_budget.py /drt/hook_budget /drt/hook_late /xcap > $FO/test_budget.out 2>&1
tail -1 $FO/test_budget.out >> $L
grep -q '"all_ok": true' $FO/test_budget.out || { echo "$(t) UNIT TEST FAILED (see test_budget.out); stopping" >> $L; exit 1; }
# ---- 3 subset quality boot bq1
cat > $FO/bands.json <<'JS'
{"B1": [3], "B2": [4, 5, 6, 7, 8], "B3": [9, 10, 11, 12, 13, 14, 15, 16], "B4": [17, 18, 19, 20, 21, 22, 23, 24], "B5": [25, 26, 27, 28, 29, 30, 31, 32, 33], "B6": [34, 35, 36, 37, 38, 39, 40, 41], "B7": [42, 43, 44]}
JS
mapfile -t Q < <(python3 - $FO/bands.json <<'PY'
import json, sys
B = json.load(open(sys.argv[1]))
print("ref|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|0|none")
for b, Ls in B.items():
    for k in (3, 5):
        per = {str(L): (k if L in Ls else 4) for L in range(3, 45)}
        print(f"{b}_k{k}|json {json.dumps(per, separators=(',', ':'))} 0 0 1 1 0 0 0|tcov none|0 1 3 0|0|none")
PY
)
echo "$(t) quality boot bq1: ${#Q[@]} phase-1 passes + phase 2" >> $L
for i in $(seq 60); do docker ps -q --filter name=^hf-drt$ | grep -q . || break; sleep 10; done
bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
PHASE2=1 BANDS=$FO/bands.json LATE2="a35 am35 b35" TAG=bq1 GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 5h bash $D/run_budget_quality.sh "${Q[@]}" > $FO/bq1_run.log 2>&1
kill $MG 2>/dev/null
echo "$(t) bq1: $(grep -h "DONE bq1\|FAILED\|phase 2 entries" $FO/bq1_run.log | tr "\n" " ")" >> $L
python3 $D/budget_cal.py table $FO bq1 > $FO/bq1_table.md 2>&1; cat $FO/bq1_table.md >> $L
grep -q "DONE bq1" $FO/bq1_run.log || exit 1
# ---- 4 speed boot bs1
mapfile -t S < <(python3 $D/budget_decide.py speed $FO bq1 2>> $FO/decide.err)
echo "$(t) speed boot bs1: $(for s in "${S[@]}"; do echo -n "${s%%|*} "; done)" >> $L
for i in $(seq 60); do docker ps -q --filter name=^hf-drt$ | grep -q . || break; sleep 10; done
ROUNDS=${ROUNDS:-5} timeout -k 60 4h bash $D/run_budget_speed.sh bs1 "${S[@]}" > $FO/bs1_run.log 2>&1
echo "$(t) bs1: $(grep -h "SPEED_DONE\|FAILED\|NOT LIVE\|refusing" $FO/bs1_run.log | tr "\n" " ")" >> $L
cat $FO/bs1_table.md >> $L 2>/dev/null
grep -q "SPEED_DONE bs1" $FO/bs1_run.log || exit 1
# ---- 5 full 41-chunk boot bqf
mapfile -t F < <(python3 $D/budget_decide.py full $FO bq1 bs1 2>> $FO/decide.err)
if [ ${#F[@]} -gt 1 ]; then
  echo "$(t) full boot bqf: $(for s in "${F[@]}"; do echo -n "${s%%|*} "; done)" >> $L
  for i in $(seq 60); do docker ps -q --filter name=^hf-drt$ | grep -q . || break; sleep 10; done
  bash $D/memguard.sh & MG=$!; echo $MG >> $FO/.memguard_pids
  FULL=1 TAG=bqf GO=kvb,eh,nvg OPT0="0,1,3,0" RW="kvb=2,eh=4,nvq=2,nvo=4" timeout -k 60 3h bash $D/run_budget_quality.sh "${F[@]}" > $FO/bqf_run.log 2>&1
  kill $MG 2>/dev/null
  echo "$(t) bqf: $(grep -h "DONE bqf\|FAILED" $FO/bqf_run.log | tr "\n" " ")" >> $L
  python3 $D/budget_cal.py table $FO bqf > $FO/bqf_table.md 2>&1; cat $FO/bqf_table.md >> $L
  python3 $D/budget_decide.py verdict $FO bq1 bs1 bqf > $FO/verdict.json 2>> $FO/decide.err; cat $FO/verdict.json >> $L
else
  echo "$(t) no full eval: no candidate passed the subset-estimated go bar ($FO/bs1_decide_full.json)" >> $L
fi
{ echo; echo "## Chain results $(t) (appended by run_budget_chain.sh)"; echo "### Unit test"; tail -1 $FO/test_budget.out
  echo "### Subset quality bq1 (7 chunks, agree; exec picks/token = executed (core + union) picks per token, mean over layers 3-44)"; cat $FO/bq1_table.md
  echo "### Allocation (alloc_bq1/alloc.json summary)"; python3 -c "
import json; r = json.load(open('$FO/alloc_bq1/alloc.json'))
print('targets (live exec picks/token):', {k: round(v, 3) for k, v in r['targets_live_exec'].items()}, '| sim->live', round(r['sim_to_live'], 3))
for b, m in r['bands'].items(): print(f\"- {b} layers {m['layers'][0]}-{m['layers'][-1]}: dKL K3 {m['d3']:+.4f} (exec {m['ex3']:+.3f}), K5 {m['d5']:+.4f} (exec {m['ex5']:+.3f}), alpha {m['alpha']:.4f}, beta {m['beta']:.2f}\")
for s in ('a', 'a_model', 'b'):
    for t, v in r[s].items(): print(f'- {s}{t}: pred KL {v[\"pred_kl\"]:.4f}, pred exec {v[\"pred_exec\"]:.3f}, U {v.get(\"U\", 0):.2f}', v.get('band_k', ''), v.get('kx_hist', ''))
" 2>&1
  echo "### Speed bs1"; cat $FO/bs1_table.md 2>/dev/null; echo "### Full-eval selection"; cat $FO/bs1_decide_full.json 2>/dev/null
  echo "### Full quality bqf"; cat $FO/bqf_table.md 2>/dev/null || echo "(not run)"; echo "### Verdict"; cat $FO/verdict.json 2>/dev/null; } >> $FO/PROGRESS.md
