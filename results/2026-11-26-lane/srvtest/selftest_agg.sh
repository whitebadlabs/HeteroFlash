#!/bin/bash
# dry run of lane_agg.py / lane_decide.py on renamed 11-25 files (scratch dir; numbers meaningless)
H=/data/heteroflash/repo; S=$H/results/2026-11-25-late; X=$H/results/2026-11-26-lane/scratch_selftest; D=$H/bench/dualrt
mkdir -p $X
cp_pt() { for r in 1 2; do for f in stats0.json stats1.json client.jsonl waits.json; do cp $S/lt1_$2_r$(( r + ${3:-0} ))_$f $X/ln1_$1_r${r}_$f; done
  python3 - $X/ln1_$1_r${r} $4 <<'PY'
import json, sys
p, ln = sys.argv[1], int(sys.argv[2])
a = json.load(open(p + "_stats0.json")); b = json.load(open(p + "_stats1.json"))
a["lane_conn_on_req_us"] = [1, ln, 100, 50000]; b["lane_conn_on_req_us"] = [1, ln, 100 + (4000 if ln else 0), 50000 + (2000000 if ln else 0)]
json.dump(a, open(p + "_stats0.json", "w")); json.dump(b, open(p + "_stats1.json", "w"))
PY
  python3 $D/lane_agg.py point $X/ln1_$1_r$r > /dev/null || echo "point failed $1 r$r"; done; }
cp_pt ref ref 0 1; cp_pt refs ref 2 0; cp_pt L46 L46 0 1; cp_pt L46s L46 2 0; cp_pt L36 L36 0 1; cp_pt L48 L48 0 1; cp_pt L32 L32 5 1; cp_pt L32s L32 5 0
python3 $D/lane_agg.py table $X ln1 ref refs L32s L32 L46s L46 L36 L48
for n in ref L46; do for f in vs_q8_bal.json stats0.json stats1.json; do cp $S/q_lq1_${n}_$f $X/q_lnq_${n}_$f; done; done
for f in vs_q8_bal.json stats0.json stats1.json; do cp $S/q_lq1_L46_$f $X/q_lnq_L46s_$f; cp $S/q_lq1_L31_$f $X/q_lnq_L36_$f; cp $S/q_lq1_L32_$f $X/q_lnq_L48_$f; cp $S/q_lqf_L32_$f $X/q_lnf_L36_$f; done
echo "full line: [$(python3 $D/lane_decide.py full $X ln1 lnq 2>/dev/null)] rc $?"
touch $X/insitu_ok
python3 $D/lane_decide.py final $X ln1 lnq lnf; echo "final rc $?"
python3 $D/late_qtable.py $X lnq | head -4
