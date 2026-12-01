d = "/data/heteroflash/repo/bench/dualrt/"
s = open(d + "run_lane_chain.sh").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
rep('''fin() { docker rm -f hf-drt hf-lane-test >/dev/null 2>&1''', '''report() {   # decision + PROGRESS.md section, once, on any exit after the speed boot produced a table
  [ -s $FO/ln1_table.json ] || return 0; [ -e $FO/.reported ] && return 0; touch $FO/.reported
  python3 $D/lane_decide.py final $FO ln1 lnq lnf > $FO/lane_decision.md 2>> $FO/lane_decide.err || echo "(lane_decide.py final failed: $(tail -1 $FO/lane_decide.err))" >> $FO/lane_decision.md
  cat $FO/lane_decision.md >> $L
  { echo; echo "## Chain results $(t) (appended by run_lane_chain.sh)"; echo "### In-situ v6 check"; echo '```'; cat $FO/insitu.out; echo '```'
    echo "### Speed ln1 (same boot, warm-up + 5 interleaved rounds; *s = lane off = hook_late single-lane order; late server ms = compute time, v6 lane and v5-style main lane alike)"; cat $FO/ln1_table.md 2>/dev/null
    echo "### Subset quality lnq (7 chunks; paired KL vs L46s)"; cat $FO/lnq_table.md 2>/dev/null || echo "(not run)"
    echo "### Full quality lnf"; cat $FO/lnf_table.md 2>/dev/null || echo "(not run)"
    cat $FO/lane_decision.md 2>/dev/null; } >> $FO/PROGRESS.md; }
fin() { report; docker rm -f hf-drt hf-lane-test >/dev/null 2>&1''')
rep('''export FO; mkdir -p $FO; rm -f $FO/spark_done $FO/insitu_ok''', '''export FO; mkdir -p $FO; rm -f $FO/spark_done $FO/insitu_ok $FO/.reported''')
rep('''waitfree 36000 || { echo "$(t) Spark not free after 10 h, giving up" >> $L; exit 1; }''', '''waitfree 21600 || { echo "$(t) Spark not free after 6 h, giving up" >> $L; exit 1; }''')
rep('''F=$(python3 $D/lane_decide.py full $FO ln1 lnq 2>> $FO/lane_decide.err)
if [ -n "$F" ]; then''', '''F=$(python3 $D/lane_decide.py full $FO ln1 lnq 2>> $FO/lane_decide.err) || echo "$(t) lane_decide.py full FAILED: $(tail -1 $FO/lane_decide.err)" >> $L
if [ -n "$F" ]; then''')
a = s.index('python3 $D/lane_decide.py final $FO ln1 lnq lnf > $FO/lane_decision.md 2>> $FO/lane_decide.err\ncat $FO/lane_decision.md >> $L\n{ echo; echo "## Chain results')
s = s[:a] + "report\n"
open(d + "run_lane_chain.sh", "w").write(s)
# per-point container log in run_lane_speed.sh
p = d + "run_lane_speed.sh"; s = open(p).read()
a = '''pt() { IFS='|' read N DR LD AB TI LN <<< "$2"; echo "$(date -u +%H:%M:%SZ) $1 $N"; '''
assert s.count(a) == 1
s = s.replace(a, '''pt() { IFS='|' read N DR LD AB TI LN <<< "$2"; echo "$(date -u +%H:%M:%SZ) $1 $N (docker: $(docker ps --format '{{.Names}}' | tr '\\n' ' '))"; ''')
open(p, "w").write(s)
# decision: direct lane effects
p = d + "lane_decide.py"; s = open(p).read()
a = '''    out = {"speed_med_tok_s": med,'''
assert s.count(a) == 1
s = s.replace(a, '''    direct = {k: round(med[a_] / med[b_], 4) for k, a_, b_ in (("L32/L32s", "L32", "L32s"), ("L46/L46s", "L46", "L46s"), ("ref/refs", "ref", "refs"))
              if med.get(a_) and med.get(b_)}
    out = {"lane_effect_same_boot": direct, "speed_med_tok_s": med,''')
a = '''    print(f"- rule (a): L46 lane'''
assert s.count(a) == 1
s = s.replace(a, '''    print(f"- direct lane effect (lane on / off, same boot): {direct}")
    print(f"- rule (a): L46 lane''')
open(p, "w").write(s)
print("ok")
