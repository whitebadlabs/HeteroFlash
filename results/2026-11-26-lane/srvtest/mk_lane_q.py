d = "/data/heteroflash/repo/bench/dualrt/"
s = open(d + "run_late_quality.sh").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
rep("# 2026-11-25 hook_late quality passes", "# 2026-11-26 hook_lane quality passes (run_late_quality.sh + 6th field LANE -> drt_defer.req \"none LD LANE\"; hook_lane, HF_SPLIT_LANE_PORT;\n# serve_lane.sh with FOREIGN_OK). Was: 2026-11-25 hook_late quality passes")
rep("FO=${FO:-$H/results/2026-11-25-late}", "FO=${FO:-$H/results/2026-11-26-lane}")
rep("HF_HOOK_DIR=hook_late HF_SPLIT_LATE=1", "HF_HOOK_DIR=hook_lane HF_SPLIT_LANE_PORT=${LANE_PORT:-47202} HF_SPLIT_LANE=1 HF_SPLIT_LATE=1")
rep("bash $H/bench/dualrt/serve.sh $TAG agree", "bash $H/bench/dualrt/serve_lane.sh $TAG agree")
rep('IFS="|" read NAME DROP COV OPTV LD <<< "$P"', 'IFS="|" read NAME DROP COV OPTV LD LN <<< "$P"')
rep('echo "none ${LD:-0}" > $OUT/drt_defer.req', 'echo "none ${LD:-0} ${LN:-1}" > $OUT/drt_defer.req')
rep('late depth [${LD:-0}] (', 'late depth [${LD:-0}] lane [${LN:-1}] (')
open(d + "run_lane_quality.sh", "w").write(s)
print("ok")
