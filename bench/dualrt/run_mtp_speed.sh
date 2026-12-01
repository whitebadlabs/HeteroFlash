#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 mtp speed boot (boot_mtp.sh = gpuopt dg1/trs config + hook_mtp) + warm-up + interleaved rounds (copy of run_go_speed.sh).
#   run_go_speed.sh TAG "name|opt request|gates" ...      (first point is also the warm-up)
# env: GO (HF_SPLIT_GO), OPT (boot opt, commas), RW (HF_SPLIT_RW), ROUNDS (3), EXHAUST=1 (B12X_AUTOTUNE_EXHAUSTIVE=1 on a
# private copy of the b12x cache, so the shared cache is not changed). Each point aborts the boot if the hook's opt does not
# match the request (refused requests). Summary: results/2026-11-24-gpuopt/TAG_summary.json
TAG=$1; shift
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-mtp; OUT=$H/results/2026-11-17-dualrt; GP=$H/bench/dualrt/gpuopt_point.sh; export FO=$H/results/2026-11-25-mtp
docker ps -q | grep -q . && { echo "refusing: containers running"; exit 3; }
bash $H/bench/dualrt/memguard.sh & MG=$!
export HF_SPLIT_GO=${GO:-} HF_SPLIT_RW=${RW:-} OPT=${OPT:-1}
if [ "${EXHAUST:-0}" = 1 ]; then
  C=/data/heteroflash/cache; [ -d $C/b12x_exh ] || cp -a $C/b12x $C/b12x_exh
  export EXTRA_DOCKER2="-v $C/b12x_exh:/cache/b12x_exh -e B12X_COMPILE_CACHE_DIR=/cache/b12x_exh -e B12X_AUTOTUNE_EXHAUSTIVE=1"
fi
rm -f $OUT/$TAG.stop
bash $H/bench/dualrt/boot_mtp.sh $TAG > $FO/${TAG}_boot.log 2>&1 &
BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
stopit() { touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; kill $MG 2>/dev/null; }
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "BOOT FAILED"; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "gpuopt post-load\|stash\|nvg\|gpuopt switches\|cuda free\|MTP" > $FO/${TAG}_sites.log
cat $FO/${TAG}_sites.log
chk() {  # $1 point name, $2 opt request
  python3 -c "import json,sys;s=json.load(open('$FO/${TAG}_$1_stats1.json'));v=[int(t) for t in '$2'.split()];sys.exit(0 if s['opt'][:len(v)]==v else 1)"; }
IFS='|' read N O G <<< "$1"
echo "$(date -u +%H:%M:%SZ) warmup ($N)"; bash $GP $TAG warmup "$O" "$G"
chk warmup "$O" || { echo "OPT MISMATCH at warmup"; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "path active\|MTP\|fallback" >> $FO/${TAG}_sites.log
for r in $(seq ${ROUNDS:-3}); do for p in "$@"; do IFS='|' read N O G <<< "$p"
  echo "$(date -u +%H:%M:%SZ) round $r $N"; bash $GP $TAG ${N}_r$r "$O" "$G"
  chk ${N}_r$r "$O" || { echo "OPT MISMATCH at $N"; stopit; exit 1; }
done; done
stopit
cp $OUT/${TAG}_serve.log $FO/${TAG}_serve.log 2>/dev/null
python3 - $FO $TAG "$@" <<'PY' | tee $FO/${TAG}_summary.json
import json, sys, glob
fo, tag = sys.argv[1:3]; out = {}
for p in sys.argv[3:]:
    n = p.split("|")[0]; rs = []
    for f in sorted(glob.glob(f"{fo}/{tag}_{n}_r*_waits.json")):
        w = json.load(open(f)); rs.append((w["ms_per_cycle_incl_prefill"], w["committed_per_cycle"], w["tok_s"]))
    if rs:
        out[n] = {"opt": p.split("|")[1], "rounds": len(rs), "ms_per_cycle": [r[0] for r in rs], "committed": [r[1] for r in rs], "tok_s": [r[2] for r in rs],
                  "mean_ms": round(sum(r[0] for r in rs) / len(rs), 2), "mean_committed": round(sum(r[1] for r in rs) / len(rs), 3),
                  "mean_tok_s": round(sum(r[2] for r in rs) / len(rs), 2)}
print(json.dumps(out, indent=1))
PY
echo "$(date -u +%H:%M:%SZ) SPEED_DONE $TAG"
