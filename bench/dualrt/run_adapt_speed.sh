#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 adapt speed boot (copy of run_mtp4_speed.sh): boot_adapt.sh + warm-up + interleaved rounds of points "name|opt|gates|pre" (pre: see adapt_point.sh); results in
# results/2026-11-25-adapt.   run_mtp4_speed.sh TAG "name|opt request|gates" ...      (first point is also the warm-up)
# env: GO, OPT (boot opt), RW, ROUNDS (5), HOOKDIR, MTP_N, THIST=1 (hook_mtp4 only: after the warm-up require that the split-path
# windows of size >= 2 are mostly T = MTP_N + 1, i.e. the verify window replays unpadded; else abort the boot).
TAG=$1; shift
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-adapt; OUT=$H/results/2026-11-17-dualrt; GP=$H/bench/dualrt/adapt_point.sh
export FO MTP_N=${MTP_N:-3}
docker ps -q | grep -q . && { echo "refusing: containers running"; exit 3; }
bash $H/bench/dualrt/memguard.sh & MG=$!
export HF_SPLIT_GO=${GO:-} HF_SPLIT_RW=${RW:-} OPT=${OPT:-1}
rm -f $OUT/$TAG.stop
bash $H/bench/dualrt/boot_adapt.sh $TAG > $FO/${TAG}_boot.log 2>&1 &
BP=$!
for i in $(seq 1080); do grep -q "READY $TAG" $FO/${TAG}_boot.log && break; kill -0 $BP 2>/dev/null || break; sleep 5; done
stopit() { touch $OUT/$TAG.stop; wait $BP; docker rm -f hf-drt >/dev/null 2>&1; kill $MG 2>/dev/null; cp $OUT/${TAG}_serve.log $FO/${TAG}_serve.log 2>/dev/null; }
grep -q "READY $TAG" $FO/${TAG}_boot.log || { echo "BOOT FAILED"; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "gpuopt post-load\|stash\|nvg\|gpuopt switches\|cuda free\|cudagraph_capture_sizes\|num_spec_tokens" | cut -c1-400 > $FO/${TAG}_sites.log
docker logs hf-drt 2>&1 | grep -o "'cudagraph_capture_sizes': \[[0-9, ]*\]\|num_spec_tokens=[0-9]*" | sort -u >> $FO/${TAG}_sites.log
cat $FO/${TAG}_sites.log
chk() {  # $1 point name, $2 opt request
  python3 -c "import json,sys;s=json.load(open('$FO/${TAG}_$1_stats1.json'));v=[int(t) for t in '$2'.split()];sys.exit(0 if s['opt'][:len(v)]==v else 1)"; }
IFS='|' read N O G P <<< "$1"
echo "$(date -u +%H:%M:%SZ) warmup ($N)"; bash $GP $TAG warmup "$O" "$G" "$P"
chk warmup "$O" || { echo "OPT MISMATCH at warmup"; stopit; exit 1; }
docker logs hf-drt 2>&1 | grep -h "path active\|fallback" >> $FO/${TAG}_sites.log
if [ "${THIST:-0}" = 1 ]; then
  python3 - $FO/${TAG}_warmup_stats0.json $FO/${TAG}_warmup_stats1.json $MTP_N > $FO/${TAG}_thist_warmup.json <<'PY'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3]); n = int(sys.argv[3]) + 1
s = [y - x for x, y in zip(a["t_hist_split"], b["t_hist_split"])]; c = [y - x for x, y in zip(a["t_hist_chunk"], b["t_hist_chunk"])]
big = sum(s[2:]); share = s[n] / max(big, 1)
print(json.dumps({"split_by_T": s, "chunk_by_T": c, "verify_T": n, "share_of_T>=2_at_verify_T": round(share, 4), "ok": share >= 0.9}))
PY
  cat $FO/${TAG}_thist_warmup.json
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$FO/${TAG}_thist_warmup.json'))['ok'] else 1)" || { echo "THIST CHECK FAILED (verify windows not T=$((MTP_N+1)))"; stopit; exit 1; }
fi
for r in $(seq ${ROUNDS:-5}); do for p in "$@"; do IFS='|' read N O G P <<< "$p"
  echo "$(date -u +%H:%M:%SZ) round $r $N"; bash $GP $TAG ${N}_r$r "$O" "$G" "$P"
  chk ${N}_r$r "$O" || { echo "OPT MISMATCH at $N"; stopit; exit 1; }
done; done
stopit
echo "$(date -u +%H:%M:%SZ) SPEED_DONE $TAG"
