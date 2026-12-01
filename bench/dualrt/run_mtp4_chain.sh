#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-25 mtp4 chain (unattended, ends by itself): MTP draft length A/B on the gpuopt final config
# (GO=kvb,nvg, boot opt 1,1,3,0, point "1 1 3 0", gates "1 0 0", RW kvb=2,eh=4,nvq=2,nvo=4; top-4 + union + x64 mean, A 0.5, NRES 112).
#   m3a  MTP_N=3 hook_gpuopt (reference)     m4  MTP_N=4 hook_mtp4 (rgemv/lm_head T=5 one pass, decode stats T<=5, T histogram)
#   m2   MTP_N=2 hook_gpuopt (sanity)        m3b MTP_N=3 hook_gpuopt again, only if m4 lands within +1..+5% of m3a (marginal)
# Each boot: warm-up + 5 rounds of the go2g prompts (essay, chat, hermes). Log chain.log; ends with MTP4_ALL_DONE (also on error).
H=/data/heteroflash/repo; FO=$H/results/2026-11-25-mtp4; D=$H/bench/dualrt; L=$FO/chain.log
t() { date -u +%H:%M:%SZ; }
fin() { docker rm -f hf-drt >/dev/null 2>&1; echo "$(t) MTP4_ALL_DONE (Spark freed: hf-drt removed)" >> $L; }
trap fin EXIT
echo "$(t) chain start" >> $L
waitfree() {
  for i in $(seq 1080); do docker ps -q | grep -q . || return 0; [ $((i % 60)) = 1 ] && echo "$(t) waiting for containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> $L; sleep 10; done
  echo "$(t) Spark not free after 3 h, giving up" >> $L; return 1; }
P="fin|1 1 3 0|1 0 0"
boot() {  # TAG HOOKDIR MTP_N THIST
  waitfree || exit 1
  echo "$(t) boot $1 (HOOKDIR=$2 MTP_N=$3)" >> $L
  HOOKDIR=$2 MTP_N=$3 THIST=$4 GO=kvb,nvg OPT=1,1,3,0 RW="kvb=2,eh=4,nvq=2,nvo=4" ROUNDS=5 bash $D/run_mtp4_speed.sh $1 "$P" > $FO/$1_run.log 2>&1
  echo "$(t) $1 exit $? : $(grep -h 'SPEED_DONE\|FAILED\|MISMATCH\|refusing' $FO/$1_run.log | tr '\n' ' ')" >> $L
  python3 $D/mtp4_agg.py m3a:fin m4:fin m2:fin m3b:fin 2>&1 | grep "^$1:" >> $L
}
boot m3a hook_gpuopt 3 0
boot m4 hook_mtp4 4 1
boot m2 hook_gpuopt 2 0
M=$(python3 - <<'PY'
import json
a = json.load(open("/data/heteroflash/repo/results/2026-11-25-mtp4/mtp4_agg.json"))
try:
    r = a["m4:fin"]["tok_s_robust_median"] / a["m3a:fin"]["tok_s_robust_median"] - 1
    print("1" if 0.01 <= r <= 0.05 else "0")
except Exception:
    print("0")
PY
)
[ "$M" = 1 ] && { echo "$(t) m4 marginal vs m3a: second reference boot m3b" >> $L; boot m3b hook_gpuopt 3 0; }
python3 $D/mtp4_agg.py m3a:fin m4:fin m2:fin m3b:fin >> $L 2>&1
