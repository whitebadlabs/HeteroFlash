#!/bin/bash
# 2026-11-24 gprof: on the held gp1 boot (boot_gprof.sh = dg1 config under nsys launch, session hfg):
#  1. warm-up + pre reference (A 0.5) with nsys injected but idle  -> compare with dg1 76.3 ms/cycle
#  2. nsys capture of one 256-token essay decode (CUDA graphs, node trace), export sqlite
#  3. balance sweep, warm-up + 3 interleaved rounds: A in {0.6,0.5,0.4,0.3,0.2} (B -1) + fixed caps "0 5" "0 4" "0 3"
#  4. NRES 112 -> 96 at run time (drt_tier.req "q4kB 0"), A 0.5 x 2 rounds
H=/data/heteroflash/repo; FP=$H/bench/dualrt/frontier_point.sh; export FO=$H/results/2026-11-24-gprof
OUT=$H/results/2026-11-17-dualrt; GP=/data/heteroflash/cache/gprof; DROP="4 0 0 1 1 0 0 0"
t() { date -u +%H:%M:%SZ; }
pt() {  # pt NAME "A B"
  DEFER="none 0" bash $FP gp1 $1 "1 0 0" "$2" "$DROP" none essay,chat,hermes 1 | tail -1
  python3 $H/bench/dualrt/waits.py $FO/gp1_$1_stats0.json $FO/gp1_$1_stats1.json $FO/gp1_$1_client.jsonl > $FO/gp1_$1_waits.json 2>&1
  echo "$(t) $1 ab=[$2] mem used $(free -g | awk "/^Mem:/{print \$3}") GiB swap $(free -g | awk "/^Swap:/{print \$3}") GiB"
}
echo "$(t) warmup"; pt warmup "0.5 -1"
echo "$(t) pre"; pt pre_a050 "0.5 -1"
if [ "${SKIP_PROF:-0}" != 1 ]; then
  echo "$(t) profile"
  curl -s -m 60 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Hi\",\"max_tokens\":2}" >/dev/null
  docker exec hf-drt /nsys/target-linux-sbsa-armv8/nsys start --session=hfg --sample=none --cpuctxsw=none --output=/gprof/gp1_decode --force-overwrite=true
  curl -s -m 300 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" \
    -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Write a long essay about rivers.\",\"max_tokens\":257,\"ignore_eos\":true,\"temperature\":0}" > $FO/gp1_prof_completion.json
  docker exec hf-drt /nsys/target-linux-sbsa-armv8/nsys stop --session=hfg
  sleep 5; ls -la $GP
  docker exec hf-drt /nsys/target-linux-sbsa-armv8/nsys export --type sqlite -o /gprof/gp1_decode.sqlite --force-overwrite=true /gprof/gp1_decode.nsys-rep > /dev/null 2>&1
  echo "$(t) exported: $(ls -la $GP/gp1_decode.sqlite 2>&1)"
  echo "$(t) post"; pt post_a050 "0.5 -1"
fi
SET=("0.6 -1" "0.5 -1" "0.4 -1" "0.3 -1" "0.2 -1" "0 5" "0 4" "0 3")
nm() { echo "$1" | awk "{printf \"a%s_b%s\", \$1, \$2}" | tr -d . ; }
echo "$(t) sweep warm-up"; pt sw_warm "0.3 -1"
for r in 1 2 3; do
  n=${#SET[@]}; off=$(( (r - 1) * 3 ))
  for i in $(seq 0 $((n - 1))); do s=${SET[$(( (i + off) % n ))]}; pt sw_r${r}_$(nm "$s") "$s"; done
done
echo "$(t) NRES 96 (q4kB 0)"
rm -f $OUT/drt_tier.done; echo "q4kB 0" > $OUT/drt_tier.req
for i in $(seq 60); do curl -s -m 60 http://127.0.0.1:8095/v1/completions -H "Content-Type: application/json" -d "{\"model\":\"GLM-5.3-Flash\",\"prompt\":\"Hi\",\"max_tokens\":2}" >/dev/null; [ -s $OUT/drt_tier.done ] && break; sleep 2; done
echo "$(t) tier: $(cat $OUT/drt_tier.done 2>/dev/null)"
pt n96_r1_a050 "0.5 -1"; pt n96_r1_a040 "0.4 -1"; pt n96_r2_a050 "0.5 -1"
echo "$(t) GP1_DONE"
