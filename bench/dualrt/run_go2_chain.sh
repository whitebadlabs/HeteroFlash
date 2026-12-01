#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 gpuopt go2 unattended chain (after gq1): speed boots go2a (kvb/eh formats, nvg off), go2b (nvg on), KL boot gq2
# (nvg, 7 chunks), speed boot go2c (b12x exhaustive autotune, no rgemv sites), go2_decide.py (go rule per item), final speed
# boot go2f (3 rounds) and full 41-chunk KL boot gqf (ref vs final). Ends with GO2_ALL_DONE in chain_final.log; Spark freed.
H=/data/heteroflash/repo; FO=$H/results/2026-11-24-gpuopt; D=$H/bench/dualrt; L=$FO/chain_final.log
log() { echo "$(date -u +%H:%M:%SZ) $*" >> $L; }
fin() { docker rm -f hf-drt >/dev/null 2>&1; log "GO2_ALL_DONE"; exit 0; }
log "chain start"
for i in $(seq 720); do grep -q GQ1_DONE $FO/gq1.log 2>/dev/null && break; sleep 10; done
grep -q GQ1_DONE $FO/gq1.log || { log "gq1 did not finish"; fin; }
for i in $(seq 60); do docker ps -q | grep -q . || break; sleep 10; done
RWV="kvb=2,eh=4,nvq=2,nvo=4"; G="1 0 0"
GO=kvb,eh,nvg OPT=1,0,0,3 RW=$RWV bash $D/run_go_speed.sh go2a "k0e0|1 0 0|$G" "k1e0|1 1 0|$G" "k2e0|1 2 0|$G" "k0e1|1 0 1|$G" "k0e2|1 0 2|$G" > $FO/go2a_run.log 2>&1
log "go2a: $(tail -1 $FO/go2a_run.log)"
GO=kvb,eh,nvg OPT=1,0,0,0 RW=$RWV bash $D/run_go_speed.sh go2b "k0e0|1 0 0|$G" "k1e2|1 1 2|$G" > $FO/go2b_run.log 2>&1
log "go2b: $(tail -1 $FO/go2b_run.log)"
DR="4 0 0 1 1 0 0 0"
bash $D/memguard.sh & MG=$!
TAG=gq2 GO=kvb,eh,nvg OPT0=0,3,3,3 RW=$RWV bash $D/run_gq_quality.sh "ref|$DR|tcov none|0 3 3 3" "nvg|$DR|tcov none|0 3 3 0" > $FO/gq2.log 2>&1
kill $MG 2>/dev/null; docker rm -f hf-drt >/dev/null 2>&1
log "gq2: $(tail -1 $FO/gq2.log); $(grep -h 'gpuopt post-load\|nvg rgemv path' $FO/gq2_serve.log | head -2 | tr '\n' ' ')"
GO= OPT=1 EXHAUST=1 bash $D/run_go_speed.sh go2c "tier|1|$G" > $FO/go2c_run.log 2>&1
log "go2c: $(tail -1 $FO/go2c_run.log)"
python3 $D/go2_decide.py >> $L 2>&1
eval $(python3 $D/go2_decide.py --env)
log "final: GO=$FGO OPT=$FOPT EXH=$FEXH"
GO=$FGO OPT=$FOPT EXHAUST=$FEXH RW=$RWV bash $D/run_go_speed.sh go2f "final|1 $FKVB $FEH|$G" > $FO/go2f_run.log 2>&1
log "go2f: $(tail -1 $FO/go2f_run.log)"
bash $D/memguard.sh & MG=$!
FULL=1 TAG=gqf GO=kvb,eh,nvg OPT0=0,3,3,3 RW=$RWV bash $D/run_gq_quality.sh "ref|$DR|tcov none|0 3 3 3" "final|$DR|tcov none|0 $FKVB 3 $FNVG" > $FO/gqf.log 2>&1
kill $MG 2>/dev/null
python3 - >> $L 2>&1 <<'PY'
import json
fo = "/data/heteroflash/repo/results/2026-11-24-gpuopt"
a, b = (json.load(open(f"{fo}/q_gqf_{n}_vs_q8_bal.json")) for n in ("ref", "final"))
print("full 41-chunk KL per domain (ref | final | diff | same_top ref/final)")
for k in a:
    print("| %s | %.4f | %.4f | %+.4f | %.3f / %.3f |" % (k, a[k]["kld_mean"], b[k]["kld_mean"], b[k]["kld_mean"] - a[k]["kld_mean"], a[k]["same_top"], b[k]["same_top"]))
PY
log "gqf: $(tail -1 $FO/gqf.log)"
fin
