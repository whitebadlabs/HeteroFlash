#!/bin/bash
# boot gp1 under nsys, run run_gp1.sh once READY, then stop the boot (Spark left free).
G=/data/heteroflash/repo/results/2026-11-24-gprof; OUT=/data/heteroflash/repo/results/2026-11-17-dualrt
[ -z "$(docker ps -q)" ] || { echo "Spark busy"; exit 3; }
bash $G/boot_gprof.sh gp1 > $G/gp1_boot.log 2>&1 &
for i in $(seq 360); do sleep 10; grep -q "READY gp1" $G/gp1_boot.log && break; grep -q "NOT HEALTHY\|refusing" $G/gp1_boot.log && break
  docker ps -q --filter name=^hf-drt$ | grep -q . || { sleep 20; docker ps -q --filter name=^hf-drt$ | grep -q . || break; }; done
if grep -q "READY gp1" $G/gp1_boot.log; then bash $G/run_gp1.sh > $G/gp1_run.log 2>&1; fi
touch $OUT/gp1.stop; wait; cp $OUT/gp1_serve.log $G/ 2>/dev/null; echo "$(date -u +%H:%M:%SZ) CHAIN_DONE" >> $G/gp1_run.log
