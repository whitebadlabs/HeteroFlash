#!/bin/bash
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-20 tool-eval-bench (leaderboard settings, parallel 4) on config B (top-4 + union + mean stand-in, x64 table, A 0.5)
# on a max-num-seqs 1 boot (same server settings as results/2026-11-19-llmbench lb_best: requests queue at the server).
H=/data/heteroflash/repo; cd $H; C=/data/heteroflash/cache/ms; OUT=$H/results/2026-11-17-dualrt
B=/data/heteroflash/cache/llmbench/src; R=$H/results/2026-11-20-multistream/tooleval_B; mkdir -p $R; IMG=local/hf-spark-native:1
SD=/data/heteroflash/models/mixed/full_iq2xxs_nvfp4attn_sd; TAG=mst
hi() { curl -s -m 300 http://127.0.0.1:8095/v1/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","prompt":"Hello","max_tokens":4}' >/dev/null; }
while docker ps --format "{{.Names}}" | grep -q .; do sleep 10; done
echo "$(date -u +%H:%M:%SZ) boot $TAG"
tmux -L hfm new -d -s $TAG "HF_SPLIT_MEAN=/out/expert_mean_imx5_x64.npy M=$SD KDA_HC=0 HF_HOOK_DIR=hook_mean EXTRA_ARGS=\"--kv-cache-memory-bytes 8181829386\" bash $H/bench/dualrt/boot_frontier.sh $TAG > $C/$TAG.log 2>&1"
until grep -q "READY $TAG" $C/$TAG.log; do grep -q "DONE $TAG" $C/$TAG.log && { echo "$TAG died"; exit 1; }; sleep 20; done
echo "4 0 0 1 1" > $OUT/drt_drop.req; echo "0.5 -1" > $OUT/drt_ab.req; echo "1 0 0" > $OUT/drt_gates.req
for i in $(seq 60); do hi; [ -e $OUT/drt_drop.req ] || [ -e $OUT/drt_ab.req ] || [ -e $OUT/drt_gates.req ] || break; done
echo "$(date -u +%H:%M:%SZ) $TAG ready (drop [4 0 0 1 1] ab [0.5 -1]); tool-eval"
touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $R/stats0.json
timeout 9000 docker run --rm --network host -v $B:/b:ro -v $R:/r -w /r -e LLM_BENCH_NO_UPDATE_CHECK=1 --entrypoint bash $IMG -c \
  "pip install -q httpx rich psutil >/dev/null 2>&1; python3 /b/llm_decode_bench.py --host 127.0.0.1 --port 8095 --model GLM-5.3-Flash \
   --tool-eval --display-mode plain" > $R/tooleval.log 2>&1
echo "$(date -u +%H:%M:%SZ) tool-eval exit $?"
touch $OUT/${TAG}_stats.json.req; sleep 3; cp $OUT/${TAG}_stats.json $R/stats1.json
touch $OUT/$TAG.stop; until grep -q "DONE $TAG" $C/$TAG.log; do sleep 10; done
cp $OUT/${TAG}_serve.log $R/serve.log 2>/dev/null; cp $C/$TAG.log $R/boot.log
echo "$(date -u +%H:%M:%SZ) TOOLEVAL_DONE"
