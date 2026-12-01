#!/bin/bash
# E2E-v0: GLM-5.3-Flash (owner's BF16 -> GGUF, Q8_0 fixed weights, Q4_K routed experts) on Spark GPU + workstation CPU/RAM via
# llama.cpp RPC. Runs on the NAS (drives both machines). Stops Qwen (qfn) on the Spark for the run and restarts it afterwards.
set -u
# Machine-specific address of the workstation (git-ignored): ops/local.env with WS_IP=<workstation LAN address>
. "$(dirname "$0")/local.env"
: "${WS_IP:?set WS_IP in ops/local.env}"
F=${E2E_GGUF:-GLM-5.3-Flash-E2E-v0-Q8attn-Q4Kexp.gguf}
SP=/data/heteroflash/models/gguf/$F
LB=/data/heteroflash/work/llama.cpp/build/bin
OUT=${E2E_OUT:-/data/heteroflash/repo/results/e2e-v0-raw}
RL=${E2E_REMOTE:-2[4-9]|3[0-9]|4[0-4]}   # MoE layers whose routed experts run on the workstation CPU (regex)
REMOTE_LAYERS="blk\\.(${RL})\\.ffn_.*_exps\\.weight=RPC0[$WS_IP:50052]"
t() { date -u +%H:%M:%SZ; }
pause_bg() {   # pause CPU-heavy analysis containers on the workstation so they cannot perturb latency
  ssh workstation 'export DOCKER_HOST=unix:///run/user/1000/docker.sock; for c in $(docker ps -q); do docker inspect -f "{{.Args}}" $c | grep -q expert_quant_sensitivity && docker pause $c >/dev/null && echo "paused scan $c"; done; true'
}
unpause_bg() {
  ssh workstation 'export DOCKER_HOST=unix:///run/user/1000/docker.sock; for c in $(docker ps -q --filter status=paused); do docker unpause $c >/dev/null && echo "unpaused $c"; done; true'
}
cleanup() {
  unpause_bg
  echo "$(t) cleanup: stop llama-server + rpc-server, restart Qwen"
  ssh gpu-node 'P=$(pgrep -x llama-server); [ -n "$P" ] && kill $P; sleep 5; docker start qfn >/dev/null 2>&1; echo qfn: $(docker inspect -f "{{.State.Status}}" qfn)'
  ssh workstation 'P=$(cat /data/models/gguf/rpc-server.pid 2>/dev/null); [ -n "$P" ] && kill $P 2>/dev/null; echo rpc stopped'
}
trap cleanup EXIT
until ssh -o ConnectTimeout=10 gpu-node "test -s $SP"; do sleep 60; done
pause_bg
echo "$(t) GGUF present on Spark: $(ssh gpu-node "stat -c %s $SP") bytes"
ssh gpu-node "mkdir -p $OUT /data/heteroflash/repo/data"
ssh workstation 'cat /data/ws/prompts/m1_calib_v1.jsonl' | ssh gpu-node 'cat > /data/heteroflash/repo/data/m1_calib_v1.jsonl'
ssh workstation 'cat /data/ws/prompts/longctx_corpus.txt' | ssh gpu-node 'cat > /data/heteroflash/repo/data/longctx_corpus.txt'
echo "$(t) stop the workstation experiment vLLM server (its workers hold ~130 GB host RAM; rpc-server needs it)"
ssh workstation '/data/tools/heteroflash/ops/rootless/hf-run stop >/dev/null 2>&1; sleep 5; free -g | head -2'
echo "$(t) start rpc-server on the workstation (LAN-only bind, cache under /data/cache)"
ssh -n workstation "mkdir -p /data/ws/llama-rpc-cache; LLAMA_CACHE=/data/ws/llama-rpc-cache setsid nohup /data/tools/llama.cpp/build/bin/ggml-rpc-server -H $WS_IP -p 50052 -t 32 -c > /data/models/gguf/rpc-server.log 2>&1 < /dev/null & echo \$! > /data/models/gguf/rpc-server.pid; sleep 3; tail -3 /data/models/gguf/rpc-server.log"
echo "$(t) stop Qwen (qfn) on the Spark"
ssh gpu-node 'docker stop qfn >/dev/null && echo qfn stopped; sleep 10; free -g | head -2'
echo "$(t) start llama-server (all layers on CUDA0 via --tensor-split 0,1; routed experts of layers 24-44 -> RPC0)"
ssh -n gpu-node "cd $LB; LD_LIBRARY_PATH=$LB setsid nohup ${E2E_NSYS:+nsys launch --session-new=hfprof --trace=cuda,osrt,nvtx --cuda-memory-usage=false} ./llama-server -m $SP --rpc $WS_IP:50052 -ngl 999 --tensor-split 0,1 -ot '$REMOTE_LAYERS' -c 49152 --host 127.0.0.1 --port 8090 --jinja -t 20 --metrics --cache-reuse 256 ${LLAMA_EXTRA:-} > $OUT/llama-server.log 2>&1 < /dev/null & echo \$! > $OUT/llama-server.pid"
for i in $(seq 120); do
  sleep 30
  ssh gpu-node 'pgrep -x llama-server >/dev/null' || { echo "llama-server exited"; ssh gpu-node "tail -40 $OUT/llama-server.log"; exit 1; }
  ssh gpu-node 'curl -fs http://127.0.0.1:8090/health >/dev/null' && break
done
ssh gpu-node 'curl -fs http://127.0.0.1:8090/health' || { echo "not healthy after 60 min"; ssh gpu-node "tail -40 $OUT/llama-server.log"; exit 1; }
ssh gpu-node 'echo "Spark memory after load:"; free -g | head -2'
echo "$(t) healthy; load log:"; ssh gpu-node "grep -iE 'model size|buffer size|RPC0|CUDA0|offload' $OUT/llama-server.log | tail -12"
SPARK_USED_GB=$(ssh gpu-node "free -g | awk '/^Mem:/{print \$3}'")
echo "$(t) Spark memory in use after load: ${SPARK_USED_GB:-?} GB"
awk -v m="${SPARK_USED_GB:-0}" 'BEGIN{exit !(m>60)}' || { echo "$(t) PLACEMENT_FAIL: fixed layers not on the Spark GPU"; exit 3; }
B="cd /data/heteroflash/repo && python3 -I src/ttft_bench.py"
prof() {  # prof <delay_s> <window_s> <tag>: sample GPU util, link MB/s, rpc-server CPU in the background
( sleep $1; W=$2
  ssh gpu-node "timeout $W nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 200" > /tmp/hf_prof_gpu.$$ 2>/dev/null &
  ssh gpu-node "a=\$(cat /sys/class/net/enP7s7/statistics/rx_bytes); b=\$(cat /sys/class/net/enP7s7/statistics/tx_bytes); sleep $W; c=\$(cat /sys/class/net/enP7s7/statistics/rx_bytes); d=\$(cat /sys/class/net/enP7s7/statistics/tx_bytes); echo \"link rx \$(( (c-a)/($W*1000000) )) MB/s tx \$(( (d-b)/($W*1000000) )) MB/s\"" > /tmp/hf_prof_net.$$ &
  ssh workstation "pidstat -u -p \$(pgrep -x ggml-rpc-server) $W 1 | tail -1" > /tmp/hf_prof_cpu.$$ &
  wait
  { echo "PROFILE[$3]: GPU util mean $(awk '{s+=$1;n++} END {if(n) printf "%.0f%%", s/n}' /tmp/hf_prof_gpu.$$) over $(wc -l < /tmp/hf_prof_gpu.$$) samples"
    echo "PROFILE[$3]: $(head -1 /tmp/hf_prof_net.$$)"
    echo "PROFILE[$3]: rpc-server CPU $(awk '{print $8}' /tmp/hf_prof_cpu.$$)%"; } > /tmp/hf_prof_summary_$3.$$
  rm -f /tmp/hf_prof_gpu.$$ /tmp/hf_prof_net.$$ /tmp/hf_prof_cpu.$$ ) &
PROF_PID=$!
}
if [ -n "${E2E_NSYS:-}" ]; then
  echo "$(t) nsys capture: one cold 4K prefill + one 64-token decode"
  ssh gpu-node "nsys start --session=hfprof --output=$OUT/prefill4k --force-overwrite=true"
  ssh gpu-node "$B --engine llamacpp --base http://127.0.0.1:8090 --model x --corpus data/longctx_corpus.txt --n 4000 --suffixes 32 --repeats 1 --block-size 256 --out $OUT/ttft_nsys.jsonl 2>&1 | tail -3"
  ssh gpu-node "nsys stop --session=hfprof"
  ssh gpu-node "cd $OUT && nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_api_sum,osrt_sum --format csv --output prefill4k prefill4k.nsys-rep >/dev/null 2>&1; ls prefill4k*"
  echo "$(t) E2E_V0_DONE"; exit 0
fi
if [ -z "${E2E_SKIP_DECODE:-}" ]; then
echo "$(t) decode (prose holdout, 256 tokens, temperature 1) + live profile"
prof 40 20 decode
ssh gpu-node "$B decode --engine llamacpp --base http://127.0.0.1:8090 --model x --prompts data/m1_calib_v1.jsonl --domains writing_chat --split holdout --limit 10 --max-tokens 256 --temperature 1.0 --out $OUT/decode_prose.jsonl 2>&1 | tail -12"
wait $PROF_PID 2>/dev/null; cat /tmp/hf_prof_summary_decode.$$ 2>/dev/null; rm -f /tmp/hf_prof_summary_decode.$$
fi
prof 60 60 prefill
echo "$(t) TTFT cold 45K / cached 45K + 32, 128"
for N in ${E2E_TTFT_N:-45000}; do
ssh gpu-node "$B --engine llamacpp --base http://127.0.0.1:8090 --model x --corpus data/longctx_corpus.txt --n $N --suffixes 32 128 --repeats ${E2E_REPEATS:-3} --block-size 256 --out $OUT/ttft_$N.jsonl 2>&1 | tail -30"
done
wait $PROF_PID 2>/dev/null; cat /tmp/hf_prof_summary_prefill.$$ 2>/dev/null; rm -f /tmp/hf_prof_summary_prefill.$$
echo "$(t) E2E_V0_DONE"
