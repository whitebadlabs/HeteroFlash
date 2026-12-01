# expert_server_gguf v6 (late lane)

`expert_server_gguf_v6.c` is `expert_server_gguf.c` (v5, already in `runtime/`) plus an optional second listener, the
late lane, used by `bench/dualrt/hook_lane`. According to its header, the main-lane code path is unchanged, without
`HF_LATE_PORT` the binary behaves like v5, and late-lane replies are bit-identical to the same request on the main lane
(checked by `bench/dualrt/test_v6_server.py`).

Build (llama.cpp's ggml CPU backend provides the k-quant dot products):

    gcc -O3 -march=native -fopenmp runtime/expert_server_gguf_v6.c -I<llama.cpp>/ggml/include \
        -L<llama.cpp>/build/bin -lggml-cpu -lggml-base -lm -lpthread -o expert_server_gguf_v6

Run (as measured: 32 pinned threads, active OpenMP wait, late lane on 47202):

    HF_BIND=$WS_IP HF_LATE_PORT=47202 HF_DENSE_PACK=dense_lmh_kda32.pack \
    OMP_NUM_THREADS=32 OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=active \
      ./expert_server_gguf_v6 serve 47201 GLM-5.3-Flash-Q8attn-G0_q4kimexp.gguf q4k_experts.idx

`HF_DENSE_PACK` is the dense-row pack from `bench/dualrt/prep_dense.py`; the index comes from
`runtime/gguf_expert_index.py`. `es_swap.sh` switches a running server between v5 and v6 and refuses while a client
is connected.
