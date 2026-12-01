// Copyright 2026 Whitebad Labs
// SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
// Dump router picks (ffn_moe_topk-<il>) and their weights (ffn_moe_weights_*-<il>) for every token of a token file.
// usage: route_dump MODEL TOKENS.i32 CTX OUT.bin THREADS
// OUT record: int32 name_len, name bytes, int32 ggml_type, int64 ne0, int64 ne1, then ne0*ne1 elements (row-major, ne0 fastest).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static FILE * g_out;
static bool want(const char * n) {
    return !strncmp(n, "ffn_moe_topk-", 13) || !strncmp(n, "ffn_moe_weights_norm-", 21) || !strncmp(n, "ffn_moe_weights_scaled-", 23);
}
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return want(t->name);
    if (!want(t->name)) return true;
    const size_t es = ggml_type_size(t->type);
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1] * t->ne[2] * t->ne[3];
    std::vector<char> buf(ne0 * ne1 * es);
    for (int64_t r = 0; r < ne1; r++) ggml_backend_tensor_get(t, buf.data() + r * ne0 * es, r * t->nb[1], ne0 * es);
    int32_t nl = strlen(t->name), ty = t->type;
    fwrite(&nl, 4, 1, g_out); fwrite(t->name, 1, nl, g_out); fwrite(&ty, 4, 1, g_out);
    fwrite(&ne0, 8, 1, g_out); fwrite(&ne1, 8, 1, g_out); fwrite(buf.data(), 1, buf.size(), g_out);
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s MODEL TOKENS.i32 CTX OUT THREADS\n", argv[0]); return 1; }
    const int ctx_len = atoi(argv[3]), nthr = atoi(argv[5]);
    FILE * f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<llama_token> toks(nb / 4); if (fread(toks.data(), 4, toks.size(), f) != toks.size()) return 1; fclose(f);
    g_out = fopen(argv[4], "wb");
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = ctx_len; cp.n_batch = ctx_len; cp.n_ubatch = ctx_len; cp.n_seq_max = 1;
    cp.n_threads = nthr; cp.n_threads_batch = nthr; cp.cb_eval = cb; cp.cb_eval_user_data = nullptr; cp.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    const size_t nchunk = toks.size() / ctx_len;
    for (size_t c = 0; c < nchunk; c++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        int32_t marker = -1; int64_t cc = c; fwrite(&marker, 4, 1, g_out); fwrite(&cc, 8, 1, g_out);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        llama_batch b = llama_batch_get_one(toks.data() + c * ctx_len, ctx_len);
        int rc = llama_decode(ctx, b);
#pragma GCC diagnostic pop
        fflush(g_out);
        fprintf(stderr, "chunk %zu/%zu rc=%d\n", c + 1, nchunk, rc);
        if (rc) return 2;
    }
    fclose(g_out);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    fprintf(stderr, "ROUTE_DUMP_DONE\n");
    return 0;
}
