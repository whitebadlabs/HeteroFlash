// Copyright 2026 Whitebad Labs
// SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
// ---- HeteroFlash-style expert budget, research patch (genrig, 2026-11-29) ----
// env: HF_K=<K>        keep the top-K picks by gate weight (K < n_expert_used), no renormalisation
//      HF_SLICE=1      really drop the other picks (speed runs); else they are redirected to the token's rank-0 expert with weight 0
//      HF_UNION=<T>    union-aware: also keep a weaker pick whose expert is a core (rank<K) pick of any token in its T-token window
//      HF_RENORM=1     rescale the kept weights to sum 1 (the stock behaviour of an expert_used_count override)
//      HF_MEAN=<file>  add gate * mean output of the expert for each dropped pick (table from HF_CALIB)
//      HF_CALIB=<file> accumulate per-expert pick counts and mean outputs, written at exit
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

struct hf_budget_cfg {
    int  K       = 0;
    bool slice   = false;
    int  union_T = 1;
    bool renorm  = false;
    const char * mean  = nullptr;
    const char * calib = nullptr;
};

static const hf_budget_cfg & hf_budget_get() {
    static hf_budget_cfg c = [] {
        hf_budget_cfg c;
        if (const char * s = getenv("HF_K"))      c.K       = atoi(s);
        if (const char * s = getenv("HF_SLICE"))  c.slice   = atoi(s) != 0;
        if (const char * s = getenv("HF_UNION"))  c.union_T = std::max(1, atoi(s));
        if (const char * s = getenv("HF_RENORM")) c.renorm  = atoi(s) != 0;
        c.mean  = getenv("HF_MEAN");
        c.calib = getenv("HF_CALIB");
        if (c.K > 0 || c.calib) {
            fprintf(stderr, "hf_budget: K=%d slice=%d union_T=%d renorm=%d mean=%s calib=%s\n",
                    c.K, (int) c.slice, c.union_T, (int) c.renorm, c.mean ? c.mean : "-", c.calib ? c.calib : "-");
        }
        return c;
    }();
    return c;
}

static int32_t hf_id(const ggml_tensor * ids, int64_t i, int64_t t) {
    return *(const int32_t *) ((const char *) ids->data + i*ids->nb[0] + t*ids->nb[1]);
}

// keep[i + t*nu] for the picks of a ubatch
static void hf_keep(const ggml_tensor * ids, int K, int W, std::vector<char> & keep) {
    const int64_t nu = ids->ne[0];
    const int64_t T  = ids->ne[1];
    keep.assign(nu*T, 0);
    int32_t max_id = 0;
    for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < nu; ++i) max_id = std::max(max_id, hf_id(ids, i, t));
    std::vector<char> in_u(max_id + 1, 0);
    for (int64_t w0 = 0; w0 < T; w0 += W) {
        const int64_t w1 = std::min<int64_t>(T, w0 + W);
        std::fill(in_u.begin(), in_u.end(), 0);
        for (int64_t t = w0; t < w1; ++t) for (int64_t i = 0; i < std::min<int64_t>(K, nu); ++i) in_u[hf_id(ids, i, t)] = 1;
        for (int64_t t = w0; t < w1; ++t) for (int64_t i = 0; i < nu; ++i) {
            keep[i + t*nu] = i < K || (W > 1 && in_u[hf_id(ids, i, t)]);
        }
    }
}

enum { HF_WHAT_IDS = 0, HF_WHAT_MASK = 1, HF_WHAT_WDROP = 2 };
static int hf_what_ids = HF_WHAT_IDS, hf_what_mask = HF_WHAT_MASK, hf_what_wdrop = HF_WHAT_WDROP;

// src0 = ids [nu, T] (I32, may be a view), src1 = weights [1, nu, T] (F32)
static void hf_budget_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) return;
    const int what = *(const int *) ud;
    const ggml_tensor * ids = dst->src[0];
    const ggml_tensor * w   = dst->src[1];
    const int64_t nu = ids->ne[0];
    const int64_t T  = ids->ne[1];
    const hf_budget_cfg & hc = hf_budget_get();
    std::vector<char> keep;
    hf_keep(ids, hc.K, hc.slice ? 1 : hc.union_T, keep);
    if (what == HF_WHAT_IDS) {
        int32_t * out = (int32_t *) dst->data;
        for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < nu; ++i) out[i + t*nu] = keep[i + t*nu] ? hf_id(ids, i, t) : hf_id(ids, 0, t);
    } else if (what == HF_WHAT_MASK) {
        float * out = (float *) dst->data;
        for (int64_t k = 0; k < nu*T; ++k) out[k] = keep[k] ? 1.0f : 0.0f;
    } else {
        const int64_t ne = dst->ne[0];
        float * out = (float *) dst->data;
        memset(out, 0, ggml_nbytes(dst));
        for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < nu; ++i) {
            if (keep[i + t*nu]) continue;
            const float g = *(const float *) ((const char *) w->data + i*w->nb[1] + t*w->nb[2]);
            out[hf_id(ids, i, t) + t*ne] += g;
        }
    }
}

// mean table: header i32 n_layer, n_expert, n_embd; then per layer n_embd*n_expert f32, expert index fastest
static ggml_tensor * hf_mean_get(int il, int64_t n_expert, int64_t n_embd) {
    static std::mutex mtx;
    static bool tried = false;
    static std::vector<ggml_tensor *> tabs;
    std::lock_guard<std::mutex> lock(mtx);
    if (!tried) {
        tried = true;
        const char * path = hf_budget_get().mean;
        if (!path) return nullptr;
        FILE * f = fopen(path, "rb");
        GGML_ASSERT(f && "HF_MEAN: cannot open");
        int32_t h[3];
        GGML_ASSERT(fread(h, sizeof(h), 1, f) == 1);
        GGML_ASSERT(h[1] == n_expert && h[2] == n_embd && "HF_MEAN: shape mismatch");
        ggml_init_params ip = { ggml_tensor_overhead()*(h[0] + 1), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        for (int l = 0; l < h[0]; ++l) tabs.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_embd));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        GGML_ASSERT(buf);
        std::vector<float> tmp(n_expert*n_embd);
        for (int l = 0; l < h[0]; ++l) {
            GGML_ASSERT(fread(tmp.data(), sizeof(float), tmp.size(), f) == tmp.size());
            ggml_backend_tensor_set(tabs[l], tmp.data(), 0, tmp.size()*sizeof(float));
        }
        fclose(f);
        fprintf(stderr, "hf_budget: loaded mean table %s (%d layers)\n", path, h[0]);
    }
    if (il < 0 || il >= (int) tabs.size()) return nullptr;
    return tabs[il];
}

// calibration: per layer and expert, pick count, gate sum and output sum
struct hf_calib_state {
    std::mutex mtx;
    int64_t n_expert = 0, n_embd = 0;
    std::vector<std::vector<double>>  sum;   // [il][d*n_expert + e]
    std::vector<std::vector<int64_t>> cnt;   // [il][e]
    std::vector<std::vector<int64_t>> cnt_rank; // [il][rank*n_expert + e]
    std::vector<std::vector<double>>  gsum;  // [il][e]
    int64_t n_used = 0;
};
static hf_calib_state & hf_calib() { static hf_calib_state s; return s; }

static void hf_calib_write() {
    hf_calib_state & s = hf_calib();
    const char * path = hf_budget_get().calib;
    if (!path || s.sum.empty()) return;
    std::string p = path;
    FILE * f = fopen(p.c_str(), "wb");
    int32_t h[3] = { (int32_t) s.sum.size(), (int32_t) s.n_expert, (int32_t) s.n_embd };
    fwrite(h, sizeof(h), 1, f);
    std::vector<float> tmp(s.n_expert*s.n_embd);
    for (size_t l = 0; l < s.sum.size(); ++l) {
        for (int64_t d = 0; d < s.n_embd; ++d) for (int64_t e = 0; e < s.n_expert; ++e) {
            const int64_t c = s.cnt[l].empty() ? 0 : s.cnt[l][e];
            tmp[d*s.n_expert + e] = c > 0 ? (float) (s.sum[l][d*s.n_expert + e] / c) : 0.0f;
        }
        fwrite(tmp.data(), sizeof(float), tmp.size(), f);
    }
    fclose(f);
    FILE * g = fopen((p + ".counts.csv").c_str(), "w");
    fprintf(g, "layer,expert,count,gate_sum");
    for (int64_t r = 0; r < s.n_used; ++r) fprintf(g, ",rank%d", (int) r);
    fprintf(g, "\n");
    for (size_t l = 0; l < s.cnt.size(); ++l) {
        if (s.cnt[l].empty()) continue;
        for (int64_t e = 0; e < s.n_expert; ++e) {
            fprintf(g, "%zu,%lld,%lld,%.6f", l, (long long) e, (long long) s.cnt[l][e], s.gsum[l][e]);
            for (int64_t r = 0; r < s.n_used; ++r) fprintf(g, ",%lld", (long long) s.cnt_rank[l][r*s.n_expert + e]);
            fprintf(g, "\n");
        }
    }
    fclose(g);
    fprintf(stderr, "hf_budget: wrote calibration %s\n", path);
}

// src0 = ids [nu, T], src1 = experts [n_embd, nu, T] (F32), src2 = weights [1, nu, T]; userdata = layer index
static void hf_calib_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) return;
    const int il = (int) (intptr_t) ud;
    const ggml_tensor * ids = dst->src[0];
    const ggml_tensor * ex  = dst->src[1];
    const ggml_tensor * w   = dst->src[2];
    const int64_t nu = ids->ne[0], T = ids->ne[1], n_embd = ex->ne[0];
    hf_calib_state & s = hf_calib();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (s.sum.size() <= (size_t) il) { s.sum.resize(il + 1); s.cnt.resize(il + 1); s.cnt_rank.resize(il + 1); s.gsum.resize(il + 1); }
    if (s.sum[il].empty()) {
        s.sum[il].assign(s.n_expert*n_embd, 0.0);
        s.cnt[il].assign(s.n_expert, 0);
        s.cnt_rank[il].assign(nu*s.n_expert, 0);
        s.gsum[il].assign(s.n_expert, 0.0);
    }
    static const int64_t ctx_len  = [] { const char * s = getenv("HF_CALIB_CTX");  return (int64_t) (s ? atoi(s) : 512); }();
    static const int64_t skip_pos = [] { const char * s = getenv("HF_CALIB_SKIP"); return (int64_t) (s ? atoi(s) : 0); }();
    static const int64_t min_rank = [] { const char * s = getenv("HF_CALIB_MINRANK"); return (int64_t) (s ? atoi(s) : 0); }();
    // dsv4: HF_ROUTE_DUMP=<file> appends per (layer, ubatch): i32 il, i32 T, i32 nu, T*nu i32 ids, T*nu f32 weights
    static FILE * rd = [] { const char * s = getenv("HF_ROUTE_DUMP"); FILE * f = s ? fopen(s, "ab") : nullptr; if (s) fprintf(stderr, "hf_budget: route dump %s\n", s); return f; }();
    if (rd) {
        int32_t h[3] = { il, (int32_t) T, (int32_t) nu };
        fwrite(h, sizeof(h), 1, rd);
        std::vector<int32_t> vi(nu*T); std::vector<float> vw(nu*T);
        for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < nu; ++i) {
            vi[i + t*nu] = hf_id(ids, i, t);
            vw[i + t*nu] = *(const float *) ((const char *) w->data + i*w->nb[1] + t*w->nb[2]);
        }
        fwrite(vi.data(), 4, vi.size(), rd); fwrite(vw.data(), 4, vw.size(), rd); fflush(rd);
    }
    static const bool calib_counts_only = [] { const char * s = getenv("HF_CALIB_NOMEAN"); return s && atoi(s) != 0; }();
    for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < nu; ++i) {
        if (i < min_rank) continue;
        if (skip_pos > 0 && (t % ctx_len) < skip_pos) continue;
        const int32_t e = hf_id(ids, i, t);
        const float * x = (const float *) ((const char *) ex->data + i*ex->nb[1] + t*ex->nb[2]);
        double * acc = s.sum[il].data();
        if (!calib_counts_only) for (int64_t d = 0; d < n_embd; ++d) acc[d*s.n_expert + e] += x[d];
        s.cnt[il][e]++;
        s.cnt_rank[il][i*s.n_expert + e]++;
        s.gsum[il][e] += *(const float *) ((const char *) w->data + i*w->nb[1] + t*w->nb[2]);
    }
    *(float *) dst->data = 0.0f;
}
// ---- end HeteroFlash patch helpers ----

// ---- expert prefetch for mmap'd host experts: HF_PREFETCH=1 -> madvise(WILLNEED) on the selected experts' bytes ----
#include <sys/mman.h>
#include <unistd.h>
static bool hf_prefetch_on() {
    static bool on = [] { const char * s = getenv("HF_PREFETCH"); bool v = s && atoi(s) != 0; if (v) fprintf(stderr, "hf_budget: prefetch on\n"); return v; }();
    return on;
}
// src0 = ids [nu, T]; src1.. = expert weight tensors [*, *, n_expert] in host memory
static void hf_prefetch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    (void) ud;
    const ggml_tensor * ids = dst->src[0];
    const int64_t nu = ids->ne[0], T = ids->ne[1];
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    std::vector<char> seen(4096, 0);
    int64_t k = 0;
    for (int s = 1; s < GGML_MAX_SRC && dst->src[s]; ++s) {
        const ggml_tensor * w = dst->src[s];
        for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < nu; ++i) {
            const int32_t e = hf_id(ids, i, t);
            if (e < 0 || e >= w->ne[2] || e >= 4096) continue;
            if (seen[e] == s) continue;
            seen[e] = (char) s;
            if ((k++ % nth) != ith) continue;
            uintptr_t a = (uintptr_t) w->data + (uintptr_t) e*w->nb[2];
            uintptr_t b = a + w->nb[2];
            a &= ~(pg - 1);
            madvise((void *) a, b - a, MADV_WILLNEED);
        }
    }
    if (ith == 0) *(float *) dst->data = 0.0f;
}
