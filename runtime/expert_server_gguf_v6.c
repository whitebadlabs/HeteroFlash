// Copyright 2026 Whitebad Labs
// SPDX-License-Identifier: Apache-2.0
// HeteroFlash CPU expert server, GGUF k-quant edition (runtime-v2).
// Same wire protocol as expert_server.c (HFX1 request -> HFY1 reply, flag bit0 busy-poll, bit1 heartbeat, bit2 fp32 reply), but the
// experts are the rows of a llama.cpp GGUF (e.g. Q4_K + imatrix), memory-mapped, and every dot product is llama.cpp's
// own CPU kernel (ggml_get_type_traits_cpu(type)->vec_dot with activations quantized to its vec_dot_type), so the CPU
// computes exactly what llama.cpp would for that format.
//
// Usage: expert_server_gguf serve <port> <model.gguf> <index.idx>       (index from runtime/gguf_expert_index.py)
//        env HF_BIND=<ip>  OMP_NUM_THREADS / OMP_PROC_BIND / OMP_PLACES as for expert_server
//        expert_server_gguf selftest <model.gguf> <index.idx> <layer> <expert>   (prints a few outputs for comparison)
//        expert_server_gguf bench <model.gguf> <index.idx> <layer> <n_experts> <n_tok> <reps>   (run_layer time, us)
// 2026-11-17 (speed-quality frontier): optional second ("alt", e.g. lower-bit) expert table for selected layers:
//        env HF_ALT_GGUF=<gguf> HF_ALT_IDX=<idx> HF_ALT_LAYERS=<comma list of absolute layers, or "all">
//        a request with flag bit3 (8) for such a layer is computed from the alt table (per-device precision: the Spark
//        relay sets it per layer at run time for decode windows; prefill windows keep the main table).
// 2026-11-26 v6 (copy of v5; main lane code path unchanged): optional LATE LANE for HeteroFlash's late weak picks.
//        env HF_LATE_PORT=<port>: a second listener (same HF_BIND) for HFX1 requests served at LOWER PRIORITY by the main
//        thread and the same thread team: while the main thread waits for the next main-lane request (or a main connection)
//        it polls the late connection (non-blocking, no extra thread, no wakeups), and runs a late job in ONE parallel region of
//        small dynamically scheduled items (HF_LATE_ITEM_ROWS, default 32 rows); thread 0 checks the main socket after each
//        of its items and the region stops at the next item boundary, so a main request waits about one item (~20 us). Late results are
//        bit-identical to the same request on the main lane (same kernels, same per-element accumulation order).
//        No heartbeat on the late lane. Late reply "us" = compute time of the job (sum of its region runs); the late lane log
//        line also reports the wall time from request complete to reply (queueing behind main included).
//        Without HF_LATE_PORT the binary behaves exactly as v5.
// Build: gcc -O3 -march=native -fopenmp expert_server_gguf.c -I<llama.cpp>/ggml/include -L<build>/bin -lggml-cpu -lggml-base -lm -lpthread
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <omp.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "ggml.h"
#include "ggml-cpu.h"
#include "hf_gemv_lib.c"   // bench/dualmem: exact-format FP8 / BF16 GEMV kernels (dense row-split requests, 2026-11-17)

#define H 4096
#define I 2048
#define MAXTOK 16
#define MAXPAIR (MAXTOK * 8)
#define FIRST_MOE 3
#define NLAYERS 43   // 42 MoE layers + MTP layer 45 (table index 42)

typedef struct { int type, rows, cols, ne; size_t row_bytes; const uint8_t *base; } XT;   // one [ne, rows, row_bytes] tensor
static XT tab[NLAYERS][3], tab_alt[NLAYERS][3];
static const struct ggml_type_traits_cpu *tr[GGML_TYPE_COUNT];

static int table_index(int abs_layer) { return abs_layer == 45 ? 42 : abs_layer - FIRST_MOE; }

static int load_into(XT (*tb)[3], const char *gguf, const char *idx, const char *layers) {
    int fd = open(gguf, O_RDONLY); if (fd < 0) { perror("open gguf"); return -1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *map = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return -1; }
    madvise((void *)map, st.st_size, MADV_RANDOM);
    FILE *f = fopen(idx, "rb"); if (!f) { perror("open idx"); return -1; }
    int32_t h6[6]; uint64_t q3[3]; int n = 0; size_t bytes = 0;
    while (fread(h6, 4, 6, f) == 6 && fread(q3, 8, 3, f) == 3) {
        int L = table_index(h6[0]); if (L < 0 || L >= NLAYERS) continue;
        if (layers && strcmp(layers, "all")) {   // keep only the listed absolute layers
            char key[16]; snprintf(key, sizeof key, ",%d,", h6[0]); char lst[1024]; snprintf(lst, sizeof lst, ",%s,", layers);
            if (!strstr(lst, key)) continue;
        }
        XT *t = &tb[L][h6[1]];
        t->type = h6[2]; t->rows = h6[3]; t->cols = h6[4]; t->ne = h6[5]; t->row_bytes = q3[0]; t->base = map + q3[1];
        if (!tr[t->type]) tr[t->type] = ggml_get_type_traits_cpu((enum ggml_type)t->type);
        if (!tr[t->type] || !tr[t->type]->vec_dot) { fprintf(stderr, "no CPU vec_dot for type %d\n", t->type); return -1; }
        n++; bytes += q3[2];
    }
    fclose(f);
    fprintf(stderr, "indexed %d expert tensors, %.1f GB mapped\n", n, bytes / 1e9);
    // prefault: touch every page once (parallel) so the first requests do not stall on disk
    if (getenv("HF_PREFAULT") == NULL || atoi(getenv("HF_PREFAULT"))) {
        double t0 = omp_get_wtime(); volatile uint64_t sink = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : sink)
        for (int k = 0; k < NLAYERS * 3; k++) {
            XT *t = &tb[k / 3][k % 3]; if (!t->base) continue;
            size_t nb = (size_t)t->ne * t->rows * t->row_bytes; uint64_t s = 0;
            for (size_t o = 0; o < nb; o += 4096) s += t->base[o];
            sink += s;
        }
        fprintf(stderr, "prefaulted in %.0f s\n", omp_get_wtime() - t0); (void)sink;
    }
    return n;
}
static int load(const char *gguf, const char *idx) { return load_into(tab, gguf, idx, NULL); }

static inline const uint8_t *row_ptr(const XT *t, int e, int r) { return t->base + ((size_t)e * t->rows + r) * t->row_bytes; }

typedef struct { uint16_t tok, expert; float w; } Pair;

// ---------------------------------------------------------------- dense row-split linears (HFD1 -> HFE1), 2026-11-17
// HF_DENSE_PACK file: "HFDP", u32 n, then n x {u32 lid, u32 fmt, u32 N, u32 K, u64 w_off, u64 s_off} and the data.
// fmt 0 = MXFP8 (E4M3 [N][K] + E8M0 [N][K/32]), 3 = FP8 + FP32 128x128 block scales. The server's rows only.
#define DMAX 64
typedef struct { int fmt, N, K; const uint8_t *W; const void *S; } DL;
static DL dl[DMAX];
static int load_dense(const char *path) {
    int fd = open(path, O_RDONLY); if (fd < 0) { perror("open dense pack"); return -1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *map = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap dense"); return -1; }
    if (memcmp(map, "HFDP", 4)) { fprintf(stderr, "bad dense pack magic\n"); return -1; }
    uint32_t n; memcpy(&n, map + 4, 4);
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *r = map + 8 + i * 32; uint32_t lid, f, N, K; uint64_t wo, so;
        memcpy(&lid, r, 4); memcpy(&f, r + 4, 4); memcpy(&N, r + 8, 4); memcpy(&K, r + 12, 4); memcpy(&wo, r + 16, 8); memcpy(&so, r + 24, 8);
        if (lid >= DMAX) return -1;
        dl[lid].fmt = f; dl[lid].N = N; dl[lid].K = K; dl[lid].W = map + wo; dl[lid].S = map + so;
    }
    fprintf(stderr, "dense pack: %u linears, %.2f GB\n", n, st.st_size / 1e9);
    return (int)n;
}

// y[ntok][H] = sum over pairs of w * down( silu(gate x) * up x ), all dot products by llama.cpp's vec_dot for the type.
static int run_layer_t(XT (*tb)[3], int L, int ntok, const float *x, int np, const Pair *pairs, float *y) {
    XT *G = &tb[L][0], *U = &tb[L][1], *D = &tb[L][2];
    if (!G->base || !U->base || !D->base) return 1;
    const struct ggml_type_traits_cpu *tg = tr[G->type], *tu = tr[U->type], *td = tr[D->type];
    // quantize activations to each projection's vec_dot_type
    static uint8_t xg[MAXTOK][H * 2], xu[MAXTOK][H * 2];
    size_t rg = ggml_row_size(tg->vec_dot_type, H), ru = ggml_row_size(tu->vec_dot_type, H), rd = ggml_row_size(td->vec_dot_type, I);
    if (rg > sizeof xg[0] || ru > sizeof xu[0]) return 2;
    const struct ggml_type_traits_cpu *qg = ggml_get_type_traits_cpu(tg->vec_dot_type), *qu = ggml_get_type_traits_cpu(tu->vec_dot_type),
                                      *qd = ggml_get_type_traits_cpu(td->vec_dot_type);
    for (int t = 0; t < ntok; t++) {
        qg->from_float(x + (size_t)t * H, xg[t], H);
        if (tu->vec_dot_type == tg->vec_dot_type) memcpy(xu[t], xg[t], rg); else qu->from_float(x + (size_t)t * H, xu[t], H);
    }
    int ne = 0, eid[MAXPAIR], etok[MAXPAIR][MAXTOK], ent[MAXPAIR]; float ew[MAXPAIR][MAXTOK];
    for (int p = 0; p < np; p++) {
        int e = -1;
        for (int k = 0; k < ne; k++) if (eid[k] == pairs[p].expert) { e = k; break; }
        if (e < 0) { e = ne++; eid[e] = pairs[p].expert; ent[e] = 0; }
        if (pairs[p].expert >= G->ne || pairs[p].tok >= ntok) return 1;
        etok[e][ent[e]] = pairs[p].tok; ew[e][ent[e]] = pairs[p].w; ent[e]++;
    }
    static float g[MAXPAIR][MAXTOK][I], u[MAXPAIR][MAXTOK][I];
    static uint8_t hq[MAXPAIR][MAXTOK][I * 2];
    memset(y, 0, sizeof(float) * ntok * H);
    #pragma omp parallel
    {
        #pragma omp for schedule(static) collapse(2)
        for (int e = 0; e < ne; e++) for (int r = 0; r < I; r++) {
            const uint8_t *wg = row_ptr(G, eid[e], r), *wu = row_ptr(U, eid[e], r);
            for (int k = 0; k < ent[e]; k++) {
                tg->vec_dot(H, &g[e][k][r], 0, wg, 0, xg[etok[e][k]], 0, 1);
                tu->vec_dot(H, &u[e][k][r], 0, wu, 0, xu[etok[e][k]], 0, 1);
            }
        }
        #pragma omp for schedule(static) collapse(2)
        for (int e = 0; e < ne; e++) for (int k = 0; k < MAXTOK; k++) {
            if (k >= ent[e]) continue;
            float h[I];
            for (int i = 0; i < I; i++) {   // GLM-5.3 clamped SiLU (swiglu_limit 10): gate <= 10, up in [-10, 10]
                float gv = fminf(g[e][k][i], 10.0f), uv = fminf(fmaxf(u[e][k][i], -10.0f), 10.0f);
                h[i] = gv / (1.0f + expf(-gv)) * uv;
            }
            qd->from_float(h, hq[e][k], I);
        }
        #pragma omp for schedule(static)
        for (int r = 0; r < H; r++) {
            for (int e = 0; e < ne; e++) {
                const uint8_t *wd = row_ptr(D, eid[e], r);
                for (int k = 0; k < ent[e]; k++) {
                    float s; td->vec_dot(I, &s, 0, wd, 0, hq[e][k], 0, 1);
                    y[(size_t)etok[e][k] * H + r] += ew[e][k] * s;
                }
            }
        }
    }
    (void)rd;
    return 0;
}
static int run_layer(int L, int ntok, const float *x, int np, const Pair *pairs, float *y) { return run_layer_t(tab, L, ntok, x, np, pairs, y); }
static long n_alt_req = 0;

// ---------------------------------------------------------------- transport (as expert_server.c)
static inline float bf16_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static int busy_conn = 0;
static void set_busy(int fd) {
    int one = 1, us = 50;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one);
    int rc = setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &us, sizeof us);
    fprintf(stderr, "SO_BUSY_POLL %d us: rc %d (%s)\n", us, rc, rc ? strerror(errno) : "ok");
    busy_conn = 1;
}
static int readn(int fd, void *buf, size_t n) {
    size_t o = 0; int spins = 0;
    while (o < n) {
        ssize_t k = recv(fd, (char *)buf + o, n - o, busy_conn ? MSG_DONTWAIT : 0);
        if (k > 0) { o += k; spins = 0; if (busy_conn) { int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one); } continue; }
        if (k == 0) return -1;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (++spins > 200000) { struct pollfd pf = {.fd = fd, .events = POLLIN}; poll(&pf, 1, 1000); spins = 0; }
            continue;
        }
        if (errno == EINTR) continue;
        return -1;
    }
    return 0;
}
static int writen(int fd, const void *buf, size_t n) {
    size_t o = 0;
    while (o < n) { ssize_t k = send(fd, (const char *)buf + o, n - o, MSG_NOSIGNAL); if (k < 0 && (errno == EAGAIN || errno == EINTR)) continue; if (k <= 0) return -1; o += k; }
    return 0;
}
static atomic_int hb_state = 0, hb_in_send = 0; static int hb_fd = -1;
static void *hb_thread(void *arg) {
    (void)arg; const char z = 0; struct timespec t; double next = 0;
    for (;;) {
        int s = atomic_load(&hb_state); if (s == 2) return NULL;
        clock_gettime(CLOCK_MONOTONIC, &t); double now = t.tv_sec * 1e6 + t.tv_nsec / 1e3;
        if (s == 1 && now >= next) {
            atomic_store(&hb_in_send, 1);
            if (atomic_load(&hb_state) == 1) send(hb_fd, &z, 1, MSG_NOSIGNAL);
            atomic_store(&hb_in_send, 0);
            next = now + 20;
        }
    }
}
static void hb_stop(void) { atomic_store(&hb_state, 0); while (atomic_load(&hb_in_send)) ; }
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }

// ---------------------------------------------------------------- 2026-11-26 v6: late lane (second port, lower priority)
// Everything below runs on the main thread only (between main-lane requests).
static int late_on = 0, late_srv = -1, late_c = -1, late_active = 0;
typedef struct {
    XT (*tb)[3]; int L, ntok, np, st, f32, ne, stage; long cur;
    Pair pairs[MAXPAIR];
    int eid[MAXPAIR], etok[MAXPAIR][MAXTOK], ent[MAXPAIR]; float ew[MAXPAIR][MAXTOK];
    float x[MAXTOK * H], y[MAXTOK * H];
    uint8_t xg[MAXTOK][H * 2], xu[MAXTOK][H * 2];
    float g[MAXPAIR][MAXTOK][I], u[MAXPAIR][MAXTOK][I];
    uint8_t hq[MAXPAIR][MAXTOK][I * 2];
    double t_comp, t_ready; int nchunk;
    uint16_t yb[MAXTOK * H];
} LateJob;
static LateJob LJ;
// receive state: raw request bytes (magic + hdr + pairs + x), filled with non-blocking recv
static uint8_t lrx[12 + MAXPAIR * 8 + MAXTOK * H * 2];
static size_t lrx_n = 0, lrx_need = 12;
static long late_n = 0; static double late_s_comp = 0, late_s_wall = 0, late_s_chunks = 0;

// same front part as run_layer_t: activation quantization + pairs grouped by expert (first-appearance order)
static int late_prepare(LateJob *j) {
    XT *G = &j->tb[j->L][0], *U = &j->tb[j->L][1], *D = &j->tb[j->L][2];
    if (!G->base || !U->base || !D->base) return 1;
    const struct ggml_type_traits_cpu *tg = tr[G->type], *tu = tr[U->type];
    size_t rg = ggml_row_size(tg->vec_dot_type, H), ru = ggml_row_size(tu->vec_dot_type, H);
    if (rg > sizeof j->xg[0] || ru > sizeof j->xu[0]) return 2;
    const struct ggml_type_traits_cpu *qg = ggml_get_type_traits_cpu(tg->vec_dot_type), *qu = ggml_get_type_traits_cpu(tu->vec_dot_type);
    for (int t = 0; t < j->ntok; t++) {
        qg->from_float(j->x + (size_t)t * H, j->xg[t], H);
        if (tu->vec_dot_type == tg->vec_dot_type) memcpy(j->xu[t], j->xg[t], rg); else qu->from_float(j->x + (size_t)t * H, j->xu[t], H);
    }
    j->ne = 0;
    for (int p = 0; p < j->np; p++) {
        int e = -1;
        for (int k = 0; k < j->ne; k++) if (j->eid[k] == j->pairs[p].expert) { e = k; break; }
        if (e < 0) { e = j->ne++; j->eid[e] = j->pairs[p].expert; j->ent[e] = 0; }
        if (j->pairs[p].expert >= G->ne || j->pairs[p].tok >= j->ntok) return 1;
        j->etok[e][j->ent[e]] = j->pairs[p].tok; j->ew[e][j->ent[e]] = j->pairs[p].w; j->ent[e]++;
    }
    memset(j->y, 0, sizeof(float) * j->ntok * H);
    j->stage = j->ne ? 0 : 3; j->cur = 0;
    return 0;
}

static void late_close(void) { if (late_c >= 0) { close(late_c); fprintf(stderr, "late lane connection closed (%ld requests so far)\n", late_n); } late_c = -1; lrx_n = 0; lrx_need = 12; late_active = 0; }

static void late_reply(void) {   // job done: reply on the late connection (blocking send; the reply fits the socket buffer)
    LateJob *j = &LJ;
    if (!j->f32) for (int i = 0; i < j->ntok * H; i++) j->yb[i] = f_to_bf16(j->y[i]);
    uint32_t us = (uint32_t)j->t_comp, rm = 0x31594648u; uint16_t rh[2] = {(uint16_t)j->ntok, (uint16_t)j->st};
    late_active = 0;
    if (writen(late_c, &rm, 4) || writen(late_c, rh, 4) || writen(late_c, &us, 4) ||
        (j->f32 ? writen(late_c, j->y, (size_t)j->ntok * H * 4) : writen(late_c, j->yb, (size_t)j->ntok * H * 2))) { late_close(); return; }
    late_n++; late_s_comp += j->t_comp; late_s_wall += now_us() - j->t_ready; late_s_chunks += j->nchunk;
    if (late_n % 100000 == 1) fprintf(stderr, "late lane: %ld requests, mean compute %.0f us, wall %.0f us, chunks %.1f\n", late_n, late_s_comp / late_n, late_s_wall / late_n, late_s_chunks / late_n);
}

// main-lane work waiting? (thread 0 inside the late region). Connection: readable with a non-zero first byte; 0x00 keep-alive
// bytes are consumed here (wait_first_byte would skip them anyway). Listener: a pending accept.
static int main_fd = -1, main_listen = 0;
static int main_pending(void) {
    if (main_fd < 0) return 0;
    for (;;) {
        struct pollfd pf = {.fd = main_fd, .events = POLLIN};
        if (poll(&pf, 1, 0) <= 0) return 0;
        if (main_listen) return 1;
        uint8_t b; ssize_t k = recv(main_fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (k <= 0) return 1;            // EOF / error: let the main path see it
        if (b != 0) return 1;
        if (recv(main_fd, &b, 1, MSG_DONTWAIT) <= 0) return 1;
    }
}
static long late_item_rows = 32;
static atomic_long lq_next = 0; static atomic_int lq_abort = 0;
// the late job on the full thread team in ONE parallel region, dynamically scheduled small items (HF_LATE_ITEM_ROWS rows):
// stage 0 gate/up rows over flattened (expert, row) [as run_layer_t's collapse(2) loop], 1 clamped SiLU + quantize per
// (expert, token), 2 down rows (row, expert, token order as run_layer_t). Every row / pair is computed by one thread with the
// same kernels, so results are bit-identical to the main lane. Thread 0 checks for main-lane work after each of its items;
// then all threads stop after their current item and the region returns (progress kept in stage + lq_next).
static void late_run(void) {
    LateJob *j = &LJ;
    XT *G = &j->tb[j->L][0], *U = &j->tb[j->L][1], *D = &j->tb[j->L][2];
    const struct ggml_type_traits_cpu *tg = tr[G->type], *tu = tr[U->type], *td = tr[D->type];
    const struct ggml_type_traits_cpu *qd = ggml_get_type_traits_cpu(td->vec_dot_type);
    const int ne = j->ne; const long R = late_item_rows;
    atomic_store(&lq_abort, 0);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        for (;;) {
            int stg = j->stage;
            if (stg > 2) break;
            long nit = stg == 0 ? ((long)ne * I + R - 1) / R : stg == 1 ? (long)ne * MAXTOK : (H + R - 1) / R;
            for (;;) {
                if (atomic_load_explicit(&lq_abort, memory_order_relaxed)) break;
                long it = atomic_fetch_add(&lq_next, 1);
                if (it >= nit) break;
                if (stg == 0) {
                    long q1 = (it + 1) * R < (long)ne * I ? (it + 1) * R : (long)ne * I;
                    for (long q = it * R; q < q1; q++) {
                        int e = (int)(q / I), r = (int)(q % I);
                        const uint8_t *wg = row_ptr(G, j->eid[e], r), *wu = row_ptr(U, j->eid[e], r);
                        for (int k = 0; k < j->ent[e]; k++) {
                            tg->vec_dot(H, &j->g[e][k][r], 0, wg, 0, j->xg[j->etok[e][k]], 0, 1);
                            tu->vec_dot(H, &j->u[e][k][r], 0, wu, 0, j->xu[j->etok[e][k]], 0, 1);
                        }
                    }
                } else if (stg == 1) {
                    int e = (int)(it / MAXTOK), k = (int)(it % MAXTOK);
                    if (k < j->ent[e]) {
                        float h[I];
                        for (int i = 0; i < I; i++) {   // GLM-5.3 clamped SiLU (swiglu_limit 10): gate <= 10, up in [-10, 10]
                            float gv = fminf(j->g[e][k][i], 10.0f), uv = fminf(fmaxf(j->u[e][k][i], -10.0f), 10.0f);
                            h[i] = gv / (1.0f + expf(-gv)) * uv;
                        }
                        qd->from_float(h, j->hq[e][k], I);
                    }
                } else {
                    long r1 = (it + 1) * R < H ? (it + 1) * R : H;
                    for (long r = it * R; r < r1; r++) {
                        for (int e = 0; e < ne; e++) {
                            const uint8_t *wd = row_ptr(D, j->eid[e], (int)r);
                            for (int k = 0; k < j->ent[e]; k++) {
                                float sd; td->vec_dot(I, &sd, 0, wd, 0, j->hq[e][k], 0, 1);
                                j->y[(size_t)j->etok[e][k] * H + r] += j->ew[e][k] * sd;
                            }
                        }
                    }
                }
                if (tid == 0 && main_pending()) atomic_store(&lq_abort, 1);
            }
            #pragma omp barrier
            if (atomic_load(&lq_abort)) break;   // set only before the barrier: every thread sees the same value
            #pragma omp single
            { j->stage = stg + 1; atomic_store(&lq_next, 0); }
        }
    }
}
// one step of the late job: stage 9 = prep (pairs, bf16 -> fp32, quantize, group), then the region above until done or
// preempted by main-lane work; stage 3 = done -> reply.
static void late_step(void) {
    LateJob *j = &LJ; double t0 = now_us();
    if (j->stage == 9) {
        const uint8_t *wp = lrx + 12, *xp = lrx + 12 + (size_t)j->np * 8;
        for (int p = 0; p < j->np; p++) { memcpy(&j->pairs[p].tok, wp + p * 8, 2); memcpy(&j->pairs[p].expert, wp + p * 8 + 2, 2); memcpy(&j->pairs[p].w, wp + p * 8 + 4, 4); }
        for (int i = 0; i < j->ntok * H; i++) { uint16_t b; memcpy(&b, xp + (size_t)i * 2, 2); j->x[i] = bf16_to_f(b); }
        lrx_n = 0; lrx_need = 12;   // the raw buffer is free for the next request
        j->st = late_prepare(j);
        if (j->st) { memset(j->y, 0, sizeof(float) * j->ntok * H); j->stage = 3; }
        atomic_store(&lq_next, 0);
    }
    if (j->stage <= 2) late_run();
    j->t_comp += now_us() - t0; j->nchunk++;
    if (j->stage == 3) late_reply();
}

// non-blocking: accept a late connection / receive late request bytes; starts a job when a request is complete.
static void late_poll(void) {
    if (late_c < 0) {
        int c = accept(late_srv, NULL, NULL);   // late_srv is non-blocking
        if (c < 0) return;
        int one = 1; setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        late_c = c; lrx_n = 0; lrx_need = 12; fprintf(stderr, "late lane connection\n");
    }
    for (;;) {
        if (lrx_n == 0) {   // skip 0x00 keep-alive bytes before a request
            uint8_t b; ssize_t k = recv(late_c, &b, 1, MSG_DONTWAIT);
            if (k == 0) { late_close(); return; }
            if (k < 0) { if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) late_close(); return; }
            if (b == 0) continue;
            lrx[0] = b; lrx_n = 1; continue;
        }
        ssize_t k = recv(late_c, lrx + lrx_n, lrx_need - lrx_n, MSG_DONTWAIT);
        if (k == 0) { late_close(); return; }
        if (k < 0) { if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) late_close(); return; }
        lrx_n += k;
        if (lrx_n < lrx_need) continue;
        if (lrx_need == 12) {   // header complete: validate, compute the full size
            uint32_t magic; uint16_t hdr[4]; memcpy(&magic, lrx, 4); memcpy(hdr, lrx + 4, 8);
            if (magic != 0x31584648u || hdr[1] > MAXTOK || hdr[2] > MAXPAIR || hdr[0] >= NLAYERS) { fprintf(stderr, "late lane: bad request header\n"); late_close(); return; }
            lrx_need = 12 + (size_t)hdr[2] * 8 + (size_t)hdr[1] * H * 2;
            if (lrx_n < lrx_need) continue;
        }
        uint16_t hdr[4]; memcpy(hdr, lrx + 4, 8);   // request complete: start the job (prep runs as its first chunk)
        LateJob *j = &LJ; int layer = hdr[0];
        int alt = (hdr[3] & 8) && tab_alt[layer][0].base && tab_alt[layer][1].base && tab_alt[layer][2].base;
        j->tb = alt ? tab_alt : tab; j->L = layer; j->ntok = hdr[1]; j->np = hdr[2]; j->f32 = (hdr[3] & 4) != 0;
        j->stage = 9; j->st = 0; j->t_comp = 0; j->nchunk = 0; j->t_ready = now_us();
        late_active = 1;
        return;
    }
}
static inline void late_work(void) { if (late_active) late_step(); else late_poll(); }

// late-aware replacement for "readn(c, b, 1)" while the main lane waits for the next request (same socket semantics:
// busy mode spins with MSG_DONTWAIT and polls after 200000 empty spins; otherwise blocks), doing late work meanwhile.
static int wait_first_byte(int c, uint8_t *b) {
    int spins = 0; main_fd = c; main_listen = 0;
    for (;;) {
        ssize_t k = recv(c, b, 1, MSG_DONTWAIT);
        if (k > 0) { if (busy_conn) { int one = 1; setsockopt(c, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one); } return 0; }
        if (k == 0) return -1;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            late_work();
            if (late_active) { spins = 0; continue; }
            if (!busy_conn || ++spins > 200000) {
                struct pollfd pf[2] = {{.fd = c, .events = POLLIN}, {.fd = late_c >= 0 ? late_c : late_srv, .events = POLLIN}};
                poll(pf, 2, busy_conn ? 1000 : -1);
                spins = 0;
            }
            continue;
        }
        if (errno == EINTR) continue;
        return -1;
    }
}
static int accept_late_aware(int srv) {   // accept a main connection, doing late work while none is waiting
    main_fd = srv; main_listen = 1;
    for (;;) {
        struct pollfd pf[2] = {{.fd = srv, .events = POLLIN}, {.fd = late_c >= 0 ? late_c : late_srv, .events = POLLIN}};
        poll(pf, 2, late_active ? 0 : -1);
        if (pf[0].revents & POLLIN) { int c = accept(srv, NULL, NULL); if (c >= 0) return c; }
        late_work();
    }
}
static int late_start(void) {   // env HF_LATE_PORT: bind the (non-blocking) late listener
    const char *ps = getenv("HF_LATE_PORT"); if (!ps || !atoi(ps)) return 0;
    if (getenv("HF_LATE_ITEM_ROWS")) late_item_rows = atol(getenv("HF_LATE_ITEM_ROWS"));
    if (late_item_rows < 1) late_item_rows = 1;
    late_srv = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
    setsockopt(late_srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(atoi(ps)), .sin_addr.s_addr = INADDR_ANY};
    if (getenv("HF_BIND")) inet_pton(AF_INET, getenv("HF_BIND"), &a.sin_addr);
    if (bind(late_srv, (void *)&a, sizeof a) || listen(late_srv, 4)) { perror("late lane bind/listen"); return -1; }
    fcntl(late_srv, F_SETFL, fcntl(late_srv, F_GETFL) | O_NONBLOCK);
    late_on = 1;
    fprintf(stderr, "late lane listening on %d (item %ld rows, main-thread polling, preemptible single region)\n", atoi(ps), late_item_rows);
    return 1;
}

int main(int argc, char **argv) {
    ggml_cpu_init();
    if (argc >= 6 && !strcmp(argv[1], "selftest")) {
        if (load(argv[2], argv[3]) <= 0) return 1;
        int L = table_index(atoi(argv[4])), e = atoi(argv[5]);
        static float x[H], y[H]; for (int i = 0; i < H; i++) x[i] = sinf(i * 0.37f) * (1.0f + (i % 7) * 0.1f) * 0.5f;
        Pair p = {0, (uint16_t)e, 1.0f};
        double t0 = now_us(); int st = run_layer(L, 1, x, 1, &p, y);
        printf("status %d us %.0f y[0..4] %.6f %.6f %.6f %.6f %.6f\n", st, now_us() - t0, y[0], y[1], y[2], y[3], y[4]);
        double ss = 0; for (int i = 0; i < H; i++) ss += (double)y[i] * y[i]; printf("norm %.6f\n", sqrt(ss));
        return 0;
    }
    if (argc >= 8 && !strcmp(argv[1], "bench")) {   // mean run_layer time for n distinct experts x ntok tokens (all pairs)
        setenv("HF_PREFAULT", "0", 1);
        if (load(argv[2], argv[3]) <= 0) return 1;
        int L = table_index(atoi(argv[4])), ne = atoi(argv[5]), nt = atoi(argv[6]), reps = atoi(argv[7]);
        {   // prefault this layer only (random experts per rep then read DRAM, not disk)
            volatile uint64_t sink = 0;
            for (int p = 0; p < 3; p++) { XT *t = &tab[L][p]; size_t nb = (size_t)t->ne * t->rows * t->row_bytes;
                #pragma omp parallel for reduction(+ : sink)
                for (size_t o = 0; o < nb; o += 4096) sink += t->base[o]; }
            (void)sink;
        }
        static float x[MAXTOK * H], y[MAXTOK * H]; static Pair pp[MAXPAIR];
        for (int i = 0; i < nt * H; i++) x[i] = sinf(i * 0.37f) * (1.0f + (i % 7) * 0.1f) * 0.5f;
        double best = 1e30, sum = 0; unsigned s = 12345;
        for (int r = 0; r < reps + 2; r++) {
            int np = 0, used[288] = {0};
            for (int e = 0; e < ne; e++) { int id; do { s = s * 1103515245u + 12345u; id = (s >> 8) % 288; } while (used[id]); used[id] = 1;
                for (int t = 0; t < nt && np < MAXPAIR; t++) { pp[np].tok = t; pp[np].expert = id; pp[np].w = 0.125f; np++; } }
            double t0 = now_us(); run_layer(L, nt, x, np, pp, y); double dt = now_us() - t0;
            if (r >= 2) { sum += dt; if (dt < best) best = dt; }
        }
        printf("{\"layer\": %s, \"type\": %d, \"experts\": %d, \"ntok\": %d, \"mean_us\": %.1f, \"best_us\": %.1f}\n", argv[4],
               tab[L][0].type, ne, nt, sum / reps, best);
        return 0;
    }
    if (argc < 5 || strcmp(argv[1], "serve")) { fprintf(stderr, "usage: %s serve <port> <gguf> <idx> | selftest <gguf> <idx> <layer> <expert>\n", argv[0]); return 2; }
    int port = atoi(argv[2]);
    if (load(argv[3], argv[4]) <= 0) return 1;
    if (getenv("HF_DENSE_PACK") && load_dense(getenv("HF_DENSE_PACK")) < 0) return 1;
    if (getenv("HF_ALT_GGUF") && getenv("HF_ALT_IDX")) {
        int na = load_into(tab_alt, getenv("HF_ALT_GGUF"), getenv("HF_ALT_IDX"), getenv("HF_ALT_LAYERS") ? getenv("HF_ALT_LAYERS") : "all");
        if (na <= 0) return 1;
        fprintf(stderr, "alt expert table: %d tensors (layers %s)\n", na, getenv("HF_ALT_LAYERS") ? getenv("HF_ALT_LAYERS") : "all");
    }
    if (late_start() < 0) return 1;   // v6: optional late lane (HF_LATE_PORT)
    static float dy[16 * 160000]; static uint16_t dyb[16 * 160000], dxb[16 * 8192];
    int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = INADDR_ANY};
    if (getenv("HF_BIND")) inet_pton(AF_INET, getenv("HF_BIND"), &a.sin_addr);
    if (bind(srv, (void *)&a, sizeof a) || listen(srv, 4)) { perror("bind/listen"); return 1; }
    fprintf(stderr, "listening on %d\n", port);
    pthread_t hbt; int hb_started = 0;
    static float x[MAXTOK * H], y[MAXTOK * H]; static uint16_t xb[MAXTOK * H], yb[MAXTOK * H]; static Pair pairs[MAXPAIR];
    for (;;) {
        int c = late_on ? accept_late_aware(srv) : accept(srv, NULL, NULL); if (c < 0) continue;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        busy_conn = 0;
        for (;;) {
            uint32_t magic; uint16_t hdr[4];
            {   // the Spark relay may send 0x00 keep-alive bytes while idle (keeps EEE from parking the link)
                uint8_t b0 = 0;
                do { if (late_on ? wait_first_byte(c, &b0) : readn(c, &b0, 1)) goto conn_done; } while (b0 == 0);
                uint8_t m3[3]; if (readn(c, m3, 3)) break;
                magic = (uint32_t)b0 | ((uint32_t)m3[0] << 8) | ((uint32_t)m3[1] << 16) | ((uint32_t)m3[2] << 24);
            }
            if (readn(c, hdr, 8)) break;
            if (magic == 0x31444648u) {   // HFD1 dense rows: lid, T, flags
                int lid = hdr[0], T = hdr[1];
                if ((hdr[2] & 1) && !busy_conn) set_busy(c);
                int use_hb = (hdr[2] & 2) != 0;
                if (use_hb && !hb_started) { hb_fd = c; atomic_store(&hb_state, 0); pthread_create(&hbt, NULL, hb_thread, NULL); hb_started = 1; }
                if (lid >= DMAX || !dl[lid].W || T > 16 || (size_t)T * dl[lid].N > 16 * 160000) break;
                if (readn(c, dxb, (size_t)T * dl[lid].K * 2)) break;
                double t0 = now_us();
                if (use_hb) atomic_store(&hb_state, 1);
                int st = hf_gemv(dl[lid].fmt, dl[lid].W, dl[lid].fmt == 0 ? (const uint8_t *)dl[lid].S : NULL,
                                 dl[lid].fmt == 3 ? (const float *)dl[lid].S : NULL, dl[lid].N, dl[lid].K, dxb, T, dy);
                for (size_t i = 0; i < (size_t)T * dl[lid].N; i++) dyb[i] = f_to_bf16(dy[i]);
                if (use_hb) hb_stop();
                uint32_t us = (uint32_t)(now_us() - t0), rm = 0x31454648u; uint16_t rh[2] = {(uint16_t)T, (uint16_t)(st ? 1 : 0)};
                if (writen(c, &rm, 4) || writen(c, rh, 4) || writen(c, &us, 4) || writen(c, dyb, (size_t)T * dl[lid].N * 2)) break;
                continue;
            }
            if (magic != 0x31584648u) break;
            int layer = hdr[0], ntok = hdr[1], np = hdr[2];
            if ((hdr[3] & 1) && !busy_conn) set_busy(c);
            int use_hb = (hdr[3] & 2) != 0;
            if (use_hb && !hb_started) { hb_fd = c; atomic_store(&hb_state, 0); pthread_create(&hbt, NULL, hb_thread, NULL); hb_started = 1; }
            if (ntok > MAXTOK || np > MAXPAIR || layer >= NLAYERS) break;
            struct { uint16_t tok, expert; float w; } __attribute__((packed)) wire[MAXPAIR];
            if (readn(c, wire, (size_t)np * 8) || readn(c, xb, (size_t)ntok * H * 2)) break;
            double t0 = now_us();
            if (use_hb) atomic_store(&hb_state, 1);
            for (int p = 0; p < np; p++) { pairs[p].tok = wire[p].tok; pairs[p].expert = wire[p].expert; pairs[p].w = wire[p].w; }
            for (int i = 0; i < ntok * H; i++) x[i] = bf16_to_f(xb[i]);
            int alt = (hdr[3] & 8) && tab_alt[layer][0].base && tab_alt[layer][1].base && tab_alt[layer][2].base;
            if (alt && (++n_alt_req % 20000) == 1) fprintf(stderr, "alt-table requests: %ld\n", n_alt_req);
            int st = run_layer_t(alt ? tab_alt : tab, layer, ntok, x, np, pairs, y);
            int f32 = (hdr[3] & 4) != 0;   // flag bit2 (2026-11-17): reply with fp32 partial sums instead of bf16
            if (!f32) for (int i = 0; i < ntok * H; i++) yb[i] = f_to_bf16(y[i]);
            if (use_hb) hb_stop();
            uint32_t us = (uint32_t)(now_us() - t0), rm = 0x31594648u; uint16_t rh[2] = {(uint16_t)ntok, (uint16_t)st};
            if (writen(c, &rm, 4) || writen(c, rh, 4) || writen(c, &us, 4) ||
                (f32 ? writen(c, y, (size_t)ntok * H * 4) : writen(c, yb, (size_t)ntok * H * 2))) break;
        }
    conn_done:
        if (hb_started) { atomic_store(&hb_state, 2); pthread_join(hbt, NULL); hb_started = 0; atomic_store(&hb_state, 0); }
        close(c);
    }
}
