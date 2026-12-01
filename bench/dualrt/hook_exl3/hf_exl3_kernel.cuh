// Portions adapted from exllamav3 (Copyright (c) 2025 Turboderp, MIT License; see exl3v3/LICENSE).
// Modifications Copyright 2026 Whitebad Labs, SPDX-License-Identifier: Apache-2.0
// device code of hf_exl3.cu (split out so it compiles without torch for a host-side nvcc check)
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <cublas_v2.h>
#include "exl3v3/util.h"
#include "exl3v3/util.cuh"
#include "exl3v3/ptx.cuh"
#include "exl3v3/quant/exl3_kernel_map.cuh"
#include "exl3v3/quant/hadamard_inner.cuh"
#include "exl3v3/quant/exl3_gemm_inner.cuh"
#include "exl3v3/quant/exl3_moe_common.cuh"

#define XH 4096
#define XI 2048
#define XMAXT 16
#define XTN 256
#define X_MAX_TILES_C (1024 * 1024)
#define X_NBAR 1024
#define XTHREADS (EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16)
#define RSC 0.088388347648f   // 1 / sqrt(128)

struct XArgs {
  const __nv_bfloat16 *x; float *y; int T;
  const int *glist; const int *gcount; const float *gw; const int *fmt;
  const int64_t *tab; const int *kb; int ns;            // tab [9][ns]: g tr/suh/svh, u tr/suh/svh, d tr/suh/svh; kb [3][ns]
  half *tsg, *tsu, *tig, *tiu; int conc; float lim; int *locks;
};

__device__ __forceinline__ void had4(float &h0, float &h1, float &h2, float &h3, int t) {
  float s0 = h0 + h1, d0 = h0 - h1, s1 = h2 + h3, d1 = h2 - h3;
  h0 = s0 + s1; h1 = d0 + d1; h2 = s0 - s1; h3 = d0 - d1;
  shuffle_had_f4x32(h0, h1, h2, h3, t);
}

// out = H128(x * suh) / sqrt(128), x bf16 -> half (one warp, 128 values)
__device__ __forceinline__ void had_bf_in(const __nv_bfloat16 *in, half *out, const half *suh) {
  int t = threadIdx.x & 31;
  bfloat164 b = ((const bfloat164 *)in)[t];
  half4 s = ((const half4 *)suh)[t];
  float h0 = __low2float(b.x) * __low2float(s.x), h1 = __high2float(b.x) * __high2float(s.x);
  float h2 = __low2float(b.y) * __low2float(s.y), h3 = __high2float(b.y) * __high2float(s.y);
  had4(h0, h1, h2, h3, t);
  ((half4 *)out)[t] = half4(__floats2half2_rn(h0 * RSC, h1 * RSC), __floats2half2_rn(h2 * RSC, h3 * RSC));
}

// gate/up output transform + GLM clamped SiLU + down input transform, fp32 math (one warp, 128 values)
__device__ __forceinline__ void had_guad(const half *ig, const half *iu, half *out, const half *svg, const half *svu,
                                         const half *sud, float lim) {
  int t = threadIdx.x & 31;
  half4 vg = ((const half4 *)ig)[t], vu = ((const half4 *)iu)[t];
  float g0 = __low2float(vg.x), g1 = __high2float(vg.x), g2 = __low2float(vg.y), g3 = __high2float(vg.y);
  float u0 = __low2float(vu.x), u1 = __high2float(vu.x), u2 = __low2float(vu.y), u3 = __high2float(vu.y);
  had4(g0, g1, g2, g3, t); had4(u0, u1, u2, u3, t);
  half4 sg = ((const half4 *)svg)[t], su = ((const half4 *)svu)[t], sd = ((const half4 *)sud)[t];
  float g[4] = {g0 * RSC * __low2float(sg.x), g1 * RSC * __high2float(sg.x), g2 * RSC * __low2float(sg.y), g3 * RSC * __high2float(sg.y)};
  float u[4] = {u0 * RSC * __low2float(su.x), u1 * RSC * __high2float(su.x), u2 * RSC * __low2float(su.y), u3 * RSC * __high2float(su.y)};
  float d[4] = {__low2float(sd.x), __high2float(sd.x), __low2float(sd.y), __high2float(sd.y)};
  float a[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float gg = g[i], uu = u[i];
    if (lim > 0.f) { gg = fminf(gg, lim); uu = fminf(fmaxf(uu, -lim), lim); }
    a[i] = gg / (1.f + __expf(-gg)) * uu * d[i];
  }
  had4(a[0], a[1], a[2], a[3], t);
  ((half4 *)out)[t] = half4(__floats2half2_rn(a[0] * RSC, a[1] * RSC), __floats2half2_rn(a[2] * RSC, a[3] * RSC));
}

// y += w * svh * H128(in) / sqrt(128) (atomic, coalesced through shared memory)
__device__ __forceinline__ void had_d_out(const half *in, float *out, const half *svh, float sc) {
  int t = threadIdx.x & 31;
  half4 v = ((const half4 *)in)[t];
  float h0 = __low2float(v.x), h1 = __high2float(v.x), h2 = __low2float(v.y), h3 = __high2float(v.y);
  had4(h0, h1, h2, h3, t);
  half4 s = ((const half4 *)svh)[t];
  extern __shared__ float temp_shared[];
  float *sh = temp_shared + (threadIdx.x / 32) * 128;
  sh[t * 4 + 0] = h0 * sc * __low2float(s.x); sh[t * 4 + 1] = h1 * sc * __high2float(s.x);
  sh[t * 4 + 2] = h2 * sc * __low2float(s.y); sh[t * 4 + 3] = h3 * sc * __high2float(s.y);
  __syncwarp();
  atomicAdd(out + 0 + t, sh[0 + t]); atomicAdd(out + 32 + t, sh[32 + t]);
  atomicAdd(out + 64 + t, sh[64 + t]); atomicAdd(out + 96 + t, sh[96 + t]);
  __syncwarp();
}

// one non-inlined instance per bitrate: each gets the full register budget (a runtime switch over inlined instances
// spills heavily on sm_121, as the stock runtime-K exllamav3 MoE instance does)
template <int bits>
__device__ __noinline__ void xgemm_b(const half *A, const uint16_t *B, half *C, int m, int k, int n, int *locks) {
  exl3_gemm_kernel_inner<bits, false, 1, MOE_TILESIZE_M, MOE_TILESIZE_K, XTN, MOE_SH_STAGES, MOE_FRAG_STAGES, false>(A, B, C, m, k, n, locks, nullptr);
}

__device__ __forceinline__ void xgemm(const half *A, const uint16_t *B, half *C, int m, int k, int n, int K, int *locks) {
  if (K == 4) xgemm_b<4>(A, B, C, m, k, n, locks);
  else if (K == 3) xgemm_b<3>(A, B, C, m, k, n, locks);
  else if (K == 2) xgemm_b<2>(A, B, C, m, k, n, locks);
  else __trap();
}

template <int SPE>
__global__ __launch_bounds__(XTHREADS, 1) void hf_exl3_moe_kernel(XArgs a) {
  if (*a.fmt != 1) return;
  const int group_idx = blockIdx.z;
  const int warp_id = threadIdx.x / 32;
  const int warps_per_block = XTHREADS / 32;
  const int warps_per_group = SPE * warps_per_block;
  const int warp_idx0 = blockIdx.x * warps_per_block + warp_id;
  half *tsg = a.tsg + (size_t)group_idx * XMAXT * XH, *tsu = a.tsu + (size_t)group_idx * XMAXT * XH;
  half *tig = a.tig + (size_t)group_idx * XMAXT * XI, *tiu = a.tiu + (size_t)group_idx * XMAXT * XI;
  int *bar = a.locks + X_MAX_TILES_C;
  int *locks = a.locks + group_idx * (XH / 128);
  const int T = a.T, ns = a.ns;
  const int ng = *a.gcount;
  for (int g = group_idx; g < ng; g += a.conc) {
    const int s = a.glist[g];
    const uint16_t *gtr = (const uint16_t *)a.tab[0 * ns + s], *utr = (const uint16_t *)a.tab[3 * ns + s], *dtr = (const uint16_t *)a.tab[6 * ns + s];
    const half *gsu = (const half *)a.tab[1 * ns + s], *gsv = (const half *)a.tab[2 * ns + s];
    const half *usu = (const half *)a.tab[4 * ns + s], *usv = (const half *)a.tab[5 * ns + s];
    const half *dsu = (const half *)a.tab[7 * ns + s], *dsv = (const half *)a.tab[8 * ns + s];
    const int Kg = a.kb[s], Ku = a.kb[ns + s], Kd = a.kb[2 * ns + s];
    {   // gather + input transform for gate and up
      const int wpt = XH / 128, tw = T * wpt;
      for (int w = warp_idx0; w < tw; w += warps_per_group) {
        int tok = w / wpt, off = w % wpt;
        const __nv_bfloat16 *ip = a.x + (size_t)tok * XH + off * 128;
        had_bf_in(ip, tsg + 128 * w, gsu + 128 * off);
        had_bf_in(ip, tsu + 128 * w, usu + 128 * off);
      }
      group_barrier(group_idx, SPE, bar);
    }
    xgemm(tsg, gtr, tig, T, XH, XI, Kg, locks);
    xgemm(tsu, utr, tiu, T, XH, XI, Ku, locks);
    group_barrier(group_idx, SPE, bar);
    {
      const int wpt = XI / 128, tw = T * wpt;
      for (int w = warp_idx0; w < tw; w += warps_per_group) {
        int off = w % wpt;
        had_guad(tig + 128 * w, tiu + 128 * w, tig + 128 * w, gsv + 128 * off, usv + 128 * off, dsu + 128 * off, a.lim);
      }
      group_barrier(group_idx, SPE, bar);
    }
    xgemm(tig, dtr, tsg, T, XI, XH, Kd, locks);
    group_barrier(group_idx, SPE, bar);
    {
      const int wpt = XH / 128, tw = T * wpt;
      for (int w = warp_idx0; w < tw; w += warps_per_group) {
        int tok = w / wpt, off = w % wpt;
        float wt = a.gw[g * XMAXT + tok];
        if (wt == 0.f) continue;
        had_d_out(tsg + 128 * w, a.y + (size_t)tok * XH + off * 128, dsv + 128 * off, RSC * wt);
      }
      group_barrier(group_idx, SPE, bar);
    }
  }
}

typedef void (*xkern_t)(XArgs);
static xkern_t xkern(int spe) {
  switch (spe) {
    case 2: return hf_exl3_moe_kernel<2>;
    case 3: return hf_exl3_moe_kernel<3>;
    case 4: return hf_exl3_moe_kernel<4>;
    case 6: return hf_exl3_moe_kernel<6>;
    case 8: return hf_exl3_moe_kernel<8>;
    case 12: return hf_exl3_moe_kernel<12>;
    case 16: return hf_exl3_moe_kernel<16>;
    default: throw std::runtime_error("spe must be 2, 3, 4, 6, 8, 12 or 16");
  }
}

