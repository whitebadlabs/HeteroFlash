// Copyright 2026 Whitebad Labs
// SPDX-License-Identifier: Apache-2.0
// 2026-11-20 HeteroFlash IQ2 tier (hook_iq2t): weak routed picks computed from IQ2_XXS expert copies on the Spark GPU.
// Included by hf_drt.cu (needs HMB_*, NEXP, MAXG, KT, QK, GU_ROWS, DN_WARPS, gate_ptr).
//
// tier kernel (decode windows T <= HMB_MAXT, one block; replaces drop_win + assign): per pick, rank by weight (ties by slot)
//   class 0 core      rank < K and w >= tau * sum                                       -> exact (Q4_K, GPU or workstation)
//   class 1 union     non-core, expert in the window's core union (prm union != 0)        -> exact, costs no extra expert read
//   class 2 resident  non-core, rank < K + D, res on, resm[e] (hot Q4_K), not in the union -> exact; forced onto the GPU list
//                     when the expert is in the GPU pool (slot_of >= 0), else (emulated residency) sent to the workstation
//   class 3 iq2       non-core, rank < K + D, iq2 on, iq2_use[e] >= 0                     -> IQ2_XXS copy on the GPU
//   class 4 mean      everything else                                                    -> mean-output stand-in (mean_sub)
//   The GPU Q4_K cap = clamp(round(a U + b), 0, R) uses the core union only (U, R as plain top-K), so the workstation gets
//   exactly the experts of plain top-K + union (plus class-2 experts only when emulated). Outputs: ids_x (classes 0-2, for
//   mb_pack), ids_m (classes 0-3; mean_sub adds w * mean[e] where ids_o >= 0 and ids_m < 0), remote / glist / gcount / gw
//   (Q4_K, as assign), ilist / icount / iw (IQ2 pool slots), stats [calls, U, GPU Q4_K experts (cap + forced), R,
//   forced class-2 experts, IQ2 experts, mean picks, workstation experts].
//   prm = [tau, renorm (ignored, must be 0), union, D, res, iq2] (device floats: run-time switches under CUDA graphs).
// IQ2_XXS kernels: ggml block_iq2_xxs (66 B / 256 values: fp16 d, 8 x {4 grid bytes, 4 bytes = 4 x 7 sign bits + 4-bit
//   scale}), value = d * (0.5 + s) / 4 * grid[j] * sign; the checkpoint's bytes ([rows, nblk, 66], packing ggml).
//   Lane mapping: a warp step covers 4 sub-blocks (128 values); lane l -> sub-block l/8, 4 values at 4*(l%8): x reads of
//   each 8-lane phase are 32 contiguous floats (bank-conflict free, as the Q4_K kernel). Activations fp32; clamped SiLU.
//   y += (adds to the Q4_K kernel's output). Both kernels read icount on the device and exit early (graph-safe, no-op at 0).
#include "iq2_grid.h"
#define MAXGI 32
#define IQ2B 66

__global__ void tier_kernel(const int64_t *ids64, const int *ids32, const float *w, int T, const int *kmax, int layer, const float *prm,
                            const int *slot_of, const int *resm, const int *iq2_use, const float *ab, int mode,
                            int64_t *x64, int *x32, int64_t *m64, int *m32, bool *remote, int *glist, int *gcount, float *gw,
                            int *ilist, int *icount, float *iw, long long *stats) {
  __shared__ int pcore[NEXP], wres[NEXP], need2[NEXP], gidx[NEXP];
  __shared__ unsigned char cls[HMB_MAXT * HMB_K];
  __shared__ int s_mean;
  const int K = kmax[layer]; const float tau = prm[0]; const bool uni = prm[2] != 0.f; const int D = (int)prm[3];
  const bool res_on = prm[4] != 0.f, iq2_on = prm[5] != 0.f;
  const float a = ab[0], b = ab[1];
  const int tid = threadIdx.x;
  for (int e = tid; e < NEXP; e += blockDim.x) { pcore[e] = 0; wres[e] = 0; need2[e] = 0; gidx[e] = -1; }
  if (tid == 0) s_mean = 0;
  __syncthreads();
  if (tid < T) {
    float wv[HMB_K], tot = 0.f;
    for (int i = 0; i < HMB_K; i++) { wv[i] = w[tid * HMB_K + i]; tot += wv[i]; }
    for (int i = 0; i < HMB_K; i++) {
      int r = 0;
      for (int j = 0; j < HMB_K; j++) r += (wv[j] > wv[i]) || (wv[j] == wv[i] && j < i);
      const int k = tid * HMB_K + i;
      const long long e = ids64 ? ids64[k] : (long long)ids32[k];
      unsigned char c;
      if (e < 0 || e >= NEXP) c = 6;
      else if (r < K && wv[i] >= tau * tot) { c = 0; pcore[e] = 1; }
      else c = (r < K + D) ? 5 : 4;
      cls[k] = c;
    }
  }
  __syncthreads();
  if (tid < T) {
    for (int i = 0; i < HMB_K; i++) {
      const int k = tid * HMB_K + i; unsigned char c = cls[k];
      if (c != 4 && c != 5) continue;
      const int e = (int)(ids64 ? ids64[k] : (long long)ids32[k]);
      if (uni && pcore[e]) c = 1;
      else if (c == 5 && res_on && resm[e] && !pcore[e]) { c = 2; wres[e] = 1; }
      else if (c == 5 && iq2_on && iq2_use[e] >= 0) { c = 3; need2[e] = 1; }
      else c = 4;
      cls[k] = c;
    }
  }
  __syncthreads();
  __shared__ int s_U, s_cap, s_R, s_nf, s_ni, s_ncpu;
  if (tid == 0) {
    int U = 0, R = 0;
    for (int e = 0; e < NEXP; e++) if (pcore[e]) { U++; if (slot_of[e] >= 0) R++; }
    int cap;
    if (mode == 0) cap = 0;
    else if (mode == 2) cap = R;
    else { float c = a * (float)U + b; cap = c <= 0.f ? 0 : (int)(c + 0.5f); if (cap > R) cap = R; }
    if (cap > MAXG) cap = MAXG;
    int ng = 0;
    for (int e = 0; e < NEXP && ng < cap; e++) if (pcore[e] && slot_of[e] >= 0) { gidx[e] = ng; glist[ng++] = slot_of[e]; }
    int nf = 0;
    for (int e = 0; e < NEXP && ng < MAXG; e++) if (wres[e] && slot_of[e] >= 0) { gidx[e] = ng; glist[ng++] = slot_of[e]; nf++; }
    int ni = 0;
    for (int e = 0; e < NEXP; e++) if (need2[e]) { if (ni < MAXGI) { need2[e] = ni + 1; ilist[ni++] = iq2_use[e]; } else need2[e] = -1; }
    int ncpu = 0;
    for (int e = 0; e < NEXP; e++) if ((pcore[e] || wres[e]) && gidx[e] < 0) ncpu++;
    *gcount = ng; *icount = ni;
    s_U = U; s_cap = ng; s_R = R; s_nf = nf; s_ni = ni; s_ncpu = ncpu;
  }
  for (int i = tid; i < MAXG * HMB_MAXT; i += blockDim.x) gw[i] = 0.f;
  for (int i = tid; i < MAXGI * HMB_MAXT; i += blockDim.x) iw[i] = 0.f;
  __syncthreads();
  for (int e = tid; e < NEXP; e += blockDim.x) remote[e] = gidx[e] < 0;
  for (int k = tid; k < T * HMB_K; k += blockDim.x) {
    const int t = k / HMB_K; const unsigned char c = cls[k];
    const long long e = ids64 ? ids64[k] : (long long)ids32[k];
    long long xo = -1, mo = -1;
    if (c <= 2) { xo = e; mo = e; const int g = gidx[e]; if (g >= 0) gw[g * HMB_MAXT + t] = w[k]; }
    else if (c == 3) { const int q = need2[e]; if (q > 0) { iw[(q - 1) * HMB_MAXT + t] = w[k]; mo = e; } else atomicAdd(&s_mean, 1); }
    else if (c == 4) atomicAdd(&s_mean, 1);
    if (x64) { x64[k] = xo; m64[k] = mo; } else { x32[k] = (int)xo; m32[k] = (int)mo; }
  }
  __syncthreads();
  if (tid == 0 && stats) {
    unsigned long long v[8] = {1ull, (unsigned long long)s_U, (unsigned long long)s_cap, (unsigned long long)s_R, (unsigned long long)s_nf,
                               (unsigned long long)s_ni, (unsigned long long)s_mean, (unsigned long long)s_ncpu};
    for (int i = 0; i < 8; i++) atomicAdd((unsigned long long *)&stats[i], v[i]);
  }
}

void tier(torch::Tensor ids, torch::Tensor w, torch::Tensor kmax, int64_t layer, torch::Tensor prm, torch::Tensor slot_of, torch::Tensor resm,
          torch::Tensor iq2_use, torch::Tensor ab, int64_t mode, torch::Tensor ids_x, torch::Tensor ids_m, torch::Tensor remote,
          torch::Tensor glist, torch::Tensor gcount, torch::Tensor gw, torch::Tensor ilist, torch::Tensor icount, torch::Tensor iw,
          torch::Tensor stats) {
  const int T = (int)ids.size(0);
  TORCH_CHECK(T <= HMB_MAXT && ids.size(1) == HMB_K && ids.is_contiguous() && w.is_contiguous() && w.scalar_type() == at::kFloat);
  TORCH_CHECK(ids_x.scalar_type() == ids.scalar_type() && ids_m.scalar_type() == ids.scalar_type() && prm.numel() >= 6);
  TORCH_CHECK(resm.scalar_type() == at::kInt && iq2_use.scalar_type() == at::kInt && slot_of.scalar_type() == at::kInt);
  TORCH_CHECK(stats.numel() == 0 || stats.numel() >= 8);
  const bool is64 = ids.scalar_type() == at::kLong;
  tier_kernel<<<1, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      is64 ? ids.data_ptr<int64_t>() : nullptr, is64 ? nullptr : ids.data_ptr<int>(), w.data_ptr<float>(), T, kmax.data_ptr<int>(), (int)layer,
      prm.data_ptr<float>(), slot_of.data_ptr<int>(), resm.data_ptr<int>(), iq2_use.data_ptr<int>(), ab.data_ptr<float>(), (int)mode,
      is64 ? ids_x.data_ptr<int64_t>() : nullptr, is64 ? nullptr : ids_x.data_ptr<int>(),
      is64 ? ids_m.data_ptr<int64_t>() : nullptr, is64 ? nullptr : ids_m.data_ptr<int>(),
      remote.data_ptr<bool>(), glist.data_ptr<int>(), gcount.data_ptr<int>(), gw.data_ptr<float>(),
      ilist.data_ptr<int>(), icount.data_ptr<int>(), iw.data_ptr<float>(), stats.numel() ? (long long *)stats.data_ptr<int64_t>() : nullptr);
}

// ------------------------------------------------------------------------------------------------ IQ2_XXS expert kernels
__device__ __forceinline__ void iq2_load_grid(uint2 *grid) {
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    const unsigned long long v = iq2xxs_grid_c[i];
    grid[i] = make_uint2((unsigned)(v & 0xffffffffull), (unsigned)(v >> 32));
  }
}

template <int T, int NB>
__device__ __forceinline__ void iq2_row_lane(const uint8_t *row, const float *xs, int ld, int lane, const uint2 *grid, float *acc) {
  const int sbl = lane >> 3, o = (lane & 7) * 4, g = (lane & 7) >> 1, p = lane & 1;
#pragma unroll 4
  for (int it = 0; it < NB * 2; it++) {
    const int bk = it >> 1, sb = (it & 1) * 4 + sbl;
    const uint8_t *bp = row + (size_t)bk * IQ2B;
    const float d = __half2float(*(const __half *)bp);
    const uint8_t *q = bp + 2 + sb * 8;
    const uint32_t gi = q[g];
    const uint32_t aux = (uint32_t)(*(const uint16_t *)(q + 4)) | ((uint32_t)(*(const uint16_t *)(q + 6)) << 16);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
    const uint2 gv = grid[gi];
    const uint32_t mag = p ? gv.y : gv.x;
    const uint32_t s7 = (aux >> (7 * g)) & 127u;
    const uint32_t sg = (s7 | ((uint32_t)(__popc(s7) & 1) << 7)) >> (4 * p);
    float m0 = (float)(mag & 255u), m1 = (float)((mag >> 8) & 255u), m2 = (float)((mag >> 16) & 255u), m3 = (float)(mag >> 24);
    m0 = (sg & 1u) ? -m0 : m0; m1 = (sg & 2u) ? -m1 : m1; m2 = (sg & 4u) ? -m2 : m2; m3 = (sg & 8u) ? -m3 : m3;
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float4 xa = *(const float4 *)(xs + (size_t)t * ld + bk * QK + sb * 32 + o);
      acc[t] += db * (m0 * xa.x + m1 * xa.y + m2 * xa.z + m3 * xa.w);
    }
  }
}

// gate/up + clamped SiLU. grid (HMB_I / GU_ROWS, MAXGI), block 32*GU_ROWS. h: [MAXGI, KT, I] fp32.
template <int T>
__global__ void __launch_bounds__(1024) iq2_gate_up_kernel(const __nv_bfloat16 *x, const int *ilist, const int *icount,
                                                          const unsigned long long *iptrs, float *h) {
  const int g = blockIdx.y;
  if (g >= *icount) return;
  extern __shared__ float sm[];
  float *xs = sm;
  uint2 *grid = (uint2 *)(sm + T * HMB_H);
  for (int i = threadIdx.x; i < T * HMB_H; i += blockDim.x) xs[i] = __bfloat162float(x[i]);
  iq2_load_grid(grid);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * GU_ROWS + warp;
  const size_t slot = (size_t)ilist[g];
  const size_t rb = (size_t)(HMB_H / QK) * IQ2B;
  float ag[T], au[T];
#pragma unroll
  for (int t = 0; t < T; t++) { ag[t] = 0.f; au[t] = 0.f; }
  iq2_row_lane<T, HMB_H / QK>((const uint8_t *)iptrs[0] + (slot * HMB_I + row) * rb, xs, HMB_H, lane, grid, ag);
  iq2_row_lane<T, HMB_H / QK>((const uint8_t *)iptrs[1] + (slot * HMB_I + row) * rb, xs, HMB_H, lane, grid, au);
#pragma unroll
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ag[t] += __shfl_xor_sync(0xffffffff, ag[t], o); au[t] += __shfl_xor_sync(0xffffffff, au[t], o); }
  }
  if (lane < T) {
    float gv = 0.f, uv = 0.f;
#pragma unroll
    for (int t = 0; t < T; t++) if (t == lane) { gv = ag[t]; uv = au[t]; }
    gv = fminf(gv, 10.f); uv = fminf(fmaxf(uv, -10.f), 10.f);
    h[((size_t)g * KT + lane) * HMB_I + row] = gv / (1.f + __expf(-gv)) * uv;
  }
}

// down + weighted sum over the IQ2 experts, ADDED to y. grid (HMB_H / (2*DN_WARPS)), block 32*DN_WARPS (2 rows per warp).
template <int T>
__global__ void __launch_bounds__(512) iq2_down_kernel(const float *h, const int *ilist, const int *icount, const float *iw, int t0,
                                                       const unsigned long long *iptrs, float *y) {
  const int ng = *icount;
  if (ng == 0) return;
  extern __shared__ float sm[];
  float *hs = sm;
  uint2 *grid = (uint2 *)(sm + T * HMB_I);
  iq2_load_grid(grid);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t rb = (size_t)(HMB_I / QK) * IQ2B;
  const uint8_t *Dp = (const uint8_t *)iptrs[2];
  float acc[2][T];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int t = 0; t < T; t++) acc[r][t] = 0.f;
  for (int g = 0; g < ng; g++) {
    __syncthreads();
    for (int i = threadIdx.x; i < T * HMB_I; i += blockDim.x) hs[i] = h[((size_t)g * KT + i / HMB_I) * HMB_I + (i % HMB_I)];
    __syncthreads();
    const size_t slot = (size_t)ilist[g];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = blockIdx.x * (2 * DN_WARPS) + warp * 2 + r;
      float part[T];
#pragma unroll
      for (int t = 0; t < T; t++) part[t] = 0.f;
      iq2_row_lane<T, HMB_I / QK>(Dp + (slot * HMB_H + row) * rb, hs, HMB_I, lane, grid, part);
#pragma unroll
      for (int t = 0; t < T; t++) acc[r][t] += iw[g * HMB_MAXT + t0 + t] * part[t];
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
#pragma unroll
    for (int t = 0; t < T; t++) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc[r][t] += __shfl_xor_sync(0xffffffff, acc[r][t], o);
    }
    const int row = blockIdx.x * (2 * DN_WARPS) + warp * 2 + r;
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < T; t++) y[(size_t)t * HMB_H + row] += acc[r][t];
    }
  }
}

template <int T>
static void launch_iq2(const __nv_bfloat16 *x, const int *il, const int *ic, const float *iw, int t0, const unsigned long long *pp,
                       float *h, float *y, cudaStream_t st) {
  const size_t sm1 = (size_t)T * HMB_H * 4 + 256 * 8, sm2 = (size_t)T * HMB_I * 4 + 256 * 8;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(iq2_gate_up_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1);
    cudaFuncSetAttribute(iq2_down_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2);
    attr = true;
  }
  iq2_gate_up_kernel<T><<<dim3(HMB_I / GU_ROWS, MAXGI), 32 * GU_ROWS, sm1, st>>>(x, il, ic, pp, h);
  iq2_down_kernel<T><<<HMB_H / (2 * DN_WARPS), 32 * DN_WARPS, sm2, st>>>(h, il, ic, iw, t0, pp, y);
}

// y[T, H] fp32 += IQ2-expert part. iptrs: int64 device tensor [3] = base addresses of the IQ2 G, U, D pools
// (rows [2048, 16, 66] / [4096, 8, 66] per expert slot). hbuf: >= MAXGI * KT * I floats.
void iq2_moe(torch::Tensor x, torch::Tensor ilist, torch::Tensor icount, torch::Tensor iw, torch::Tensor iptrs, torch::Tensor hbuf,
             torch::Tensor y) {
  const int T = (int)x.size(0);
  TORCH_CHECK(T <= HMB_MAXT && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && y.scalar_type() == at::kFloat && y.is_contiguous());
  TORCH_CHECK(hbuf.numel() >= (int64_t)MAXGI * KT * HMB_I && iw.numel() >= (int64_t)MAXGI * HMB_MAXT);
  auto st = at::cuda::getCurrentCUDAStream();
  const __nv_bfloat16 *xp = (const __nv_bfloat16 *)x.data_ptr();
  for (int t0 = 0; t0 < T; t0 += KT) {
    const int n = std::min(KT, T - t0);
    const __nv_bfloat16 *xc = xp + (size_t)t0 * HMB_H; float *yc = y.data_ptr<float>() + (size_t)t0 * HMB_H;
    const int *il = ilist.data_ptr<int>(), *ic = icount.data_ptr<int>(); const float *w = iw.data_ptr<float>();
    const unsigned long long *pp = (const unsigned long long *)iptrs.data_ptr<int64_t>(); float *hp = hbuf.data_ptr<float>();
    switch (n) {
      case 1: launch_iq2<1>(xc, il, ic, w, t0, pp, hp, yc, st); break;
      case 2: launch_iq2<2>(xc, il, ic, w, t0, pp, hp, yc, st); break;
      case 3: launch_iq2<3>(xc, il, ic, w, t0, pp, hp, yc, st); break;
      default: launch_iq2<4>(xc, il, ic, w, t0, pp, hp, yc, st); break;
    }
  }
}
