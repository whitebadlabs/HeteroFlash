// Copyright 2026 Whitebad Labs
// SPDX-License-Identifier: Apache-2.0
// 2026-11-24 hook_gpuopt: generic decode row GEMV for T <= 4 tokens, head-batched, run-time gated.
//   out[h, t, r] = bf16( sum_k W[h][r, k] * x[h, t, k] ),  r < N, k < K
// Weight formats (row-major per head, rows of K values):
//   FMT 0 BF16           row = 2K bytes
//   FMT 1 MXFP8          row = K bytes E4M3, S row = K/32 bytes E8M0
//   FMT 2 NVFP4 (ModelOpt) row = K/2 bytes E2M1 (element 2i in the low nibble), S row = K/16 bytes E4M3, times gscale
// Mapping: 8 warps per block, each warp RW rows; per step a lane reads 16 B of a row (BF16 8 / MXFP8 16 / NVFP4 32
// values), a warp step covers 32 x that. x[h] (T x K) is staged once per block in shared memory as BF16; a lane reads its
// values in 16 B sub-chunks in a rotated order so the 8 lanes of a phase hit distinct bank groups.
// gate (device int, may be null) and want: the kernel exits unless *gate == want (CUDA-graph run-time switch).
#include <cuda_fp8.h>
#define RG_WARPS 8

__device__ __forceinline__ void rg_bf16x8(const uint4 &v, float *f) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u); }
}
// 8 E2M1 nibbles -> 8 floats * 2^-14 (exact: fp16 with the 3 magnitude bits at bit 9; the caller folds 2^14 into the scale)
__device__ __forceinline__ void rg_e2m1x8(uint32_t q, float *f) {
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t b = (q >> (8 * i)) & 0xFFu;
    const uint32_t h = ((b & 0x7u) << 9) | ((b & 0x8u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
    const float2 ff = __half22float2(*(const __half2 *)&h);
    f[2 * i] = ff.x; f[2 * i + 1] = ff.y;
  }
}
__device__ __forceinline__ void rg_e4m3x8(uint32_t lo, uint32_t hi, float *f) {
  const uint32_t w[2] = {lo, hi};
#pragma unroll
  for (int i = 0; i < 2; i++) {
    __half2_raw a = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] & 0xFFFF), __NV_E4M3);
    __half2_raw b = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] >> 16), __NV_E4M3);
    float2 fa = __half22float2(*(__half2 *)&a), fb = __half22float2(*(__half2 *)&b);
    f[4 * i] = fa.x; f[4 * i + 1] = fa.y; f[4 * i + 2] = fb.x; f[4 * i + 3] = fb.y;
  }
}
__device__ __forceinline__ float rg_e4m3(uint8_t v) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)v, __NV_E4M3);
  return __half2float(*(__half *)&h);
}
__device__ __forceinline__ uint32_t rg_sel(const uint4 &v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

template <int FMT, int T, int RW>
__global__ void __launch_bounds__(32 * RG_WARPS) rgemv_kernel(const uint8_t *__restrict__ W, const uint8_t *__restrict__ S, const float *gsc,
    int N, int K, long long w_hs, long long s_hs, const __nv_bfloat16 *__restrict__ x, long long x_hs, long long x_ts,
    __nv_bfloat16 *__restrict__ out, long long o_hs, long long o_ts, const int *gate, int want) {
  if (gate && *gate != want) return;
  constexpr int VPL = FMT == 0 ? 8 : FMT == 1 ? 16 : 32;   // values per lane per step (16 B of weights)
  constexpr int C = VPL / 8;                                 // 16 B x sub-chunks per lane per step
  constexpr int RB = FMT == 0 ? 2 : FMT == 1 ? 1 : 0;        // log2 bytes per value numerator (BF16 2 B, FP8 1 B, FP4 1/2 B)
  extern __shared__ __align__(16) unsigned char rg_sm[];
  __nv_bfloat16 *xs = (__nv_bfloat16 *)rg_sm;
  const int h = blockIdx.y;
  const __nv_bfloat16 *xh = x + h * x_hs;
  for (int i = threadIdx.x * 8; i < T * K; i += blockDim.x * 8) {
    const int t = i / K, k = i % K;
    *(uint4 *)(xs + i) = *(const uint4 *)(xh + t * x_ts + k);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * RG_WARPS + warp) * RW;
  if (r0 >= N) return;
  const float gs = FMT == 2 ? gsc[0] * 16384.f : 1.f;
  const size_t rowb = FMT == 0 ? (size_t)K * 2 : FMT == 1 ? (size_t)K : (size_t)K / 2;
  const size_t rows = FMT == 1 ? (size_t)K / 32 : FMT == 2 ? (size_t)K / 16 : 0;
  const uint8_t *Wh = W + h * w_hs; const uint8_t *Sh = S ? S + h * s_hs : nullptr;
  const int rot = lane / (8 / C);
  float acc[RW][T];
#pragma unroll
  for (int j = 0; j < RW; j++)
#pragma unroll
    for (int t = 0; t < T; t++) acc[j][t] = 0.f;
  for (int k0 = lane * VPL; k0 < K; k0 += 32 * VPL) {
    uint4 wv[RW];
#pragma unroll
    for (int j = 0; j < RW; j++) {
      const int r = min(r0 + j, N - 1);
      wv[j] = __ldg((const uint4 *)(Wh + (size_t)r * rowb + ((size_t)k0 << RB >> 1)));
    }
    float sc[RW][2];
#pragma unroll
    for (int j = 0; j < RW; j++) {
      const int r = min(r0 + j, N - 1);
      if (FMT == 1) sc[j][0] = __int_as_float(((int)Sh[(size_t)r * rows + (k0 >> 5)]) << 23);
      if (FMT == 2) { const uint16_t s2 = *(const uint16_t *)(Sh + (size_t)r * rows + (k0 >> 4));
                      sc[j][0] = rg_e4m3(s2 & 0xFF) * gs; sc[j][1] = rg_e4m3(s2 >> 8) * gs; }
    }
#pragma unroll
    for (int cc = 0; cc < C; cc++) {
      const int c = (cc + rot) & (C - 1);
      float xv[T][8];
#pragma unroll
      for (int t = 0; t < T; t++) {
        const uint4 v = *(const uint4 *)(xs + t * K + k0 + c * 8);
        rg_bf16x8(v, xv[t]);
      }
#pragma unroll
      for (int j = 0; j < RW; j++) {
        float wf[8];
        if (FMT == 0) {
          rg_bf16x8(wv[j], wf);
        } else if (FMT == 1) {
          const uint32_t lo = c == 0 ? wv[j].x : wv[j].z, hi = c == 0 ? wv[j].y : wv[j].w;
          rg_e4m3x8(lo, hi, wf);
        } else {
          rg_e2m1x8(rg_sel(wv[j], c), wf);
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
          float p = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) p = fmaf(wf[i], xv[t][i], p);
          if (FMT == 0) acc[j][t] += p;
          else if (FMT == 1) acc[j][t] = fmaf(p, sc[j][0], acc[j][t]);
          else acc[j][t] = fmaf(p, sc[j][c >> 1], acc[j][t]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < RW; j++)
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc[j][t] += __shfl_xor_sync(0xffffffff, acc[j][t], o);
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < RW; j++) {
      if (r0 + j >= N) break;
#pragma unroll
      for (int t = 0; t < T; t++) out[h * o_hs + t * o_ts + r0 + j] = __float2bfloat16(acc[j][t]);
    }
  }
}

template <int FMT, int T, int RW>
static void rg_launch(const uint8_t *W, const uint8_t *S, const float *gs, int H, int N, int K, long long w_hs, long long s_hs,
                      const __nv_bfloat16 *x, long long x_hs, long long x_ts, __nv_bfloat16 *out, long long o_hs, long long o_ts,
                      const int *gate, int want, cudaStream_t st) {
  const size_t sm = (size_t)T * K * 2;
  static int attr = 0;
  if ((size_t)attr < sm) { cudaFuncSetAttribute(rgemv_kernel<FMT, T, RW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); attr = (int)sm; }
  dim3 grid((N + RG_WARPS * RW - 1) / (RG_WARPS * RW), H);
  rgemv_kernel<FMT, T, RW><<<grid, 32 * RG_WARPS, sm, st>>>(W, S, gs, N, K, w_hs, s_hs, x, x_hs, x_ts, out, o_hs, o_ts, gate, want);
}

template <int FMT, int RW>
static void rg_dispatch_t(int T, const uint8_t *W, const uint8_t *S, const float *gs, int H, int N, int K, long long w_hs, long long s_hs,
                          const __nv_bfloat16 *x, long long x_hs, long long x_ts, __nv_bfloat16 *out, long long o_hs, long long o_ts,
                          const int *gate, int want, cudaStream_t st) {
  switch (T) {
    case 1: rg_launch<FMT, 1, RW>(W, S, gs, H, N, K, w_hs, s_hs, x, x_hs, x_ts, out, o_hs, o_ts, gate, want, st); break;
    case 2: rg_launch<FMT, 2, RW>(W, S, gs, H, N, K, w_hs, s_hs, x, x_hs, x_ts, out, o_hs, o_ts, gate, want, st); break;
    case 3: rg_launch<FMT, 3, RW>(W, S, gs, H, N, K, w_hs, s_hs, x, x_hs, x_ts, out, o_hs, o_ts, gate, want, st); break;
    case 5: rg_launch<FMT, 5, RW>(W, S, gs, H, N, K, w_hs, s_hs, x, x_hs, x_ts, out, o_hs, o_ts, gate, want, st); break;   // hook_mtp4
    default: rg_launch<FMT, 4, RW>(W, S, gs, H, N, K, w_hs, s_hs, x, x_hs, x_ts, out, o_hs, o_ts, gate, want, st); break;
  }
}

// W [H, N, rowbytes] u8; S [H, N, scalebytes] u8 (FMT 1, 2; else empty); gs float[1] (FMT 2; else empty);
// x [H, T, K] bf16 (any head/token strides, K contiguous, 16 B aligned rows); out [H, T, N] bf16 (N contiguous). 2D inputs = H 1.
// T <= 4 per launch (larger T: passes of 4 tokens). rw: rows per warp (1, 2, 4).
void rgemv(int64_t fmt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor x, torch::Tensor out, torch::Tensor gate,
           int64_t want, int64_t rw) {
  const bool b3 = x.dim() == 3;
  const int H = b3 ? (int)x.size(0) : 1, T = (int)x.size(b3 ? 1 : 0), K = (int)x.size(b3 ? 2 : 1);
  const int N = (int)out.size(b3 ? 2 : 1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && x.stride(-1) == 1 && out.stride(-1) == 1);
  TORCH_CHECK(W.scalar_type() == at::kByte && W.is_contiguous() && (W.dim() == 3 ? W.size(0) == H && W.size(1) == N : (H == 1 && W.size(0) == N)));
  TORCH_CHECK(K % (fmt == 0 ? 8 : fmt == 1 ? 32 : 32) == 0);
  const long long w_hs = (long long)W.numel() / H;
  const long long s_hs = S.numel() ? (long long)S.numel() / H : 0;
  const long long x_hs = b3 ? x.stride(0) : 0, x_ts = x.stride(b3 ? 1 : 0), o_hs = b3 ? out.stride(0) : 0, o_ts = out.stride(b3 ? 1 : 0);
  TORCH_CHECK(x_ts % 8 == 0 && x_hs % 8 == 0 && ((uintptr_t)x.data_ptr() & 15) == 0);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t *Wp = (const uint8_t *)W.data_ptr(), *Sp = S.numel() ? (const uint8_t *)S.data_ptr() : nullptr;
  const float *gp = gs.numel() ? gs.data_ptr<float>() : nullptr;
  const int *gt = gate.numel() ? gate.data_ptr<int>() : nullptr;
  for (int t0 = 0, n = 0; t0 < T; t0 += n) {
    n = (T - t0 == 5) ? 5 : std::min(4, T - t0);   // hook_mtp4: a 5-token window in one pass
    const __nv_bfloat16 *xp = (const __nv_bfloat16 *)x.data_ptr() + t0 * x_ts;
    __nv_bfloat16 *op = (__nv_bfloat16 *)out.data_ptr() + t0 * o_ts;
#define RG_CASE(F, R) rg_dispatch_t<F, R>(n, Wp, Sp, gp, H, N, K, w_hs, s_hs, xp, x_hs, x_ts, op, o_hs, o_ts, gt, (int)want, st)
    if (fmt == 0) { if (rw == 1) RG_CASE(0, 1); else if (rw == 2) RG_CASE(0, 2); else RG_CASE(0, 4); }
    else if (fmt == 1) { if (rw == 1) RG_CASE(1, 1); else if (rw == 2) RG_CASE(1, 2); else RG_CASE(1, 4); }
    else { if (rw == 1) RG_CASE(2, 1); else if (rw == 2) RG_CASE(2, 2); else RG_CASE(2, 4); }
#undef RG_CASE
  }
}
