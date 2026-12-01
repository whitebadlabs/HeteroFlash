# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
import sys
p = sys.argv[1]; s = open(p).read()   # applied to the v1 file
# gate/up: also write per-32-row partial sums of h (hsum) for the down kernel; block = exactly one 32-row chunk
old = """  if (lane < T) {
    float gv = 0.f, uv = 0.f;
#pragma unroll
    for (int t = 0; t < T; t++) if (t == lane) { gv = ag[t]; uv = au[t]; }
    gv = fminf(gv, 10.f); uv = fminf(fmaxf(uv, -10.f), 10.f);
    h[((size_t)g * KT + lane) * TNMAX + row] = gv / (1.f + __expf(-gv)) * uv;
  }
}"""
assert s.count(old) == 1
s = s.replace(old, """  __shared__ float hrow[GU_ROWS][KT];
  if (lane < T) {
    float gv = 0.f, uv = 0.f;
#pragma unroll
    for (int t = 0; t < T; t++) if (t == lane) { gv = ag[t]; uv = au[t]; }
    gv = fminf(gv, 10.f); uv = fminf(fmaxf(uv, -10.f), 10.f);
    const float hv = gv / (1.f + __expf(-gv)) * uv;
    h[((size_t)g * KT + lane) * TNMAX + row] = hv;
    hrow[warp][lane] = hv;
  }
  __syncthreads();
  if (threadIdx.x < T) {           // hsum[g][t][chunk] (chunk = blockIdx.x), same summation order as the v1 shared-memory sum
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < GU_ROWS; k++) sum += hrow[k][threadIdx.x];
    h[(size_t)MAXGI * KT * TNMAX + ((size_t)g * KT + threadIdx.x) * (TNMAX / 32) + blockIdx.x] = sum;
  }
}""")
a = s.index("// down + bias + weighted sum over the trunc experts")
b = s.index("template <int T>\nstatic void launch_tr")
s = s[:a] + r'''// down + bias + weighted sum over the trunc experts, ADDED to y. grid (HMB_H / (2*DN_WARPS)), block 32*DN_WARPS (2 rows per warp).
// 2026-11-23 v3: no shared-memory staging and no block syncs: h and its 32-row sums (written by the gate/up kernel) are read
// from global memory (L1/L2-resident, 4 KB per expert); v1 synced per expert and reached only 56 GB/s on 144 B rows.
template <int T>
__global__ void __launch_bounds__(512) tr_down_kernel(const float *h, const int *ilist, const int *icount, const float *iw, int t0,
                                                      const unsigned long long *tp, float *y) {
  const int ng = *icount;
  if (ng == 0) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned long long *td = (const unsigned long long *)tp[2];
  const int *tn = (const int *)tp[4];
  const float *tb = (const float *)tp[5];
  const float *hsum = h + (size_t)MAXGI * KT * TNMAX;
  float acc[2][T];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int t = 0; t < T; t++) acc[r][t] = 0.f;
  for (int g = 0; g < ng; g++) {
    const int s = ilist[g];
    const int n = tn[s];
    const uint8_t *Dp = (const uint8_t *)td[s];
    const float *he = h + (size_t)g * KT * TNMAX; const float *hse = hsum + (size_t)g * KT * (TNMAX / 32);
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = blockIdx.x * (2 * DN_WARPS) + warp * 2 + r;
      float part[T];
#pragma unroll
      for (int t = 0; t < T; t++) part[t] = 0.f;
      if (n == 256) q4k_row_lane<T, 1>(Dp + (size_t)row * BQ4, he, TNMAX, hse, TNMAX / 32, lane, part);
      else q4k_row_lane<T, 2>(Dp + (size_t)row * 2 * BQ4, he, TNMAX, hse, TNMAX / 32, lane, part);
      if (lane == 0) {
        const float bv = tb[(size_t)s * HMB_H + row];
#pragma unroll
        for (int t = 0; t < T; t++) part[t] += bv;
      }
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

''' + s[b:]
old = "sm2 = (size_t)T * TNMAX * 4 + (size_t)T * (TNMAX / 32) * 4;"
assert s.count(old) == 1
s = s.replace(old, "sm2 = 0;")
s = s.replace("""    cudaFuncSetAttribute(tr_down_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2);\n""", "")
s = s.replace("hbuf >= MAXGI*KT*TNMAX floats.", "hbuf >= MAXGI*KT*TNMAX*(1 + 1/32) floats (h, then its 32-row sums).")
s = s.replace("TORCH_CHECK(hbuf.numel() >= (int64_t)MAXGI * KT * TNMAX &&", "TORCH_CHECK(hbuf.numel() >= (int64_t)MAXGI * KT * TNMAX * 33 / 32 &&")
open(p, "w").write(s); print("ok")
