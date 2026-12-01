// Copyright 2026 Whitebad Labs
// SPDX-License-Identifier: Apache-2.0
// 2026-11-24 hook_gpuopt: parallel phase 3 of tier_kernel (U/R count, glist, forced list, IQ2 list, CPU count).
// Same results as the thread-0 serial loops (ascending expert order everywhere): per-warp ballots + popc ranks over the
// 288 experts (one thread per expert), so each list position = number of qualifying experts with a smaller index.
// opt[0]: 0 = serial (old), 1 = parallel, 2 = verify (parallel into shadow arrays, then serial into the real outputs,
// mismatches counted in ostat[1], windows in ostat[0]).
#define TP_NW ((NEXP + 31) / 32)
struct TierRes { int U, R, cap, nf, ni, ncpu; };

__device__ __forceinline__ int tp_cap(int mode, float a, float b, int U, int R) {
  int cap;
  if (mode == 0) cap = 0;
  else if (mode == 2) cap = R;
  else { float c = a * (float)U + b; cap = c <= 0.f ? 0 : (int)(c + 0.5f); if (cap > R) cap = R; }
  if (cap > MAXG) cap = MAXG;
  return cap;
}

// all threads of the block must call; writes gidx_o[e] (pre-initialised -1), need2_io[e] (flag -> rank+1 / -1),
// glist_o, ilist_o (global or shared), result in *res (shared, valid after return).
__device__ void tier_phase3_par(const int *pcore, const int *wres, int *need2_io, int *gidx_o, const int *slot_of,
                                const int *iq2_use, int mode, float a, float b, int *glist_o, int *ilist_o, TierRes *res) {
  __shared__ int cP[TP_NW], cA[TP_NW], cB[TP_NW], cC[TP_NW], cD[TP_NW];
  const int tid = threadIdx.x, wp = tid >> 5, ln = tid & 31;
  const unsigned lt = (1u << ln) - 1u;
  const bool in = tid < NEXP;
  const int sl = in ? slot_of[tid] : -1;
  const bool P = in && pcore[tid] != 0, W = in && wres[tid] != 0;
  const bool A = P && sl >= 0, B = W && sl >= 0, C = in && need2_io[tid] != 0;
  unsigned bP = 0, bA = 0, bB = 0, bC = 0;
  if (wp < TP_NW) {
    bP = __ballot_sync(0xffffffff, P); bA = __ballot_sync(0xffffffff, A); bB = __ballot_sync(0xffffffff, B); bC = __ballot_sync(0xffffffff, C);
    if (ln == 0) { cP[wp] = __popc(bP); cA[wp] = __popc(bA); cB[wp] = __popc(bB); cC[wp] = __popc(bC); }
  }
  __syncthreads();
  int U = 0, R = 0, nB = 0, nC = 0, oA = 0, oB = 0, oC = 0;
#pragma unroll
  for (int i = 0; i < TP_NW; i++) {
    if (i < wp) { oA += cA[i]; oB += cB[i]; oC += cC[i]; }
    U += cP[i]; R += cA[i]; nB += cB[i]; nC += cC[i];
  }
  const int cap = tp_cap(mode, a, b, U, R);
  const int nf = min(nB, MAXG - cap);
  const int ni = min(nC, MAXGI);
  int g = -1;
  if (A) { const int r = oA + __popc(bA & lt); if (r < cap) { g = r; glist_o[r] = sl; } }
  if (B) { const int r = cap + oB + __popc(bB & lt); if (r < MAXG) { g = r; glist_o[r] = sl; } }
  if (in) gidx_o[tid] = g;
  if (C) { const int r = oC + __popc(bC & lt); if (r < MAXGI) { need2_io[tid] = r + 1; ilist_o[r] = iq2_use[tid]; } else need2_io[tid] = -1; }
  const bool D = (P || W) && g < 0;
  if (wp < TP_NW) { const unsigned bD = __ballot_sync(0xffffffff, D); if (ln == 0) cD[wp] = __popc(bD); }
  __syncthreads();
  if (tid == 0) {
    int ncpu = 0;
    for (int i = 0; i < TP_NW; i++) ncpu += cD[i];
    res->U = U; res->R = R; res->cap = cap + nf; res->nf = nf; res->ni = ni; res->ncpu = ncpu;
  }
  __syncthreads();
}
