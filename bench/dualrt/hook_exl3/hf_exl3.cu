// Portions adapted from exllamav3 (Copyright (c) 2025 Turboderp, MIT License; see exl3v3/LICENSE).
// Modifications Copyright 2026 Whitebad Labs, SPDX-License-Identifier: Apache-2.0
// HeteroFlash 2026-11-19: EXL3 (exllamav3 trellis, mcg codebook, K = 3 or 4 per tensor) routed experts for the GPU
// share of a split MoE layer ("two weight sets": the GPU computes its resident experts from EXL3 3.5 bpw bytes, the
// workstation CPU keeps Q4_K). Adapted from exllamav3 (turboderp, MIT; commit c5d9c65, quant/exl3_moe_kernel.cuh):
//   * expert list from the in-graph assign kernel (glist/gcount on the device), every window token through each GPU
//     expert with its routing weight gw[g * 16 + t] (0 = not routed: output skipped), as the Q4_K kernel does;
//   * per-slot bitrate (K table on the device) for gate / up / down, since this checkpoint mixes K3 and K4 per tensor;
//   * bf16 input, fp32 output accumulated (atomic) into y, which the gated Q4_K kernel has already zeroed;
//   * GLM-5.3 activation: gate clamped to <= limit BEFORE SiLU, up clamped to [-limit, limit] (matches hf_drt.cu q4k);
//   * run-time format gate fmt[0] (1 = this kernel computes, 0 = return at once) so CUDA graphs capture both paths;
//   * SPE (threadblocks per expert) is a template parameter; groups = num_sms / SPE experts run concurrently.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "hf_exl3_kernel.cuh"

int64_t num_sms() {
  int dev; cudaGetDevice(&dev); int n; cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); return n;
}

// y [T, 4096] fp32 += GPU-expert part from EXL3 weights (y must already be zeroed / hold the other partial).
// x [T, 4096] bf16 (T <= 16); tsg/tsu [conc, 16, 4096] fp16; tig/tiu [conc, 16, 2048] fp16; locks int32 zeros [1M + 2048].
void exl3_moe_hf(torch::Tensor x, torch::Tensor glist, torch::Tensor gcount, torch::Tensor gw, torch::Tensor fmt,
                 torch::Tensor tab, torch::Tensor kb, torch::Tensor tsg, torch::Tensor tsu, torch::Tensor tig, torch::Tensor tiu,
                 torch::Tensor locks, torch::Tensor y, int64_t spe, double lim) {
  int T = (int)x.size(0);
  TORCH_CHECK(T >= 1 && T <= XMAXT && x.size(1) == XH && x.scalar_type() == at::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(y.scalar_type() == at::kFloat && y.is_contiguous() && y.numel() >= (int64_t)T * XH);
  TORCH_CHECK(tab.scalar_type() == at::kLong && tab.dim() == 2 && tab.size(0) == 9 && kb.scalar_type() == at::kInt && kb.size(1) == tab.size(1));
  TORCH_CHECK(tsg.scalar_type() == at::kHalf && tsg.size(1) == XMAXT && tsg.size(2) == XH && tig.size(2) == XI);
  TORCH_CHECK(locks.scalar_type() == at::kInt && locks.numel() >= X_MAX_TILES_C + 2 * X_NBAR);
  int conc = (int)tsg.size(0);
  TORCH_CHECK(conc * spe <= num_sms(), "conc * spe exceeds the SM count (persistent kernel needs co-resident blocks)");
  TORCH_CHECK(conc <= X_NBAR, "too many groups");
  xkern_t k = xkern((int)spe);
  static xkern_t attr_done[32] = {};
  bool seen = false;
  for (int i = 0; i < 32 && attr_done[i]; i++) if (attr_done[i] == k) seen = true;
  if (!seen) {
    cudaFuncSetAttribute((const void *)k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX);
    for (int i = 0; i < 32; i++) if (!attr_done[i]) { attr_done[i] = k; break; }
  }
  XArgs a;
  a.x = (const __nv_bfloat16 *)x.data_ptr(); a.y = y.data_ptr<float>(); a.T = T;
  a.glist = glist.data_ptr<int>(); a.gcount = gcount.data_ptr<int>(); a.gw = gw.data_ptr<float>(); a.fmt = fmt.data_ptr<int>();
  a.tab = tab.data_ptr<int64_t>(); a.kb = kb.data_ptr<int>(); a.ns = (int)tab.size(1);
  a.tsg = (half *)tsg.data_ptr(); a.tsu = (half *)tsu.data_ptr(); a.tig = (half *)tig.data_ptr(); a.tiu = (half *)tiu.data_ptr();
  a.conc = conc; a.lim = (float)lim; a.locks = locks.data_ptr<int>();
  k<<<dim3((unsigned)spe, 1, (unsigned)conc), XTHREADS, SMEM_MAX, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("exl3_moe_hf", &exl3_moe_hf);
  m.def("num_sms", &num_sms);
}
