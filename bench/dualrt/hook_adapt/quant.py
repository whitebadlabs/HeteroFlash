# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-24 hook_gpuopt weight quantizers (torch, on device): BF16 [.., N, K] -> MXFP8 (E4M3 + E8M0 per 32) or
# ModelOpt-style NVFP4 (E2M1 + E4M3 per 16 + fp32 global scale). Returns uint8 tensors in the rgemv layouts.
import torch

def to_mxfp8(w):
    w = w.float()
    g = w.view(*w.shape[:-1], w.shape[-1] // 32, 32)
    amax = g.abs().amax(-1).clamp_min(2.0 ** -126)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (g / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(w.shape).contiguous(), (e + 127).to(torch.uint8).contiguous()

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def to_nvfp4(w):
    w = w.float()
    gsc = (w.abs().amax() / (6.0 * 448.0)).clamp_min(1e-12)
    g = w.view(*w.shape[:-1], w.shape[-1] // 16, 16)
    s = (g.abs().amax(-1) / 6.0 / gsc).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf = s.float() * gsc
    v = g / torch.where(sf > 0, sf, torch.ones_like(sf))[..., None]
    a = v.abs().clamp(max=6.0)
    lut = _E2M1.to(w.device)
    idx = (a[..., None] - lut).abs().argmin(-1)          # nearest magnitude (ties -> lower code)
    code = (idx | ((v < 0) & (idx > 0)).to(idx.dtype) << 3).to(torch.uint8).view(*w.shape[:-1], w.shape[-1])
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()
    return packed, s.view(torch.uint8).contiguous(), gsc.reshape(1).float()

def deq_mxfp8(q, s):
    v = q.view(torch.float8_e4m3fn).float().view(*q.shape[:-1], q.shape[-1] // 32, 32)
    return (v * torch.exp2(s.float() - 127)[..., None]).view(q.shape)

def deq_nvfp4(p, s, gsc):
    lo, hi = p & 0xF, p >> 4
    code = torch.stack([lo, hi], -1).view(*p.shape[:-1], p.shape[-1] * 2).long()
    lut = _E2M1.to(p.device)
    v = lut[code & 7] * torch.where((code & 8) > 0, -1.0, 1.0)
    K = v.shape[-1]
    v = v.view(*v.shape[:-1], K // 16, 16) * (s.view(torch.float8_e4m3fn).float() * gsc)[..., None]
    return v.view(*p.shape[:-1], K)
