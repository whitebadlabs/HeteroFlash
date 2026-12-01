# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""HeteroFlash 2026-11-19: resident EXL3 routed-expert pool for hf_exl3.cu (GLM-5.3-Flash EXL3 TR3 3.5 bpw checkpoint).
Reads trellis / suh / svh of the selected experts straight from the safetensors shards (pread into a pinned stage,
page cache dropped after each trellis read, as the Q4_K pool loader does: the Spark's memory is unified) and packs them
tightly per layer (K3 and K4 tensors take their own size). Fills the slot tables the kernel reads at run time:
tab [9, NS] int64 data pointers (gate tr/suh/svh, up tr/suh/svh, down tr/suh/svh) and kb [3, NS] int32 bitrates."""
import json
import os
import struct
import time

H, I, NE = 4096, 2048, 288
PROJ = ("gate_proj", "up_proj", "down_proj")
SHAPE_KN = {"gate_proj": (H, I), "up_proj": (H, I), "down_proj": (I, H)}   # (in k, out n)
MCG = 0xCBAC1FED
PFX = "model.language_model.layers.{L}.mlp.experts.{e}.{p}"


class Reader:
    def __init__(self, d):
        self.d = d
        self.wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr, self.fds = {}, {}

    def meta(self, name):
        f = self.wm[name]
        if f not in self.hdr:
            fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            self.hdr[f] = (json.loads(os.pread(fd, n, 8)), 8 + n)
            self.fds[f] = fd
        h, base = self.hdr[f]
        m = h[name]
        a, b = m["data_offsets"]
        return self.fds[f], base + a, b - a, m["dtype"], m["shape"]

    def read_into(self, name, pin_np, drop=False):
        fd, off, nb, dt, shp = self.meta(name)
        got = os.preadv(fd, [memoryview(pin_np)[:nb]], off)
        assert got == nb, (name, got, nb)
        if drop:
            try:
                os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
            except Exception:  # noqa: BLE001
                pass
        return nb, dt, shp

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds, self.hdr = {}, {}


def expert_k(rd, L, e, p):
    _, _, _, dt, shp = rd.meta(PFX.format(L=L, e=e, p=p) + ".trellis")
    k, n = SHAPE_KN[p]
    assert dt == "I16" and shp[0] == k // 16 and shp[1] == n // 16 and shp[2] % 16 == 0, (L, e, p, dt, shp)
    return shp[2] // 16


def load_pool(d, sel, first, device, tab_dev, kb_dev, log=print):
    """sel: {layer: [experts]} (layers first..last, same order as slots). Returns (bufs, slot_of [nl, NE] int32 cpu, bytes)."""
    import numpy as np
    import torch
    rd = Reader(d)
    t0 = time.time()
    ns_max = tab_dev.shape[1]
    layers = sorted(sel)
    nl = max(layers) - first + 1
    slot_of = torch.full((nl, NE), -1, dtype=torch.int32)
    tab = torch.zeros((9, ns_max), dtype=torch.int64)
    kb = torch.full((3, ns_max), 4, dtype=torch.int32)
    pin = torch.empty(H * I + 4096, dtype=torch.uint8).pin_memory()   # >= one K8 trellis (8 MB)
    pin_np = pin.numpy()
    bufs, total, s = [], 0, 0
    for L in layers:
        es = sel[L]
        n = len(es)
        assert s + n <= ns_max, f"EXL3 slot table too small ({ns_max}) for {s + n} slots"
        m0 = PFX.format(L=L, e=es[0], p="gate_proj") + ".mcg"
        rd.read_into(m0, pin_np)
        mv = int(np.frombuffer(pin_np[:4].tobytes(), dtype=np.uint32)[0])
        assert mv == MCG, f"layer {L}: codebook marker {mv:#x} is not mcg"
        ks = [[expert_k(rd, L, e, p) for p in PROJ] for e in es]
        tb = [[SHAPE_KN[p][0] * SHAPE_KN[p][1] * k // 8 for p, k in zip(PROJ, kk)] for kk in ks]
        tr = torch.empty(sum(sum(x) for x in tb), dtype=torch.uint8, device=device)
        sc = torch.empty((n, 3 * (H + I)), dtype=torch.float16, device=device)   # per expert: g suh H, g svh I, u suh H, u svh I, d suh I, d svh H
        bufs += [tr, sc]
        total += tr.numel() + sc.numel() * 2
        o = 0
        scb = sc.data_ptr()
        for j, e in enumerate(es):
            slot = s + j
            so = 0
            for pi, p in enumerate(PROJ):
                nm = PFX.format(L=L, e=e, p=p)
                nb, dt, shp = rd.read_into(nm + ".trellis", pin_np, drop=True)
                assert nb == tb[j][pi]
                tr[o:o + nb].copy_(pin[:nb])
                tab[3 * pi, slot] = tr.data_ptr() + o
                kb[pi, slot] = ks[j][pi]
                o += nb
                k, nn = SHAPE_KN[p]
                for vi, (suf, ln) in enumerate(((".suh", k), (".svh", nn))):
                    nb2, dt2, shp2 = rd.read_into(nm + suf, pin_np)
                    assert dt2 == "F16" and shp2 == [ln] and nb2 == 2 * ln, (nm + suf, dt2, shp2)
                    sc[j, so:so + ln].copy_(pin[:nb2].view(torch.float16))
                    tab[3 * pi + 1 + vi, slot] = scb + 2 * (j * 3 * (H + I) + so)
                    so += ln
            slot_of[L - first, e] = slot
        s += n
    rd.close()
    torch.cuda.synchronize()
    tab_dev.copy_(tab)
    kb_dev.copy_(kb)
    torch.cuda.synchronize()
    nk3 = int((kb[:, :s] == 3).sum())
    log(f"resident EXL3 experts: {s} ({len(sel[layers[0]])}/layer), {total / 1e9:.1f} GB ({nk3} K3 / {3 * s - nk3} K4 tensors) in {time.time() - t0:.0f} s")
    return bufs, slot_of, total
