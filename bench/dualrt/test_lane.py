#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""Unit test (2026-11-26) of hook_lane = test_late.py (hook_late) + the second lane: two fake workstation servers (main port,
late-lane port); decode late requests go to the lane server (heartbeat bit cleared), prefill chunk 1 (layer | 0x100) stays on the
main lane, mb_set_lane(0) restores the single-lane order, CUDA-graph replays with the late flag and the lane switch flipped.
Original hook_late docstring: Unit test (2026-11-25) of hook_late: late_sel kernel vs a Python reference, and the late slot on the mailbox against a fake
workstation server on 127.0.0.1 (request order main L -> late L -> main L+1, late partial added at the next layer, gated by
the late flag, eager and in a CUDA graph, late-slot relay counters)."""
import json, os, socket, struct, sys, threading, time
import torch
from torch.utils.cpp_extension import load

H = 4096
SEEN = []
SEEN_L = []


def readn(c, n):
    b = b""
    while len(b) < n:
        k = c.recv(n - len(b))
        if not k:
            raise EOFError
        b += k
    return b


def serve(srv, seen=None):
    seen = SEEN if seen is None else seen
    c, _ = srv.accept()
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        try:
            m = readn(c, 1)
            while m == b"\x00":
                m = readn(c, 1)
            m += readn(c, 3)
            hdr = readn(c, 8)
        except EOFError:
            return
        lay, nt, npairs, flags = struct.unpack("<4H", hdr)
        pairs = [struct.unpack("<HHf", readn(c, 8)) for _ in range(npairs)]
        readn(c, nt * H * 2)
        seen.append((lay, npairs, flags))
        y = torch.zeros(nt, H)
        for t, e, w in pairs:
            y[t] += w * (e + 1)
        time.sleep(0.001)
        body = y.to(torch.float32).numpy().tobytes() if flags & 4 else y.to(torch.bfloat16).view(torch.int16).numpy().tobytes()
        c.sendall(b"HFY1" + struct.pack("<HHI", nt, 0, 900) + body)


def ref_late(ids, w, idm, K, D):
    T = ids.shape[0]; il = torch.full_like(ids, -1); wl = torch.zeros_like(w); m2 = idm.clone(); n = 0; u = set()
    for t in range(T):
        for i in range(8):
            e = int(ids[t, i])
            if D <= 0 or e < 0 or e >= 288 or int(idm[t, i]) >= 0:
                continue
            r = sum(1 for j in range(8) if w[t, j] > w[t, i] or (w[t, j] == w[t, i] and j < i))
            if K <= r < K + D:
                il[t, i] = e; wl[t, i] = w[t, i]; m2[t, i] = e; n += 1; u.add(e)
    return il, wl, m2, n, len(u)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "hook_lane", "hf_drt.cu")
    ext = load(name="hf_drt_lane", sources=[src], extra_include_paths=[os.path.dirname(src)], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
    dev = "cuda"; g = torch.Generator().manual_seed(1); res = {}
    # 1. late_sel vs reference
    bad = 0; nwin = 0
    for it in range(3000):
        T = int(torch.randint(1, 17, (1,), generator=g)); K = int(torch.randint(1, 8, (1,), generator=g)); D = int(torch.randint(0, 6, (1,), generator=g))
        on = int(torch.randint(0, 4, (1,), generator=g) > 0); dt = torch.int64 if it % 2 else torch.int32
        ids = torch.stack([torch.randperm(288, generator=g)[:8] for _ in range(T)])
        ids[torch.rand(T, 8, generator=g) < 0.05] = -1
        w = torch.rand(T, 8, generator=g)
        if it % 5 == 0:
            w = (w * 4).round() / 4      # ties
        idm = torch.where(torch.rand(T, 8, generator=g) < 0.5, ids, torch.full_like(ids, -1))
        kmax = torch.full((42,), K, dtype=torch.int32); layer = int(torch.randint(0, 42, (1,), generator=g))
        il_r, wl_r, m_r, n_r, u_r = ref_late(ids, w, idm, K, D if on else 0)
        ids_d = ids.to(dt).to(dev); m_d = idm.to(dt).to(dev).contiguous(); il_d = torch.empty_like(ids_d); wl_d = torch.empty(T, 8, device=dev)
        ost = torch.zeros(8, dtype=torch.int64, device=dev)
        ext.late_sel(ids_d, w.to(dev), kmax.to(dev), layer, torch.tensor([D], dtype=torch.int32, device=dev),
                     torch.tensor([on], dtype=torch.int32, device=dev), m_d, il_d, wl_d, ost)
        torch.cuda.synchronize(); nwin += 1
        o = ost.cpu().tolist()
        ok = torch.equal(il_d.cpu().long(), il_r.long()) and torch.equal(m_d.cpu().long(), m_r.long()) and torch.equal(wl_d.cpu(), wl_r) \
            and o[3] == n_r and o[4] == u_r and o[2] == (1 if n_r else 0)
        bad += 0 if ok else 1
    res["late_sel_windows"] = nwin; res["late_sel_bad"] = bad; res["late_sel_ok"] = bad == 0
    # 2. mailbox order + late add at the next layer
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    threading.Thread(target=serve, args=(srv,), daemon=True).start()
    srv2 = socket.socket(); srv2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv2.bind(("127.0.0.1", 0)); srv2.listen(1)
    threading.Thread(target=serve, args=(srv2, SEEN_L), daemon=True).start()
    os.environ["HF_SPLIT_LANE_PORT"] = str(srv2.getsockname()[1])
    ext.mb_init(42 * 8, "127.0.0.1", srv.getsockname()[1], 3 | 4)
    res["lane_info_init"] = ext.mb_lane_info(); res["lane_connected_ok"] = res["lane_info_init"][:2] == [1, 1]
    none = torch.zeros(0, dtype=torch.int32, device=dev); T = 4
    x = torch.randn(T, H, device=dev).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(288)[:8] for _ in range(T)]).to(torch.int64).to(dev)
    w = (torch.rand(T, 8) / 4).to(dev).contiguous()
    rem_all = torch.ones(288, dtype=torch.bool, device=dev); rem = torch.rand(288, device=dev) < 0.5
    idm = torch.where(rem[ids.clamp(min=0)], ids, torch.full_like(ids, -1))   # pretend: remote ones exact, others mean class
    kmax = torch.full((42,), 4, dtype=torch.int32, device=dev); late = torch.ones(1, dtype=torch.int32, device=dev); ld = torch.tensor([4], dtype=torch.int32, device=dev)
    ost = torch.zeros(8, dtype=torch.int64, device=dev)

    def expected(i, ww, r):
        y = torch.zeros(T, H)
        for t in range(T):
            for k in range(8):
                e = int(i[t, k])
                if 0 <= e < 288 and bool(r[e]):
                    y[t] += float(ww[t, k]) * (e + 1)
        return y

    def close(o, r):
        return float((o.float().cpu() - r).abs().max()) <= 0.02 * float(r.abs().max() + 1)

    def step(li, out_main, out_next, m):
        ext.mb_pack(li * 8, li, x, ids, w, rem, none, 0)
        il = torch.empty_like(ids); wl = torch.empty_like(w)
        ext.late_sel(ids, w, kmax, li, ld, late, m, il, wl, ost)
        ext.mb_pack(li * 8 + 1, li, x, il, wl, rem_all, late, 1)
        ext.mb_wait_add(li * 8, out_main, none, 0)
        ext.mb_pack((li + 1) * 8, li + 1, x, ids, w, rem, none, 0)
        ext.mb_wait_add((li + 1) * 8, out_next, none, 0)
        ext.mb_wait_add(li * 8 + 1, out_next, late, 1)
        return il, wl

    o1 = torch.zeros(T, H, dtype=torch.bfloat16, device=dev); o2 = torch.zeros_like(o1); m = idm.clone()
    SEEN.clear(); SEEN_L.clear(); r0 = ext.mb_stats()
    il, wl = step(3, o1, o2, m); torch.cuda.synchronize(); time.sleep(0.05)
    r1 = ext.mb_stats()
    il_r, wl_r, m_r, n_r, _ = ref_late(ids.cpu(), w.cpu(), idm.cpu(), 4, 4)
    ymain = expected(ids.cpu(), w.cpu(), rem.cpu()); ylate = expected(il_r, wl_r, torch.ones(288, dtype=torch.bool))
    res["order"] = SEEN[:]; res["order_lane"] = SEEN_L[:]
    res["order_ok"] = [s[0] for s in SEEN] == [3, 4] and ([s[0] for s in SEEN_L] == [3] if n_r else SEEN_L == [])
    res["flags_ok"] = all(s[2] == 7 for s in SEEN) and all(s[2] == 5 for s in SEEN_L)   # heartbeat bit off on the lane
    res["late_picks"] = n_r
    res["main_ok"] = close(o1, ymain); res["next_plus_late_ok"] = close(o2, ymain + ylate)
    res["late_counters"] = [b - a for a, b in zip(r0[9:13], r1[9:13])]
    res["late_counter_ok"] = res["late_counters"][0] == 1 and res["late_counters"][1] == n_r
    # 3. late off: no late request, next layer gets only its main partial; ids_m untouched
    late.fill_(0); SEEN.clear(); o1.zero_(); o2.zero_(); m = idm.clone()
    step(5, o1, o2, m); torch.cuda.synchronize(); time.sleep(0.05)
    res["off_order_ok"] = [s[0] for s in SEEN] == [5, 6]; res["off_ok"] = close(o2, ymain) and torch.equal(m, idm)
    # 3b. lane switched off: hook_late single-lane order main L, late L, main L+1 on the main server
    late.fill_(1); ext.mb_set_lane(0); SEEN.clear(); SEEN_L.clear(); o1.zero_(); o2.zero_(); m = idm.clone()
    step(7, o1, o2, m); torch.cuda.synchronize(); time.sleep(0.05)
    res["laneoff_order_ok"] = [s[0] for s in SEEN] == ([7, 7, 8] if n_r else [7, 8]) and SEEN_L == []
    res["laneoff_ok"] = close(o1, ymain) and close(o2, ymain + ylate)
    ext.mb_set_lane(1)
    # 3c. prefill chunk in slot li*8+1 (layer | 0x100) stays on the main lane while the lane is on
    SEEN.clear(); SEEN_L.clear(); op = torch.zeros_like(o1)
    ext.mb_pack(12 * 8 + 1, 12 | 0x100, x, ids, w, rem_all, none, 0); ext.mb_wait_add(12 * 8 + 1, op, none, 0); torch.cuda.synchronize(); time.sleep(0.05)
    res["prefill_main_ok"] = [s[0] for s in SEEN] == [12] and SEEN_L == [] and close(op, expected(ids.cpu(), w.cpu(), torch.ones(288, dtype=torch.bool)))
    # 4. CUDA graph, flag flipped between replays
    s = torch.cuda.Stream(); og1 = torch.zeros_like(o1); og2 = torch.zeros_like(o1); mg = idm.clone()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        torch.cuda.synchronize()
        with torch.cuda.graph(gr, stream=s):
            og1.zero_(); og2.zero_(); mg.copy_(idm)
            step(10, og1, og2, mg)
    for i, (f, ln) in enumerate(((1, 1), (0, 1), (1, 0), (1, 1))):
        late.fill_(f); ext.mb_set_lane(ln); SEEN.clear(); SEEN_L.clear(); gr.replay(); torch.cuda.synchronize(); time.sleep(0.02)
        res[f"graph{i}_late{f}_lane{ln}"] = close(og1, ymain) and close(og2, ymain + (ylate if f else 0)) and (len(SEEN_L) == (1 if f and ln and n_r else 0))
    res["lane_info_end"] = ext.mb_lane_info(); res["lane_count_ok"] = res["lane_info_end"][2] == (3 if n_r else 0)
    res["all_ok"] = all(v for k, v in res.items() if isinstance(v, bool))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
