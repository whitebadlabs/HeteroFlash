# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-23 hook_trunc unit test + microbenchmark (Spark GPU only, serving image; run_trunc_unit.sh).
Pass line (fixed before running): trunc kernel vs fp32 torch reference (dequantized served Q4_K gate/up rows + dequantized refit
down + bias) rel L2 < 1e-3 and finite, for copies AND pool-row (resident) slots, N 256 and 512, mixed in one call; T 1/4/16
invariance < 1e-5; adds into y; icount 0 = no-op; tier kernel == python reference (300 random windows) and D=0 == drop_win +
assign (100); CUDA-graph replay with the depth switched 0 -> 5 -> 0 == eager. Info: per-expert rel L2 vs BF16 of trunc-256/512,
Q4_K and the mean stand-in on HOLDOUT routed inputs (xcap_000 tokens 1024-2047 = an odd 1024-block, not used by the fit).
env: TDIR (/trunc), BF16, XCAP, MEAN, OUT"""
import json, os, struct, sys, time
import numpy as np
import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__)); HK = os.path.join(HERE, "hook_trunc")
ext = load(name="hf_drt_trunc", sources=[os.path.join(HK, "hf_drt.cu")], extra_include_paths=[HK], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
H, I, NE, MT, TNMAX = 4096, 2048, 288, 16, 512
TDIR = os.environ.get("TDIR", "/trunc"); BF16 = os.environ.get("BF16", "/cache/exl3hf/bf16_test_experts.safetensors")
XCAP = os.environ.get("XCAP", "/out/xcap_imx5/xcap_000.npz"); MEAN = os.environ.get("MEAN", "/out/expert_mean_imx5_x64.npy")
OUT = os.environ.get("OUT", "/cache/trunc/test_trunc.json")
GGUF = "/gguf/GLM-5.3-Flash-Q8attn-G0_q4kimexp.gguf"; IDX = os.path.join(HERE, "q4k_experts.idx")
dev = torch.device("cuda"); res = {}
RB = 16 * 144
recs = {}
raw = open(IDX, "rb").read()
for i in range(len(raw) // 48):
    l, p, ty, rows, cols, ne, rb, off, nb = struct.unpack("<6i3Q", raw[i * 48:(i + 1) * 48]); recs[(l, p)] = (ty, rows, cols, ne, rb, off)
gfd = os.open(GGUF, os.O_RDONLY)
def q4k_bytes(L, p, e):
    ty, rows, cols, ne, rb, off = recs[(L, p)]
    return np.frombuffer(os.pread(gfd, rows * rb, off + e * rows * rb), dtype=np.uint8)
def deq_q4k(q, rows):
    b = np.asarray(q).reshape(rows, -1, 144); nb = b.shape[1]
    d = b[:, :, 0:2].copy().view(np.float16)[..., 0].astype(np.float32); dmin = b[:, :, 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
    s = b[:, :, 4:16].astype(np.int32); qs = b[:, :, 16:144]
    sc = np.zeros((rows, nb, 8), np.float32); mn = np.zeros((rows, nb, 8), np.float32)
    for j in range(8):
        if j < 4: sc[..., j] = s[..., j] & 63; mn[..., j] = s[..., j + 4] & 63
        else: sc[..., j] = (s[..., j + 4] & 0xF) | ((s[..., j - 4] >> 6) << 4); mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)
    out = np.zeros((rows, nb, 256), np.float32)
    for c in range(4):
        lo = (qs[:, :, c * 32:(c + 1) * 32] & 0xF).astype(np.float32); hi = (qs[:, :, c * 32:(c + 1) * 32] >> 4).astype(np.float32)
        out[:, :, c * 64:c * 64 + 32] = d[..., None] * sc[..., 2 * c, None] * lo - dmin[..., None] * mn[..., 2 * c, None]
        out[:, :, c * 64 + 32:c * 64 + 64] = d[..., None] * sc[..., 2 * c + 1, None] * hi - dmin[..., None] * mn[..., 2 * c + 1, None]
    return torch.from_numpy(out.reshape(rows, nb * 256))
def act(g, u):
    g = torch.clamp(g, max=10.0); u = torch.clamp(u, -10.0, 10.0); return g * torch.sigmoid(g) * u
def mlp(x, g, u, dn): return act(x.float() @ g.T, x.float() @ u.T) @ dn.T
META = {}
def tmeta(L, n):
    if (L, n) not in META: META[(L, n)] = json.load(open(f"{TDIR}/L{L:02d}_N{n}.json"))
    return META[(L, n)]
def trec(L, e, n):
    gu, dn = n * RB, H * (n // 256) * 144; R = 2 * gu + dn + H * 4
    with open(f"{TDIR}/L{L:02d}_N{n}.bin", "rb") as f:
        f.seek(e * R); b = np.frombuffer(f.read(R), np.uint8)
    return b[:gu], b[gu:2 * gu], b[2 * gu:2 * gu + dn], b[2 * gu + dn:].view(np.float32)
# ---------------------------------------------------------------- slot builder (copies or pool rows), as the hook's _load_trunc
KEEP = []
def build(items):
    """items: list of (L, e, n, mode) mode 'copy' | 'pool' -> tp tensor"""
    S = len(items); tg = torch.zeros(S, dtype=torch.int64); tu = torch.zeros(S, dtype=torch.int64); td = torch.zeros(S, dtype=torch.int64)
    ridx = torch.zeros(S * TNMAX, dtype=torch.int32); tn = torch.zeros(S, dtype=torch.int32); TB = torch.zeros(S * H, device=dev)
    for s, (L, e, n, mode) in enumerate(items):
        g, u, d, b = trec(L, e, n)
        if mode == "copy":
            gt = torch.from_numpy(np.concatenate([g, u]).copy()).to(dev); KEEP.append(gt)
            tg[s] = gt.data_ptr(); tu[s] = gt.data_ptr() + n * RB; ridx[s * TNMAX:s * TNMAX + n] = torch.arange(n, dtype=torch.int32)
        else:
            Gf = torch.from_numpy(q4k_bytes(L, 0, e).copy()).to(dev); Uf = torch.from_numpy(q4k_bytes(L, 1, e).copy()).to(dev); KEEP.extend([Gf, Uf])
            tg[s] = Gf.data_ptr(); tu[s] = Uf.data_ptr(); ridx[s * TNMAX:s * TNMAX + n] = torch.tensor(tmeta(L, n)["sel"][e], dtype=torch.int32)
        dt = torch.from_numpy(d.copy()).to(dev); KEEP.append(dt); td[s] = dt.data_ptr()
        TB[s * H:(s + 1) * H] = torch.from_numpy(b.copy()).to(dev); tn[s] = n
    dv = [t.to(dev) for t in (tg, tu, td, ridx, tn)]; KEEP.extend(dv); KEEP.append(TB)
    return torch.tensor([dv[0].data_ptr(), dv[1].data_ptr(), dv[2].data_ptr(), dv[3].data_ptr(), dv[4].data_ptr(), TB.data_ptr()], dtype=torch.int64, device=dev)
def ref_trunc(x, L, e, n):
    g, u, d, b = trec(L, e, n); sel = tmeta(L, n)["sel"][e]
    gq = deq_q4k(g, n).to(dev); uq = deq_q4k(u, n).to(dev); dq = deq_q4k(d, H).to(dev)
    Gfull = deq_q4k(q4k_bytes(L, 0, e), I).to(dev)
    assert torch.equal(Gfull[sel], gq), "copy rows != served Q4_K rows"
    return act(x.float() @ gq.T, x.float() @ uq.T) @ dq.T + torch.from_numpy(b.copy()).to(dev)
ilist = torch.zeros(32, dtype=torch.int32, device=dev); icount = torch.zeros(1, dtype=torch.int32, device=dev)
iw = torch.zeros(32 * MT, device=dev); hbuf2 = torch.zeros(32 * 4 * I, device=dev)
def run_tr(x, slots, wts, tp, y=None):
    T = x.shape[0]; n = len(slots)
    icount.fill_(n); iw.zero_(); ilist[:n] = torch.tensor(slots, dtype=torch.int32)
    for g in range(n): iw[g * MT:g * MT + T] = wts[g]
    y = torch.zeros(T, H, device=dev) if y is None else y
    ext.trunc_moe(x.contiguous(), ilist, icount, iw, tp, hbuf2, y); torch.cuda.synchronize(); return y
# ---------------------------------------------------------------- (1) accuracy on real routed holdout inputs (layer 10)
TEST = [(10, e) for e in (0, 3, 12, 14, 17, 29)]
from safetensors import safe_open
bf = safe_open(BF16, framework="pt", device="cpu")
def bfw(L, e, p): return bf.get_tensor(f"model.language_model.layers.{L}.mlp.experts.{e}.{p}.weight").to(dev, torch.float32)
xc = np.load(XCAP); mean = np.load(MEAN, mmap_mode="r")
def xin(L, e, n=64):
    a = xc[f"x_{L - 3}"][1024:]; rows = np.where((xc[f"ids_{L - 3}"][1024:] == e).any(axis=1))[0]
    a = a[rows] if len(rows) >= 8 else a
    return torch.from_numpy(a[:n].copy()).view(torch.bfloat16).to(dev).contiguous()
items = [(L, e, n, m) for (L, e) in TEST for n in (256, 512) for m in ("copy", "pool")]
items = [it for it in items if tmeta(it[0], it[2])["ok"][it[1]]]
tp = build(items)
acc = []
for (L, e) in TEST:
    x = xin(L, e)
    r = mlp(x, bfw(L, e, "gate_proj"), bfw(L, e, "up_proj"), bfw(L, e, "down_proj"))
    g4, u4, d4 = deq_q4k(q4k_bytes(L, 0, e), I).to(dev), deq_q4k(q4k_bytes(L, 1, e), I).to(dev), deq_q4k(q4k_bytes(L, 2, e), H).to(dev)
    r4 = mlp(x, g4, u4, d4)
    rl = lambda y: float((y - r).norm() / r.norm())
    row = {"layer": L, "expert": e, "n_tokens": int(x.shape[0]), "rel_l2_q4k_vs_bf16": round(rl(r4), 4)}
    mv = torch.from_numpy(np.asarray(mean[L - 3, e], dtype=np.float32)).to(dev)[None].expand_as(r)
    row["rel_l2_mean_vs_bf16"] = round(rl(mv), 4)
    for s, it in enumerate(items):
        if it[:2] != (L, e): continue
        n, m = it[2], it[3]
        rt = ref_trunc(x, L, e, n)
        yk = torch.cat([run_tr(x[t0:t0 + 4], [s], [1.0], tp) for t0 in range(0, x.shape[0], 4)])
        row[f"kernel_vs_torch_{n}_{m}"] = round(float((yk - rt).norm() / rt.norm()), 7); row[f"finite_{n}_{m}"] = bool(torch.isfinite(yk).all())
        row[f"rel_l2_trunc{n}_vs_bf16"] = round(rl(rt), 4)
    acc.append(row); print(json.dumps(row), flush=True)
res["accuracy"] = acc
keys = [k for k in acc[0] if k.startswith("rel_l2")]
res["accuracy_mean"] = {k: round(float(np.mean([a[k] for a in acc if k in a])), 4) for k in keys}
print(json.dumps(res["accuracy_mean"]), flush=True)
# mixed call: all slots at once (N 256 + 512, copies + pool rows), weights random, vs sum of references
x = xin(10, 0, 4); wts = [torch.rand(4, device=dev) * 0.3 for _ in items]
ym = run_tr(x, list(range(len(items))), wts, tp)
yr = sum(wts[s][:, None] * ref_trunc(x, *it[:3]) for s, it in enumerate(items))
res["mixed_call_rel"] = float((ym - yr).norm() / yr.norm())
# invariance T 1 / 4 / 16, 6 slots
x = xin(10, 12, 16); idx = list(range(min(6, len(items)))); wts = [torch.rand(16, device=dev) * 0.3 for _ in idx]
y16 = run_tr(x, idx, wts, tp)
y1 = torch.cat([run_tr(x[t:t + 1], idx, [w[t:t + 1] for w in wts], tp) for t in range(16)])
y4 = torch.cat([run_tr(x[t:t + 4], idx, [w[t:t + 4] for w in wts], tp) for t in range(0, 16, 4)])
ya = torch.ones(16, H, device=dev); run_tr(x, idx, wts, tp, ya)
res["batch"] = {"T16_vs_T1": float((y16 - y1).norm() / y1.norm()), "T4_vs_T1": float((y4 - y1).norm() / y1.norm()), "adds_to_y": float((ya - 1 - y16).abs().max()),
                "mixed_call_rel": res["mixed_call_rel"]}
icount.fill_(0); y0 = torch.full((4, H), 3.0, device=dev); ext.trunc_moe(x[:4].contiguous(), ilist, icount, iw, tp, hbuf2, y0); torch.cuda.synchronize()
res["batch"]["count0_noop"] = bool((y0 == 3.0).all())
print(json.dumps(res["batch"]), flush=True)
# ---------------------------------------------------------------- (2) tier kernel vs python reference (unchanged kernel; regression)
def ref_tier(ids, w, K, tau, uni, D, ron, ion, slot_of, resm, use, a, b):
    T = ids.shape[0]; cls = np.zeros((T, 8), int); pc = set()
    for t in range(T):
        tot = w[t].sum()
        for i in range(8):
            r = sum((w[t, j] > w[t, i]) or (w[t, j] == w[t, i] and j < i) for j in range(8))
            if r < K and w[t, i] >= tau * tot: cls[t, i] = 0; pc.add(int(ids[t, i]))
            else: cls[t, i] = 5 if r < K + D else 4
    wres, need = set(), set()
    for t in range(T):
        for i in range(8):
            c = cls[t, i]; e = int(ids[t, i])
            if c not in (4, 5): continue
            if uni and e in pc: c = 1
            elif c == 5 and ron and resm[e] and e not in pc: c = 2; wres.add(e)
            elif c == 5 and ion and use[e] >= 0: c = 3; need.add(e)
            else: c = 4
            cls[t, i] = c
    U = len(pc); R = sum(1 for e in pc if slot_of[e] >= 0)
    cap = max(0, int(a * U + b + 0.5)) if a * U + b > 0 else 0; cap = min(cap, R, 64)
    gl = [e for e in sorted(pc) if slot_of[e] >= 0][:cap]; gl += [e for e in sorted(wres) if slot_of[e] >= 0][:64 - len(gl)]
    il = sorted(need)[:32]
    return cls, gl, il
rng = np.random.default_rng(1); nfail = 0; ncase = 0
P = dict(remote=torch.zeros(NE, dtype=torch.bool, device=dev), glist=torch.zeros(64, dtype=torch.int32, device=dev), gcount=torch.zeros(1, dtype=torch.int32, device=dev),
         gw=torch.zeros(64 * MT, device=dev), ilist=torch.zeros(32, dtype=torch.int32, device=dev), icount=torch.zeros(1, dtype=torch.int32, device=dev),
         iw=torch.zeros(32 * MT, device=dev), st=torch.zeros(8, dtype=torch.int64, device=dev))
def run_tier(ids, w, K, prm, slot_of, resm, use, ab):
    kmax = torch.full((42,), K, dtype=torch.int32, device=dev)
    ix, im = torch.empty_like(ids), torch.empty_like(ids)
    ext.tier(ids, w, kmax, 5, prm, slot_of, resm, use, ab, 1, ix, im, P["remote"], P["glist"], P["gcount"], P["gw"], P["ilist"], P["icount"], P["iw"], P["st"])
    torch.cuda.synchronize(); return ix, im
for case in range(300):
    T = int(rng.choice([1, 2, 3, 4, 7, 16])); K = int(rng.integers(2, 9)); D = int(rng.integers(0, 7)); uni = int(rng.integers(0, 2))
    ron, ion = int(rng.integers(0, 2)), int(rng.integers(0, 2)); tau = float(rng.choice([0.0, 0.0, 0.05]))
    pool_e = rng.choice(NE, int(rng.integers(16, 120)), replace=False)
    ids_np = np.stack([rng.choice(pool_e, 8, replace=False) for _ in range(T)]); w_np = rng.random((T, 8)).astype(np.float32)
    so = np.full(NE, -1, np.int32); res_e = rng.choice(NE, 112, replace=False); so[res_e] = np.arange(112)
    rm = np.zeros(NE, np.int32); rm[rng.choice(NE, 100, replace=False)] = 1
    if rng.random() < 0.5: rm[:] = (so >= 0)
    us = np.full(NE, -1, np.int32); cov = rng.choice(NE, 150, replace=False); us[cov] = np.arange(150)
    a, b = float(rng.choice([0.5, 0.7, 1.0])), -1.0
    dt = torch.int64 if case % 2 else torch.int32
    ids = torch.tensor(ids_np, dtype=dt, device=dev).contiguous(); w = torch.tensor(w_np, device=dev).contiguous()
    prm = torch.tensor([tau, 0.0, float(uni), float(D), float(ron), float(ion)], device=dev)
    ix, im = run_tier(ids, w, K, prm, torch.tensor(so, device=dev), torch.tensor(rm, device=dev), torch.tensor(us, device=dev), torch.tensor([a, b], device=dev))
    cls, gl, il = ref_tier(ids_np, w_np, K, tau, uni, D, ron, ion, so, rm, us, a, b)
    ex = np.where(cls <= 2, ids_np, -1); em = np.where(cls <= 3, ids_np, -1)
    ok = np.array_equal(ix.cpu().numpy(), ex) and np.array_equal(im.cpu().numpy(), em)
    ng = int(P["gcount"].item()); ok &= ng == len(gl) and P["glist"][:ng].cpu().tolist() == [int(so[e]) for e in gl]
    ni = int(P["icount"].item()); ok &= ni == len(il) and P["ilist"][:ni].cpu().tolist() == [int(us[e]) for e in il]
    rem = P["remote"].cpu().numpy(); ok &= all(rem[e] == (e not in gl) for e in range(NE))
    gwv = P["gw"].cpu().numpy().reshape(64, MT); iwv = P["iw"].cpu().numpy().reshape(32, MT)
    for t in range(T):
        for i in range(8):
            e = int(ids_np[t, i])
            if cls[t, i] <= 2 and e in gl: ok &= abs(gwv[gl.index(e), t] - w_np[t, i]) < 1e-7
            if cls[t, i] == 3 and e in il: ok &= abs(iwv[il.index(e), t] - w_np[t, i]) < 1e-7
    ncase += 1; nfail += 0 if ok else 1
res["tier_random"] = {"cases": ncase, "fail": nfail}
nf2 = 0
for case in range(100):
    T = int(rng.choice([1, 4, 16])); K = int(rng.integers(3, 9)); uni = int(rng.integers(0, 2))
    pool_e = rng.choice(NE, 60, replace=False)
    ids_np = np.stack([rng.choice(pool_e, 8, replace=False) for _ in range(T)]); w_np = rng.random((T, 8)).astype(np.float32)
    so = np.full(NE, -1, np.int32); so[rng.choice(NE, 112, replace=False)] = np.arange(112)
    ids = torch.tensor(ids_np, dtype=torch.int32, device=dev).contiguous(); w = torch.tensor(w_np, device=dev).contiguous()
    so_t = torch.tensor(so, device=dev); ab = torch.tensor([0.5, -1.0], device=dev); kmax = torch.full((42,), K, dtype=torch.int32, device=dev)
    i2, w2 = torch.empty_like(ids), torch.empty_like(w)
    ext.drop(ids, w, kmax, 5, torch.tensor([0.0, 0.0, float(uni)], device=dev), i2, w2)
    rmt = torch.zeros(NE, dtype=torch.bool, device=dev); gl = torch.zeros(64, dtype=torch.int32, device=dev); gc = torch.zeros(1, dtype=torch.int32, device=dev); gww = torch.zeros(64 * MT, device=dev)
    ext.assign(i2, w2, so_t, ab, 1, rmt, gl, gc, gww, torch.zeros(4, dtype=torch.int64, device=dev))
    prm = torch.tensor([0.0, 0.0, float(uni), 0.0, 1.0, 1.0], device=dev)
    ix, im = run_tier(ids, w, K, prm, so_t, (so_t >= 0).int(), torch.zeros(NE, dtype=torch.int32, device=dev), ab)
    ok = torch.equal(ix, i2) and torch.equal(im, i2) and torch.equal(rmt, P["remote"]) and int(gc.item()) == int(P["gcount"].item())
    n = int(gc.item()); ok = ok and torch.equal(gl[:n], P["glist"][:n]) and torch.equal(gww, P["gw"]) and int(P["icount"].item()) == 0
    nf2 += 0 if ok else 1
res["tier_D0_vs_drop_assign"] = {"cases": 100, "fail": nf2}
print(json.dumps({k: res[k] for k in ("tier_random", "tier_D0_vs_drop_assign")}), flush=True)
# ---------------------------------------------------------------- (3) graph: tier + q4k (empty pool) + trunc + mean, switch D at run time
T = 4; ids = torch.tensor(np.stack([rng.choice(NE, 8, replace=False) for _ in range(T)]), dtype=torch.int64, device=dev); w = torch.rand(T, 8, device=dev)
so = torch.full((NE,), -1, dtype=torch.int32, device=dev); rm = torch.zeros(NE, dtype=torch.int32, device=dev)
us = torch.full((NE,), -1, dtype=torch.int32, device=dev); us[ids[:, 3:].reshape(-1)] = torch.arange(20, dtype=torch.int32, device=dev) % len(items)
prm = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 1.0], device=dev); kmax = torch.full((42,), 3, dtype=torch.int32, device=dev); ab = torch.tensor([0.5, -1.0], device=dev)
meanl = torch.from_numpy(np.asarray(mean[2], dtype=np.float32)).to(torch.bfloat16).to(dev).contiguous(); sub = torch.tensor([1.0], device=dev)
dummy = torch.zeros(64, dtype=torch.uint8, device=dev)
qp = torch.tensor([dummy.data_ptr()] * 6 + [0], dtype=torch.int64, device=dev); hb = torch.zeros(64 * 4 * I, device=dev)
xg = xin(10, 0, 4); y = torch.zeros(T, H, device=dev); ix, im = torch.empty_like(ids), torch.empty_like(ids)
def step():
    ext.tier(ids, w, kmax, 7, prm, so, rm, us, ab, 1, ix, im, P["remote"], P["glist"], P["gcount"], P["gw"], P["ilist"], P["icount"], P["iw"], P["st"])
    ext.q4k_moe(xg, P["glist"], P["gcount"], P["gw"], qp, hb, y)
    ext.trunc_moe(xg, P["ilist"], P["icount"], P["iw"], tp, hbuf2, y)
    ext.mean_sub(ids, im, w, meanl, sub, y)
eager = {}
for D in (0, 5):
    prm[3] = D; step(); torch.cuda.synchronize(); eager[D] = y.clone()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): step()
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): step()
out = {}
for D in (0, 5, 0):
    prm[3] = D; g.replay(); torch.cuda.synchronize(); out.setdefault(D, []).append(bool(torch.equal(y, eager[D])))
res["graph_switch"] = {"D0_eq": out[0], "D5_eq": out[5], "D0_vs_D5_differ": bool(not torch.equal(eager[0], eager[5]))}
print(json.dumps(res["graph_switch"]), flush=True)
KEEP.clear(); torch.cuda.empty_cache()
# ---------------------------------------------------------------- (4) speed: 42-layer graph, distinct trunc experts per layer
NL = 42; spd = []
for n_, mode in ((256, "copy"), (512, "copy"), (256, "pool")):
    ok_e = [e for e in range(NE) if tmeta(10, n_)["ok"][e]][: (288 if mode == "copy" else 96)]
    tpb = build([(10, e, n_, mode) for e in ok_e]); S = len(ok_e)
    for T in (1, 4):
        xs = xin(10, 0, T)
        for n in (0, 1, 2, 4, 8, 12, 16):
            lists = [torch.tensor([(l * 16 + k) % S for k in range(n)] + [0] * (32 - n), dtype=torch.int32, device=dev) for l in range(NL)]
            cnt = torch.tensor([n], dtype=torch.int32, device=dev); iwb = torch.rand(32 * MT, device=dev) * 0.2; yb = torch.zeros(T, H, device=dev)
            def body():
                for l in range(NL): ext.trunc_moe(xs, lists[l], cnt, iwb, tpb, hbuf2, yb)
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s): body()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): body()
            for _ in range(3): g.replay()
            torch.cuda.synchronize(); t0 = time.time(); R = 20
            for _ in range(R): g.replay()
            torch.cuda.synchronize(); us_l = (time.time() - t0) / R / NL * 1e6
            byt = 2 * n_ * RB + H * (n_ // 256) * 144 + H * 4
            spd.append({"N": n_, "mode": mode, "T": T, "trunc_experts": n, "us_per_layer": round(us_l, 1), "GB_s": round(n * byt / (us_l * 1e-6) / 1e9, 1) if n else 0})
            print(json.dumps(spd[-1]), flush=True)
    KEEP.clear(); torch.cuda.empty_cache()
res["speed"] = spd
kv = [v for a in acc for k, v in a.items() if k.startswith("kernel_vs_torch")]; fv = [v for a in acc for k, v in a.items() if k.startswith("finite")]
ok = len(kv) > 0 and all(v < 1e-3 for v in kv) and all(fv) and res["mixed_call_rel"] < 1e-3 and res["batch"]["T16_vs_T1"] < 1e-5 and res["batch"]["T4_vs_T1"] < 1e-5 \
     and res["batch"]["adds_to_y"] < 1e-4 and res["batch"]["count0_noop"] and nfail == 0 and nf2 == 0 \
     and all(res["graph_switch"]["D0_eq"]) and all(res["graph_switch"]["D5_eq"]) and res["graph_switch"]["D0_vs_D5_differ"]
res["all_ok"] = bool(ok)
print(json.dumps({"all_ok": res["all_ok"]}), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
