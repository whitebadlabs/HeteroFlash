# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-19 hook_exl3 unit test + microbenchmark (Spark GPU only, run in the serving image):
 (1) accuracy: GPU EXL3 3.5 bpw expert (hf_exl3.cu) and GPU Q4_K expert (hf_drt.cu q4k_moe) vs an fp32 reference from
     the BF16 checkpoint, per expert, on real MoE inputs of that layer (xcap_imx5); relative L2 of the expert output;
     plus batching invariance (T = 1 / 4 / 16 give the same rows) and a 6-expert weighted sum vs the summed references;
 (2) speed: per-layer GPU-expert time of both kernels inside one CUDA graph of 42 "layers" (assign + q4k_moe + exl3,
     the hook's exact call sequence, distinct experts per layer, 48-expert pool > L2), T = 1 / 4, n = 2..12 GPU experts,
     for several EXL3 blocks-per-expert settings; the gated (no-op) cost of the other format's kernel too.
env: EXL3 (/exl3), BF16 (/cache/exl3hf/bf16_test_experts.safetensors), XCAP (/out/xcap_imx5/xcap_000.npz), OUT, SPES"""
import json, os, struct, sys, time
import numpy as np
import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__)); HK = os.path.join(HERE, "hook_exl3")
sys.path.insert(0, HK)
import exl3_pool  # noqa: E402
ext = load(name="hf_drt_exl3h", sources=[os.path.join(HK, "hf_drt.cu")], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
xext = load(name="hf_exl3", sources=[os.path.join(HK, "hf_exl3.cu")], extra_include_paths=[HK],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-diag-suppress", "20012"], verbose=False)
H, I, NE = 4096, 2048, 288
EXL3 = os.environ.get("EXL3", "/exl3"); BF16 = os.environ.get("BF16", "/cache/exl3hf/bf16_test_experts.safetensors")
XCAP = os.environ.get("XCAP", "/out/xcap_imx5/xcap_000.npz"); OUT = os.environ.get("OUT", "/cache/exl3hf/test_exl3.json")
GGUF = os.environ.get("GGUF", "/gguf/GLM-5.3-Flash-Q8attn-G0_q4kimexp.gguf"); IDX = os.path.join(HERE, "q4k_experts.idx")
dev = torch.device("cuda")
res = {"num_sms": int(xext.num_sms())}
print("SMs", res["num_sms"], flush=True)

# ---------------------------------------------------------------- Q4_K bytes (same reader as the hook)
recs = {}
raw = open(IDX, "rb").read()
for i in range(len(raw) // 48):
    l, p, ty, rows, cols, ne, rb, off, nb = struct.unpack("<6i3Q", raw[i * 48:(i + 1) * 48]); recs[(l, p)] = (ty, rows, cols, ne, rb, off)
gfd = os.open(GGUF, os.O_RDONLY)
def q4k_bytes(L, p, e):
    ty, rows, cols, ne, rb, off = recs[(L, p)]; assert ty == 12
    return np.frombuffer(os.pread(gfd, rows * rb, off + e * rows * rb), dtype=np.uint8)
GRB, DRB = recs[(3, 0)][4], recs[(3, 2)][4]

def build_q4k(experts):  # experts: list of (L, e) -> pools + ptrs
    n = len(experts)
    G = torch.empty((n, I * GRB), dtype=torch.uint8, device=dev); U = torch.empty_like(G); D = torch.empty((n, H * DRB), dtype=torch.uint8, device=dev)
    for j, (L, e) in enumerate(experts):
        G[j].copy_(torch.from_numpy(q4k_bytes(L, 0, e).copy())); U[j].copy_(torch.from_numpy(q4k_bytes(L, 1, e).copy()))
        D[j].copy_(torch.from_numpy(q4k_bytes(L, 2, e).copy()))
    return (G, U, D), torch.tensor([G.data_ptr(), U.data_ptr(), D.data_ptr()], dtype=torch.int64, device=dev)

NSX = 512
xtab = torch.zeros((9, NSX), dtype=torch.int64, device=dev); xkb = torch.full((3, NSX), 4, dtype=torch.int32, device=dev)
xlocks = torch.zeros(1024 * 1024 + 2048, dtype=torch.int32, device=dev)
def build_exl3(experts):  # one "layer" per source layer; returns slot of each (L, e) in input order
    sel = {}
    for L, e in experts: sel.setdefault(L, []).append(e)
    first = min(sel)
    bufs, slot_of, nb = exl3_pool.load_pool(EXL3, sel, first, dev, xtab, xkb, log=lambda m: print(m, flush=True))
    return bufs, [int(slot_of[L - first, e]) for L, e in experts]

def temps(spe):
    conc = max(1, res["num_sms"] // spe)
    return (torch.zeros((conc, 16, H), dtype=torch.float16, device=dev), torch.zeros((conc, 16, H), dtype=torch.float16, device=dev),
            torch.zeros((conc, 16, I), dtype=torch.float16, device=dev), torch.zeros((conc, 16, I), dtype=torch.float16, device=dev))

glist = torch.zeros(64, dtype=torch.int32, device=dev); gcount = torch.zeros(1, dtype=torch.int32, device=dev)
gw = torch.zeros(64 * 16, device=dev); hbuf = torch.zeros(64 * 4 * I, device=dev)
F0 = torch.zeros(1, dtype=torch.int32, device=dev); F1 = torch.ones(1, dtype=torch.int32, device=dev)

def run_both(x, slots_q, slots_x, wts, ptrs, tm, spe):
    """y_q4k, y_exl3 for experts given by slot lists, weights wts [n, T]"""
    T = x.shape[0]; n = len(wts)
    gcount.fill_(n); gw.zero_()
    for g in range(n): gw[g * 16:g * 16 + T] = wts[g]
    yq = torch.zeros(T, H, device=dev); yx = torch.zeros(T, H, device=dev)
    glist[:n] = torch.tensor(slots_q, dtype=torch.int32)
    ext.q4k_moe(x, glist, gcount, gw, ptrs, hbuf, yq, F0)
    glist[:n] = torch.tensor(slots_x, dtype=torch.int32)
    ext.q4k_moe(x, glist, gcount, gw, ptrs, hbuf, yx, F1)               # fmt 1: zeros
    xext.exl3_moe_hf(x, glist, gcount, gw, F1, xtab, xkb, *tm, xlocks, yx, spe, 10.0)
    torch.cuda.synchronize()
    return yq, yx

# ---------------------------------------------------------------- (1) accuracy
TEST = [(10, 0), (10, 3), (10, 12), (10, 14), (10, 17), (10, 29), (30, 0), (30, 1), (30, 7), (30, 12)]
from safetensors import safe_open
bf = safe_open(BF16, framework="pt", device="cpu")
def bfw(L, e, p): return bf.get_tensor(f"model.language_model.layers.{L}.mlp.experts.{e}.{p}.weight").to(dev, torch.float32)
xc = np.load(XCAP)
def xin(L, n=64, e=None):
    """first n captured MoE inputs of layer L (tokens routed to expert e if given and there are enough)"""
    a = xc[f"x_{L - 3}"]
    if e is not None:
        rows = np.where((xc[f"ids_{L - 3}"] == e).any(axis=1))[0]
        if len(rows) >= n: a = a[rows]
        else: print(f"layer {L} expert {e}: only {len(rows)} routed rows, using the first {n}", flush=True)
    return torch.from_numpy(a[:n].copy()).view(torch.bfloat16).to(dev).contiguous()
def ref(x, L, e):
    g = x.float() @ bfw(L, e, "gate_proj").T; u = x.float() @ bfw(L, e, "up_proj").T
    g = torch.clamp(g, max=10.0); u = torch.clamp(u, -10.0, 10.0)
    return (g * torch.sigmoid(g) * u) @ bfw(L, e, "down_proj").T

qpool, qptrs = build_q4k(TEST)
xbufs, xslots = build_exl3(TEST)
spe0 = int(os.environ.get("SPE0", "8")); tm0 = temps(spe0)
acc = []
for j, (L, e) in enumerate(TEST):
    x = xin(L, 64, e)
    r = ref(x, L, e)
    yq = torch.zeros_like(r); yx = torch.zeros_like(r)
    for t0 in range(0, x.shape[0], 4):
        a, b = run_both(x[t0:t0 + 4].contiguous(), [j], [xslots[j]], [1.0], qptrs, tm0, spe0)
        yq[t0:t0 + 4] = a; yx[t0:t0 + 4] = b
    rl = lambda y: float((y - r).norm() / r.norm())
    ks = [int(xkb[p, xslots[j]]) for p in range(3)]
    acc.append({"layer": L, "expert": e, "K_gate_up_down": ks, "rel_l2_exl3_vs_bf16": round(rl(yx), 4), "rel_l2_q4k_vs_bf16": round(rl(yq), 4),
                "rel_l2_exl3_vs_q4k": round(float((yx - yq).norm() / r.norm()), 4), "finite": bool(torch.isfinite(yx).all())})
    print(json.dumps(acc[-1]), flush=True)
res["accuracy"] = acc
# batching invariance (T 1 / 4 / 16) and a 6-expert weighted sum
L = 10; x = xin(L, 16); idx = [0, 1, 2, 3, 4, 5]
wts16 = [torch.rand(16, device=dev) * 0.3 for _ in idx]
_, y16 = run_both(x, [i for i in idx], [xslots[i] for i in idx], wts16, qptrs, tm0, spe0)
y1 = torch.cat([run_both(x[t:t + 1].contiguous(), idx, [xslots[i] for i in idx], [w[t:t + 1] for w in wts16], qptrs, tm0, spe0)[1] for t in range(16)])
y4 = torch.cat([run_both(x[t:t + 4].contiguous(), idx, [xslots[i] for i in idx], [w[t:t + 4] for w in wts16], qptrs, tm0, spe0)[1] for t in range(0, 16, 4)])
rs = sum(wts16[k][:, None] * ref(x, *TEST[i]) for k, i in enumerate(idx))
res["batch"] = {"T16_vs_T1": float((y16 - y1).norm() / y1.norm()), "T4_vs_T1": float((y4 - y1).norm() / y1.norm()),
                "sum6_rel_l2_vs_bf16": float((y16 - rs).norm() / rs.norm())}
for spe in (4, 6, 12):   # other group sizes give the same result
    tm = temps(spe)
    _, ys = run_both(x, idx, [xslots[i] for i in idx], wts16, qptrs, tm, spe)
    res["batch"][f"spe{spe}_vs_spe{spe0}"] = float((ys - y16).norm() / y16.norm())
print(json.dumps(res["batch"]), flush=True)
del qpool, xbufs; torch.cuda.empty_cache()

# ---------------------------------------------------------------- (2) speed: 42 "layers" in one CUDA graph
NP = 48
pool = [(10, e) for e in range(NP)]
qpool, qptrs = build_q4k(pool)
xbufs, xslots = build_exl3(pool)
NL = 42
spes = [int(v) for v in os.environ.get("SPES", "4,6,8,12").split(",")]
speed = []
ab = torch.tensor([1.0, 0.0], device=dev); remote = torch.ones(NE, dtype=torch.bool, device=dev); stats = torch.zeros(4, dtype=torch.int64, device=dev)
for T in (1, 4):
    xs = [xin(10 + (l % 30), T) for l in range(NL)]
    for ng in (2, 4, 6, 8, 10, 12):
        if T == 1 and ng > 8: continue
        ids_l, w_l, slq_l, slx_l = [], [], [], []
        for l in range(NL):
            ex = [(l * ng + k) % NP for k in range(ng)]
            ids = torch.tensor([[ex[(t * 8 + k) % ng] if k < ng else -1 for k in range(8)] for t in range(T)], dtype=torch.int32, device=dev)
            if ng >= 8:
                ids = torch.tensor([[ex[(t + k) % ng] for k in range(8)] for t in range(T)], dtype=torch.int32, device=dev)
            ids_l.append(ids); w_l.append(torch.rand(T, 8, device=dev) * 0.3)
            sq = torch.full((NE,), -1, dtype=torch.int32); sx = torch.full((NE,), -1, dtype=torch.int32)
            for e in ex: sq[e] = e; sx[e] = xslots[e]
            slq_l.append(sq.to(dev)); slx_l.append(sx.to(dev))
        for spe in spes:
            tm = temps(spe)
            fmt = torch.zeros(1, dtype=torch.int32, device=dev)
            ys = [torch.zeros(T, H, device=dev) for _ in range(NL)]
            slot_cur = [torch.zeros(NE, dtype=torch.int32, device=dev) for _ in range(NL)]
            def body():
                for l in range(NL):
                    ext.assign(ids_l[l], w_l[l], slot_cur[l], ab, 2, remote, glist, gcount, gw, stats)
                    ext.q4k_moe(xs[l], glist, gcount, gw, qptrs, hbuf, ys[l], fmt)
                    xext.exl3_moe_hf(xs[l], glist, gcount, gw, fmt, xtab, xkb, *tm, xlocks, ys[l], spe, 10.0)
            for l in range(NL): slot_cur[l].copy_(slq_l[l])
            body(); torch.cuda.synchronize()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                body()
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
            out = {"T": T, "n_gpu_experts": ng, "spe": spe}
            for name, f, slots in (("q4k", 0, slq_l), ("exl3", 1, slx_l), ("none_q4k_gate", 0, None), ("none_exl3_gate", 1, None)):
                fmt.fill_(f)
                for l in range(NL):
                    if slots is None: slot_cur[l].fill_(-1)
                    else: slot_cur[l].copy_(slots[l])
                torch.cuda.synchronize()
                for _ in range(3): g.replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                n = 30; e0.record()
                for _ in range(n): g.replay()
                e1.record(); torch.cuda.synchronize()
                out[name + "_us_per_layer"] = round(e0.elapsed_time(e1) * 1e3 / n / NL, 1)
                if slots is not None: out[name + "_gcount"] = int(gcount.item())
            kb_cpu = xkb.cpu()
            xb = np.mean([sum(SH * k // 8 for SH, k in zip((H * I, H * I, I * H), [int(kb_cpu[p, xslots[e]]) for p in range(3)])) for e in range(NP)])
            out["bytes_per_expert_q4k_MB"] = round((2 * I * GRB + H * DRB) / 1e6, 2); out["bytes_per_expert_exl3_MB"] = round(xb / 1e6, 2)
            out["q4k_eff_GBs"] = round(ng * (2 * I * GRB + H * DRB) / (out["q4k_us_per_layer"] * 1e3), 1)
            out["exl3_eff_GBs"] = round(ng * xb / (out["exl3_us_per_layer"] * 1e3), 1)
            out["exl3_over_q4k"] = round(out["exl3_us_per_layer"] / out["q4k_us_per_layer"], 3)
            speed.append(out); print(json.dumps(out), flush=True)
            del g
res["speed"] = speed
json.dump(res, open(OUT, "w"), indent=1)
print("TEST_EXL3_DONE", flush=True)
