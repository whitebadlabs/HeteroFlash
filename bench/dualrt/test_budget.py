# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# 2026-11-26 hook_budget unit test (GPU): tier_kernel with the per-(layer, expert) K table kx.
# 1 kx empty / all -1 / all = K: bitwise equal to hook_late's tier (all outputs, stats[0..7]) on random + captured windows (opt 0 and 1)
# 2 random kx (values -1, 0..8): ids_x / ids_m vs a Python reference (core = rank < kx_e or K, w >= tau sum; union; mean),
#   stats[8] tokens, [9] executed picks, [10] core, [11] union; opt 0 vs 1 equal
# 3 CUDA graph: capture with one kx table, change the device buffer, replay -> new table's result
import glob, json, os, sys
import numpy as np, torch
from torch.utils.cpp_extension import load
NEW, OLD, XCAP = sys.argv[1], sys.argv[2], sys.argv[3]
newx = load(name="hf_drt_budget_test", sources=[os.path.join(NEW, "hf_drt.cu")], extra_include_paths=[NEW], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
oldx = load(name="hf_drt_late_test", sources=[os.path.join(OLD, "hf_drt.cu")], extra_include_paths=[OLD], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
dev = torch.device("cuda"); NE, MAXT, MAXGI = 288, 16, 32
g = torch.Generator().manual_seed(4321); np.random.seed(11)
kmax = torch.full((42,), 8, dtype=torch.int32, device=dev); ostat = torch.zeros(8, dtype=torch.int64, device=dev)
E = torch.empty(0, dtype=torch.int32, device=dev)

def outs(ids, nst):
    return dict(ids_x=torch.full_like(ids, -7), ids_m=torch.full_like(ids, -7), remote=torch.zeros(NE, dtype=torch.bool, device=dev),
                glist=torch.full((64,), -9, dtype=torch.int32, device=dev), gcount=torch.full((1,), -9, dtype=torch.int32, device=dev),
                gw=torch.full((64 * MAXT,), 5.0, device=dev), ilist=torch.full((MAXGI,), -9, dtype=torch.int32, device=dev),
                icount=torch.full((1,), -9, dtype=torch.int32, device=dev), iw=torch.full((MAXGI * MAXT,), 5.0, device=dev),
                stats=torch.zeros(nst, dtype=torch.int64, device=dev))

def run(x, ids, w, K, prm, so, rm, iu, ab, mode, om, kx=None):
    kmax.fill_(K); o = outs(ids, 8 if x is oldx else 12)
    opt = torch.tensor([om] + [0] * 7, dtype=torch.int32, device=dev)
    a = [ids, w, kmax, 0, prm, so, rm, iu, ab, mode, o["ids_x"], o["ids_m"], o["remote"], o["glist"], o["gcount"], o["gw"], o["ilist"], o["icount"], o["iw"], o["stats"], opt, ostat]
    if x is newx: a.append(E if kx is None else kx)
    x.tier(*a); return o

def same(a, b):
    for k in a:
        va, vb = a[k], b[k]
        if k == "stats": va, vb = va[:8], vb[:8]
        if va.dtype == torch.float32: va, vb = va.view(torch.int32), vb.view(torch.int32)
        if not torch.equal(va, vb): return k
    return None

def rand_case():
    T = int(torch.randint(1, MAXT + 1, (1,), generator=g)) if torch.rand(1, generator=g) < 0.5 else int(torch.randint(1, 5, (1,), generator=g))
    ids = torch.stack([torch.randperm(NE, generator=g)[:8] for _ in range(T)])
    if torch.rand(1, generator=g) < 0.1: ids[0, int(torch.randint(0, 8, (1,), generator=g))] = -1
    w = torch.rand(T, 8, generator=g)
    if torch.rand(1, generator=g) < 0.3: w = (w * 4).round() / 4 + 0.01
    K = int(torch.randint(1, 9, (1,), generator=g))
    prm = torch.tensor([float(np.random.choice([0, 0.02, 0.1])), 0.0, float(np.random.rand() < 0.7), float(np.random.randint(0, 5)), float(np.random.rand() < 0.5), float(np.random.rand() < 0.5)])
    fr = np.random.choice([0.0, 0.4, 1.0])
    so = torch.where(torch.rand(NE, generator=g) < fr, torch.randint(0, 5000, (NE,), generator=g), torch.full((NE,), -1)).int()
    rm = (torch.rand(NE, generator=g) < np.random.rand()).int()
    iu = torch.where(torch.rand(NE, generator=g) < np.random.rand(), torch.randint(0, 3000, (NE,), generator=g), torch.full((NE,), -1)).int()
    ab = torch.tensor([float(np.random.choice([0.5, 1.0])), float(np.random.choice([-1, 0, 2]))])
    mode = int(np.random.choice([0, 1, 2]))
    if np.random.rand() < 0.5: ids = ids.int()
    return [ids.to(dev), w.to(dev), K, prm.to(dev), so.to(dev), rm.to(dev), iu.to(dev), ab.to(dev), mode]

res = {}
# ---- 1 equivalence
N = int(os.environ.get("NRAND", "6000")); bad = 0
for i in range(N):
    c = rand_case(); K = c[2]
    for om in (0, 1):
        a = run(oldx, *c, om)
        for kx in (None, torch.full((NE,), -1, dtype=torch.int32, device=dev), torch.full((NE,), K, dtype=torch.int32, device=dev)):
            b = run(newx, *c, om, kx)
            k = same(a, b)
            if k:
                bad += 1
                if bad < 5: print("EQ MISMATCH", i, om, k)
res["equiv_random"] = [N * 6, bad]
z = np.load(sorted(glob.glob(os.path.join(XCAP, "xcap_*.npz")))[0]); bad = n = 0
for li in range(0, 42, 3):
    ids_all = torch.from_numpy(z[f"ids_{li}"].astype(np.int64)); w_all = torch.from_numpy(z[f"w_{li}"])
    so = torch.full((NE,), -1, dtype=torch.int32); so[:112] = torch.arange(112, dtype=torch.int32)
    for t0 in range(0, 600, 4):
        c = [ids_all[t0:t0 + 4].contiguous().to(dev), w_all[t0:t0 + 4].contiguous().to(dev), 4, torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.float32, device=dev),
             so.to(dev), torch.zeros(NE, dtype=torch.int32, device=dev), torch.full((NE,), -1, dtype=torch.int32, device=dev), torch.tensor([0.5, -1.0], device=dev), 1]
        a = run(oldx, *c, 1); b = run(newx, *c, 1, torch.full((NE,), -1, dtype=torch.int32, device=dev)); n += 1
        if same(a, b): bad += 1
res["equiv_captured"] = [n, bad]

# ---- 2 random kx vs Python reference (res/iq2 off, D 0)
def ref(ids, w, K, tau, uni, kx):
    T = ids.shape[0]; ids = ids.cpu().numpy().astype(np.int64); w = w.cpu().numpy(); kx = kx.cpu().numpy()
    cls = np.full((T, 8), 6); pcore = np.zeros(NE, bool)
    for t in range(T):
        tot = np.float32(0)
        for j in range(8): tot = np.float32(tot + w[t, j])      # sequential fp32 sum, as the kernel
        for i in range(8):
            r = sum((w[t, j] > w[t, i]) or (w[t, j] == w[t, i] and j < i) for j in range(8)); e = ids[t, i]
            if e < 0 or e >= NE: continue
            Ke = kx[e] if kx[e] >= 0 else K
            if r < Ke and w[t, i] >= np.float32(tau) * tot: cls[t, i] = 0; pcore[e] = True
            else: cls[t, i] = 4
    for t in range(T):
        for i in range(8):
            if cls[t, i] == 4 and uni and pcore[ids[t, i]]: cls[t, i] = 1
    x = np.where(cls <= 2, ids, -1)
    return x, x.copy(), T, int((cls <= 2).sum()), int((cls == 0).sum()), int((cls == 1).sum())
bad = 0; N2 = int(os.environ.get("NKX", "3000"))
for i in range(N2):
    c = rand_case(); c[3] = torch.tensor([float(np.random.choice([0, 0.05])), 0, float(np.random.rand() < 0.8), 0, 0, 0], device=dev)
    kx = torch.randint(-1, 9, (NE,), generator=g).int().to(dev)
    x, m, T, ne, nc, nu = ref(c[0], c[1], c[2], float(c[3][0]), bool(c[3][2]), kx)
    b0 = run(newx, *c, 0, kx); b1 = run(newx, *c, 1, kx)
    ok = np.array_equal(b1["ids_x"].cpu().numpy(), x) and np.array_equal(b1["ids_m"].cpu().numpy(), m) and b1["stats"][8:].tolist() == [T, ne, nc, nu] and same(b0, b1) is None
    if not ok:
        bad += 1
        if bad < 5: print("KX MISMATCH", i, b1["stats"].tolist(), [T, ne, nc, nu])
res["kx_vs_ref"] = [N2, bad]

# ---- 3 CUDA graph: device kx changes are seen by replays
c = rand_case(); c[2] = 4; c[3] = torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.float32, device=dev); c[8] = 1
kxd = torch.full((NE,), -1, dtype=torch.int32, device=dev); o = outs(c[0], 12); opt = torch.tensor([1] + [0] * 7, dtype=torch.int32, device=dev); kmax.fill_(4)
call = lambda: newx.tier(c[0], c[1], kmax, 0, c[3], c[4], c[5], c[6], c[7], 1, o["ids_x"], o["ids_m"], o["remote"], o["glist"], o["gcount"], o["gw"], o["ilist"], o["icount"], o["iw"], o["stats"], opt, ostat, kxd)
st = torch.cuda.Stream(); torch.cuda.synchronize()
with torch.cuda.stream(st):
    call(); torch.cuda.synchronize(); gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=st): call()
torch.cuda.synchronize(); gok = True
for kv in (-1, 8, 2, 5):
    kxd.fill_(kv); gr.replay(); torch.cuda.synchronize()
    x, m, *_ = ref(c[0], c[1], 4, 0.0, True, kxd)
    gok &= np.array_equal(o["ids_x"].cpu().numpy(), x)
res["graph_ok"] = bool(gok)
res["all_ok"] = res["equiv_random"][1] == 0 and res["equiv_captured"][1] == 0 and res["kx_vs_ref"][1] == 0 and res["graph_ok"]
print(json.dumps(res))
