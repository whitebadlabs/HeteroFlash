#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-23 HeteroFlash truncated-expert fallback: build per-expert truncated copies (CPU only, workstation).
  trunc_build.py OUTDIR L1 [L2 ...]          env NS=256,512  LAM=1.0  THREADS=48
Per MoE layer L and routed expert e (GLM-5.3-Flash, H 4096, I 2048, 288 experts, layers 3..44):
  inputs  = calibration captures data/xcap/xcap_*.npz (imatrix calibration text, NOT the eval set): x, ids, w per token;
            24 picks per token = 8 captured + 16 next by router score (near-miss, pseudo-weight 2.5 s_e / sum_top8 s), as sur3.py
  target  = BF16 expert output (BF16 GGUF, O_DIRECT reads), weights w^2
  neurons = top-N by sum(w^2 h^2) * ||D[:, i]||^2 on BF16 activations (sur3.py rule)
  gate/up = the SERVED Q4_K rows of those neurons (sliced byte-exact from the G0 GGUF the workstation + Spark serve)
  down    = ridge LS refit (+ bias) on activations of the dequantized Q4_K gate/up rows: (A'A + lam*mean_diag*I) X = A'F +
            lam*mean_diag*X0, X0 = [D[:, sel]^T ; trunc bias] (sur3.py "ls<lam>"); then requantized to Q4_K (ggml
            quantize_chunk, imatrix = sum w^2 h^2 per input column), one 256-superblock per row at N=256.
  Validation (reported, not used for the output): the same fit on cal tokens only (even 1024-blocks), scored on holdout
  captured weak picks (odd blocks, rank >= K, t >= 64) with the QUANTIZED down; vs skip and the x64 mean table.
Output per (L, N): OUTDIR/L{L}_N{N}.bin  288 fixed records [gate rows N x 2304 B | up rows N x 2304 B | down 4096 x (N/256*144) B
  | bias 4096 f32], OUTDIR/L{L}_N{N}.json (ok flags, sel, per-expert holdout errors). Experts with < 64 fit picks: ok = 0."""
import ctypes, glob, json, mmap, os, sys, time
import numpy as np
import torch
sys.path.insert(0, "/data/tools/llama.cpp/gguf-py")
import gguf

NT = int(os.environ.get("THREADS", "48")); torch.set_num_threads(NT)
W = "/data/ws/expert-imp"
H, I, NE, FIRST, S24, EXCL, BLK, CH = 4096, 2048, 288, 3, 24, 64, 1024, 16
Q4 = "/data/models/gguf/GLM-5.3-Flash-Q8attn-G0_q4kimexp.gguf"     # es serves this: plain pread only, NEVER fadvise
BF = "/data/models/gguf/GLM-5.3-Flash-BF16.gguf"
XC = sorted(glob.glob(f"{W}/data/xcap/xcap_*.npz"))
TAB = np.load(f"{W}/out2/expert_mean_imx5_x64.npy", mmap_mode="r")
NS = [int(v) for v in os.environ.get("NS", "256,512").split(",")]
LAM = float(os.environ.get("LAM", "1.0"))
OUT = sys.argv[1]; LAYERS = [int(a) for a in sys.argv[2:]]
os.makedirs(OUT, exist_ok=True)
GG = ctypes.CDLL("/data/tools/llama.cpp/build/bin/libggml-base.so")
GG.ggml_quantize_chunk.restype = ctypes.c_size_t
GG.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
Q4K_T, BQ4 = 12, 144

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def cached_gb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("Cached:"):
            return int(ln.split()[1]) / 2**20

def guard():
    c = cached_gb()
    if c < 200:
        log(f"ABORT: Cached {c:.1f} GB < 200 GB"); sys.exit(3)
    return c

def fadv(path):
    fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)

BUF = mmap.mmap(-1, 300 << 20)
_fds = {}
def read_direct(path, off, n):
    fd = _fds.get(path)
    if fd is None:
        fd = _fds[path] = os.open(path, os.O_RDONLY | os.O_DIRECT)
    a0 = off & ~4095; a1 = (off + n + 4095) & ~4095
    assert a1 - a0 <= len(BUF)
    got = os.preadv(fd, [memoryview(BUF)[: a1 - a0]], a0)
    assert got >= off + n - a0
    return np.frombuffer(BUF, np.uint8, n, off - a0).copy()
_cfd = {}
def read_cached(path, off, n):
    fd = _cfd.get(path)
    if fd is None:
        fd = _cfd[path] = os.open(path, os.O_RDONLY)
    b = os.pread(fd, n, off); assert len(b) == n
    return np.frombuffer(b, np.uint8)

def gguf_index(path):
    r = gguf.GGUFReader(path, "r"); out = {}
    for t in r.tensors:
        out[t.name] = (int(t.data_offset), int(t.n_bytes), t.tensor_type.name, [int(s) for s in t.shape])
    del r
    return out
IDX4, IDXB = gguf_index(Q4), gguf_index(BF)
PN = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")

def deq_q4k(raw):                        # uint8 [..., k*144] -> f32 [..., k*256] (gguf-py / ggml layout)
    lead = raw.shape[:-1]; b = raw.reshape(-1, 144); n = b.shape[0]
    d = b[:, 0:2].contiguous().view(torch.float16).float(); dm = b[:, 2:4].contiguous().view(torch.float16).float()
    s = b[:, 4:16].int(); dd, m, md = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc = torch.cat([dd & 63, (md & 15) | ((dd >> 2) & 48)], 1).float()
    mn = torch.cat([m & 63, (md >> 4) | ((m >> 2) & 48)], 1).float()
    qs = b[:, 16:144].reshape(n, 4, 1, 32)
    q = torch.cat([qs & 15, qs >> 4], 2).reshape(n, 8, 32).float()
    y = (d * sc).unsqueeze(-1) * q - (dm * mn).unsqueeze(-1)
    return y.reshape(*lead, -1)

def quant_q4k(Wm, imat):                 # f32 [rows, n] (n % 256 == 0) -> uint8 [rows, n/256*144]
    Wm = np.ascontiguousarray(Wm, np.float32); rows, n = Wm.shape
    out = np.zeros((rows, n // 256 * BQ4), np.uint8)
    im = np.ascontiguousarray(imat, np.float32)
    sz = GG.ggml_quantize_chunk(Q4K_T, Wm.ctypes.data, out.ctypes.data, 0, rows, n, im.ctypes.data)
    assert sz == out.nbytes, (sz, out.nbytes)
    return out

def act(g, u):
    g = g.clamp(max=10.0); u = u.clamp(-10.0, 10.0)
    return g * torch.sigmoid(g) * u

def load_layer(L):
    li = L - FIRST; xs, ids, ws = [], [], []
    for f in XC:
        z = np.load(f); xs.append(z[f"x_{li}"]); ids.append(z[f"ids_{li}"].astype(np.int64)); ws.append(z[f"w_{li}"].astype(np.float32)); z.close(); fadv(f)
    X = torch.from_numpy(np.concatenate(xs).view(np.int16)).view(torch.bfloat16)          # [N, H] bf16
    IDS = torch.from_numpy(np.concatenate(ids)); Wt = torch.from_numpy(np.concatenate(ws))
    N = X.shape[0]
    o, n, ty, _ = IDXB[f"blk.{L}.ffn_gate_inp.weight"]; Wg = torch.from_numpy(read_direct(BF, o, n).view(np.float32).reshape(NE, H).copy())
    o, n, ty, _ = IDXB[f"blk.{L}.exp_probs_b.bias"]; bb = torch.from_numpy(read_direct(BF, o, n).view(np.float32).copy())
    s = torch.sigmoid(X.float() @ Wg.T)
    order = torch.argsort(-(s + bb), dim=1)
    match = float((torch.sort(order[:, :8], 1).values == torch.sort(IDS, 1).values).all(1).float().mean())
    ssum = s.gather(1, IDS).sum(1, keepdim=True)
    aug = order[:, 8:S24]
    IDS24 = torch.cat([IDS, aug], 1); W24 = torch.cat([Wt, 2.5 * s.gather(1, aug) / ssum], 1)
    rank = torch.argsort(torch.argsort(-Wt, dim=1, stable=True), dim=1, stable=True)
    R24 = torch.cat([rank, torch.full((N, S24 - 8), 99)], 1)
    tok = torch.arange(N); blk = tok // BLK
    return dict(X=X, IDS24=IDS24, W24=W24, R24=R24, N=N, late=tok >= EXCL, cal=blk % 2 == 0, hold=blk % 2 == 1, match=match)

def fit(hq, F, om, Dsel, lam):
    """ridge LS refit of down (+bias) toward the plain-truncation solution. hq [n,N], F [n,H], om [n], Dsel [H,N] -> D' [H,N], b [H]"""
    so = om.sum().clamp(min=1e-12)
    b0 = (om[:, None] * (F - hq @ Dsel.T)).sum(0) / so
    X0 = torch.cat([Dsel.T, b0[None]], 0).double()                     # [N+1, H]
    A = torch.cat([hq, torch.ones_like(hq[:, :1])], 1).double() * om.sqrt().double()[:, None]
    AtA = A.T @ A; md = AtA.diagonal().mean()
    AtF = A.T @ (F.double() * om.sqrt().double()[:, None])
    Xs = torch.linalg.solve(AtA + lam * md * torch.eye(AtA.shape[0], dtype=torch.float64), AtF + lam * md * X0)
    return Xs[:-1].T.float().contiguous(), Xs[-1].float()

for L in LAYERS:
    if all(os.path.exists(f"{OUT}/L{L:02d}_N{n}.json") for n in NS):
        log("skip", L); continue
    t0 = time.time(); guard(); d = load_layer(L); li = L - FIRST
    X, IDS24, W24, R24, N = d["X"], d["IDS24"], d["W24"], d["R24"], d["N"]
    Mtab = torch.from_numpy(np.asarray(TAB[li], np.float32))
    flat = IDS24.reshape(-1); order = torch.argsort(flat, stable=True); cnt = torch.bincount(flat, minlength=NE)
    starts = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)])
    outs = {n: open(f"{OUT}/L{L:02d}_N{n}.bin.tmp", "wb") for n in NS}
    meta = {n: {"L": L, "N": n, "lam": LAM, "ok": [], "sel": [], "n_fit": [], "n_fit_cal": []} for n in NS}
    agg = {K: {"skip": 0.0, "mean": 0.0, **{f"t{n}": 0.0 for n in NS}, **{f"t{n}_nofit": 0.0 for n in NS}} for K in (4, 5)}
    perr = {n: {K: [] for K in (4, 5)} for n in NS}; pskip = {K: [] for K in (4, 5)}; pmean = {K: [] for K in (4, 5)}
    off = {p: IDXB[f"blk.{L}.{PN[p]}.weight"] for p in range(3)}
    off4 = {p: IDX4[f"blk.{L}.{PN[p]}.weight"] for p in range(3)}
    for p in range(3):
        assert off[p][2] == "BF16" and off4[p][2] == "Q4_K", (off[p], off4[p])
    gb = I * (H // 256) * BQ4                                              # Q4_K bytes per gate/up expert matrix
    assert off4[0][1] == NE * gb
    for e0 in range(0, NE, CH):
        c = min(CH, NE - e0)
        Wb = []
        for p in range(3):
            o, nb, _, _ = off[p]; per = nb // NE
            Wb.append(torch.from_numpy(read_direct(BF, o + e0 * per, c * per).view(np.int16)).view(torch.bfloat16).view(c, *((I, H) if p < 2 else (H, I))))
        for i in range(c):
            e = e0 + i
            pk = order[starts[e]:starts[e + 1]]; t, j = pk // S24, pk % S24
            m = d["late"][t]; t, j = t[m], j[m]
            G, U, D = Wb[0][i], Wb[1][i], Wb[2][i]
            Xe = X[t]
            hb = act((Xe @ G.T).float(), (Xe @ U.T).float())               # [n, I]
            F = (hb.to(torch.bfloat16) @ D.T).float()                      # [n, H] BF16 expert output
            om = W24[t, j] ** 2
            Df = D.float(); dn = (Df ** 2).sum(0)
            fm_all = torch.ones_like(om, dtype=torch.bool); fm_cal = d["cal"][t]
            ev = {K: d["hold"][t] & (j < 8) & (R24[t, j] >= K) for K in (4, 5)}
            for K in (4, 5):
                q = ev[K]; w2 = om[q][:, None]
                es, em = float((w2 * F[q] ** 2).sum()), float((w2 * (F[q] - Mtab[e]) ** 2).sum())
                agg[K]["skip"] += es; agg[K]["mean"] += em; pskip[K].append(es); pmean[K].append(em)
            graw = read_cached(Q4, off4[0][0] + e * gb, gb).reshape(I, -1); uraw = read_cached(Q4, off4[1][0] + e * gb, gb).reshape(I, -1)
            gq = deq_q4k(torch.from_numpy(graw.copy())).view(I, H); uq = deq_q4k(torch.from_numpy(uraw.copy())).view(I, H)
            Xf = Xe.float()
            for n in NS:
                res = {}
                for nm, fm in (("cal", fm_cal), ("all", fm_all)):
                    if int(fm.sum()) < 64:
                        res[nm] = None; continue
                    imp = (om[fm][:, None] * hb[fm] ** 2).sum(0) * dn
                    sel = torch.sort(imp.topk(n).indices).values
                    hq = act(Xf @ gq[sel].T, Xf @ uq[sel].T)                # [n_e, N] served Q4_K rows
                    Dp, bias = fit(hq[fm], F[fm], om[fm], Df[:, sel], LAM)
                    imat = (om[fm][:, None] * hq[fm] ** 2).sum(0) + 1e-12
                    dq = quant_q4k(Dp.numpy(), imat.numpy())
                    Dq = deq_q4k(torch.from_numpy(dq)).view(H, n)
                    res[nm] = (sel, hq, Dq, bias, dq)
                for K in (4, 5):
                    q = ev[K]; w2 = om[q][:, None]
                    if res["cal"] is None:
                        er = float((w2 * (F[q] - Mtab[e]) ** 2).sum()); agg[K][f"t{n}_nofit"] += er
                    else:
                        sel, hq, Dq, bias, _ = res["cal"]
                        er = float((w2 * (F[q] - (hq[q] @ Dq.T + bias)) ** 2).sum())
                    agg[K][f"t{n}"] += er; perr[n][K].append(er)
                M = meta[n]; M["n_fit"].append(int(fm_all.sum())); M["n_fit_cal"].append(int(fm_cal.sum()))
                rb = (H // 256) * BQ4
                rec = bytearray(2 * n * rb + H * (n // 256) * BQ4 + H * 4)
                if res["all"] is None:
                    M["ok"].append(0); M["sel"].append([])
                else:
                    sel, hq, Dq, bias, dq = res["all"]; s_ = sel.numpy()
                    a = 0
                    rec[a:a + n * rb] = graw[s_].tobytes(); a += n * rb
                    rec[a:a + n * rb] = uraw[s_].tobytes(); a += n * rb
                    rec[a:a + dq.nbytes] = dq.tobytes(); a += dq.nbytes
                    rec[a:a + H * 4] = bias.numpy().astype(np.float32).tobytes()
                    M["ok"].append(1); M["sel"].append(s_.tolist())
                outs[n].write(rec)
            del hb, F, Xe, Xf, gq, uq
        del Wb
    for n in NS:
        fh = outs[n]; fh.flush(); os.fsync(fh.fileno()); fh.close()
        os.replace(f"{OUT}/L{L:02d}_N{n}.bin.tmp", f"{OUT}/L{L:02d}_N{n}.bin"); fadv(f"{OUT}/L{L:02d}_N{n}.bin")
        M = meta[n]
        M["err"] = {str(K): {"skip": pskip[K], "mean": pmean[K], "trunc": perr[n][K]} for K in (4, 5)}
        M["agg"] = {str(K): {k: v for k, v in agg[K].items() if k in ("skip", "mean", f"t{n}", f"t{n}_nofit")} for K in (4, 5)}
        M["router_match"] = d["match"]; M["sec"] = round(time.time() - t0, 1)
        with open(f"{OUT}/L{L:02d}_N{n}.json.tmp", "w") as f:
            json.dump(M, f)
        os.replace(f"{OUT}/L{L:02d}_N{n}.json.tmp", f"{OUT}/L{L:02d}_N{n}.json"); fadv(f"{OUT}/L{L:02d}_N{n}.json")
    s = " ".join(f"K{K}: mean {1 - agg[K]['mean'] / agg[K]['skip']:.3f} " + " ".join(f"t{n} {1 - agg[K][f't{n}'] / agg[K]['skip']:.3f}" for n in NS) for K in (4, 5))
    log(f"L{L} removed (holdout, cal fit) {s}; router match {d['match']:.5f}; {time.time() - t0:.0f} s; cached {guard():.0f} GB")
log("DONE", LAYERS)
