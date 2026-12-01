#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Analyze route_dump output: per-layer expert-usage skew (calib/holdout split), window unions, rank weights, temporal reuse.
import struct, sys, json, collections
import numpy as np
f = open(sys.argv[1], "rb"); recs = collections.defaultdict(dict); chunk = None
while True:
    b = f.read(4)
    if len(b) < 4: break
    nl = struct.unpack("<i", b)[0]
    if nl == -1: chunk = struct.unpack("<q", f.read(8))[0]; continue
    name = f.read(nl).decode(); ty = struct.unpack("<i", f.read(4))[0]; ne0, ne1 = struct.unpack("<qq", f.read(16))
    dt = {0: np.float32, 26: np.int32, 1: np.float16}.get(ty, np.int32 if "topk" in name else np.float32)
    raw = f.read(ne0 * ne1 * np.dtype(dt).itemsize)
    if len(raw) < ne0 * ne1 * np.dtype(dt).itemsize: break
    a = np.frombuffer(raw, dtype=dt).reshape(ne1, ne0)
    if " " in name: continue
    kind, il = name.rsplit("-", 1); recs[(kind, int(il))][chunk] = a
NE, K, W = 384, 6, 4
out = {}
layers = sorted({il for (k, il) in recs if k == "ffn_moe_topk"})
for il in layers:
    t = recs[("ffn_moe_topk", il)]; chunks = sorted(c for c in t if all(c in recs[(k, il)] for k in ("ffn_moe_weights_norm",)))
    wk = ("ffn_moe_weights_norm", il)
    calib = [c for c in chunks if c % 4 in (0, 1)]; hold = [c for c in chunks if c % 4 in (2, 3)]
    cnt = np.bincount(np.concatenate([t[c].ravel() for c in calib]), minlength=NE)
    order = np.argsort(-cnt)
    H = np.concatenate([t[c] for c in hold]); hc = np.bincount(H.ravel(), minlength=NE)
    cov = {}
    for p in (10, 18, 25, 35, 44, 50):
        top = order[: int(NE * p / 100)]; cov[f"{p}%"] = round(float(hc[top].sum() / hc.sum()), 3)
    allc = np.bincount(np.concatenate([t[c].ravel() for c in chunks]), minlength=NE)
    s = np.sort(allc)[::-1]; cum = np.cumsum(s) / s.sum()
    oracle = {f"{p}%": round(float(cum[int(NE * p / 100) - 1]), 3) for p in (18, 44)}
    un = []; prev1 = []; prev8 = []
    for c in chunks:
        a = t[c]
        for i in range(0, len(a) - W + 1, W): un.append(len(set(a[i:i + W].ravel())))
        for i in range(8, len(a)):
            cur = set(a[i]); prev1.append(len(cur & set(a[i - 1])) / K); prev8.append(len(cur & set(a[i - 8:i].ravel())) / K)
    r = dict(tokens=int(sum(len(t[c]) for c in chunks)), holdout_coverage_by_calib_top=cov, oracle_coverage=oracle,
             union_per_4tok=round(float(np.mean(un)), 2), reuse_prev1=round(float(np.mean(prev1)), 3), reuse_prev8=round(float(np.mean(prev8)), 3))
    if wk in recs:
        Wt = np.concatenate([recs[wk][c] for c in chunks]).astype(np.float64)
        Ws = -np.sort(-Wt, axis=1); tot = Ws.sum(1, keepdims=True)
        r["weight_share_by_rank"] = [round(float(x), 3) for x in (Ws / tot).mean(0)]
        r["weights_tensor"] = wk[0]
    out[f"L{il}"] = r; print(il, json.dumps(r), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
