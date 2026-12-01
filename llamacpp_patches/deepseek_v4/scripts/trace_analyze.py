#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Full-depth routing analysis of out/routes_calib.bin (HF_ROUTE_DUMP records: i32 il, i32 T, i32 nu, T*nu i32 ids, T*nu f32 w).
# Tokens are in file order (ubatches of 8 x 512-token chunks). Rank/size on chunks 0..15, score on held-out chunks 16..31.
import json, sys, numpy as np
from collections import OrderedDict
P = sys.argv[1] if len(sys.argv) > 1 else "/data/dsv4/out/routes_calib.bin"
CTX = 512; NE = 384; EXP_MB = 35.09  # 3 x 11,698,176 B MXFP4 (weights+scales) per expert
raw = open(P, "rb").read(); off = 0; per = {}
while off < len(raw):
    il, T, nu = np.frombuffer(raw, np.int32, 3, off); off += 12
    ids = np.frombuffer(raw, np.int32, T*nu, off).reshape(T, nu); off += 4*T*nu
    w = np.frombuffer(raw, np.float32, T*nu, off).reshape(T, nu); off += 4*T*nu
    if T >= 512: per.setdefault(int(il), []).append((ids, w))
L = sorted(per); ids = {l: np.concatenate([a for a, _ in per[l]]) for l in L}; ws = {l: np.concatenate([b for _, b in per[l]]) for l in L}
N = ids[L[0]].shape[0]; nch = N // CTX; half = (nch // 2) * CTX
print(f"layers {len(L)} tokens {N} chunks {nch}", flush=True)
out = {"layers": {}, "tokens": N}
cnt_cal = np.zeros((max(L)+1, NE)); cnt_ev = np.zeros((max(L)+1, NE))
for l in L:
    a = ids[l]; cnt_cal[l] = np.bincount(a[:half].ravel(), minlength=NE); cnt_ev[l] = np.bincount(a[half:].ravel(), minlength=NE)
def cover(l, frac):
    k = int(round(frac*NE)); top = np.argsort(-cnt_cal[l])[:k]; return cnt_ev[l][top].sum() / cnt_ev[l].sum()
def lru_sim(l, gpu_set, ram_n):
    a = ids[l][half:]; hit_g = hit_r = miss = 0; lru = OrderedDict()
    for t in range(a.shape[0]):
        if t % CTX == 0: lru.clear()
        for e in a[t]:
            e = int(e)
            if e in gpu_set: hit_g += 1; continue
            if e in lru: hit_r += 1; lru.move_to_end(e)
            else:
                miss += 1; lru[e] = 1
                if len(lru) > ram_n: lru.popitem(last=False)
    n = hit_g + hit_r + miss; return hit_g/n, hit_r/n, miss/n
for l in L:
    a = ids[l]; w = ws[l]; T = a.shape[0]
    u4 = np.mean([len(np.unique(a[t:t+4])) for t in range(half, T-4, 4)])
    prev = np.mean([np.isin(a[t], a[t-1]).mean() for t in range(half+1, T) if t % CTX])
    last8 = np.mean([np.isin(a[t], a[max(t-8, t - t % CTX):t]).mean() for t in range(half+8, T, 3) if t % CTX >= 8])
    ws_sorted = -np.sort(-w, axis=1); share = (ws_sorted / ws_sorted.sum(1, keepdims=True)).mean(0)
    gpu = set(np.argsort(-cnt_cal[l])[:69].tolist())
    g, r, m = lru_sim(l, gpu, 99)
    out["layers"][l] = dict(cover={f: round(float(cover(l, f)), 4) for f in (0.10, 0.18, 0.25, 0.35, 0.44, 0.50)},
                           union4=round(float(u4), 2), reuse_prev=round(float(prev), 4), reuse_last8=round(float(last8), 4),
                           rank_share=[round(float(x), 3) for x in share], lru18_26=[round(g, 4), round(r, 4), round(m, 4)],
                           used=int((cnt_cal[l] + cnt_ev[l] > 0).sum()))
    print(l, json.dumps(out["layers"][l]), flush=True)
# global tiering: experts ranked by calib frequency across all layers (per-route share), budgets in experts
learned = [l for l in L if l >= 3]
def glob(budget_gpu, budget_ram):
    keys = [(cnt_cal[l][e] / cnt_cal[l].sum(), l, e) for l in L for e in range(NE)]
    keys.sort(reverse=True)
    tier = {}
    for i, (_, l, e) in enumerate(keys): tier[(l, e)] = 0 if i < budget_gpu else (1 if i < budget_gpu + budget_ram else 2)
    tot = np.zeros(3)
    for l in L:
        for e in range(NE): tot[tier[(l, e)]] += cnt_ev[l][e]
    return (tot / tot.sum()).round(4).tolist()
for gb_gpu, gb_ram in [(140, 0), (140, 200), (100, 200), (150, 215)]:
    ng, nr = int(gb_gpu*1000/EXP_MB), int(gb_ram*1000/EXP_MB)
    out[f"global_gpu{gb_gpu}_ram{gb_ram}"] = dict(n_gpu=ng, n_ram=nr, share_gpu_ram_nvme=glob(ng, nr))
    print(f"global static GPU {gb_gpu} GB ({ng} exp) + RAM {gb_ram} GB ({nr}): routes on GPU/RAM/NVMe = {out[f'global_gpu{gb_gpu}_ram{gb_ram}']['share_gpu_ram_nvme']}", flush=True)
def agg(key, idx=None, f=None):
    v = [out["layers"][l][key] if idx is None else out["layers"][l][key][idx] for l in learned]
    return round(float(np.mean(v)), 4), round(float(np.min(v)), 4), round(float(np.max(v)), 4)
summ = {"cover18": agg("cover", None) if False else None}
summ = {f"cover{int(f*100)}": [round(float(np.mean([out['layers'][l]['cover'][f] for l in learned])), 4),
                               round(float(np.min([out['layers'][l]['cover'][f] for l in learned])), 4),
                               round(float(np.max([out['layers'][l]['cover'][f] for l in learned])), 4)] for f in (0.10, 0.18, 0.25, 0.35, 0.44, 0.50)}
summ.update(union4=agg("union4"), reuse_prev=agg("reuse_prev"), reuse_last8=agg("reuse_last8"),
            lru_gpu=agg("lru18_26", 0), lru_ram=agg("lru18_26", 1), lru_nvme=agg("lru18_26", 2),
            rank_share=[round(float(np.mean([out["layers"][l]["rank_share"][i] for l in learned])), 3) for i in range(6)])
out["learned_summary_mean_min_max"] = summ
print("LEARNED SUMMARY", json.dumps(summ), flush=True)
json.dump(out, open("/data/dsv4/out/trace_analysis.json", "w"), indent=1, default=float)
