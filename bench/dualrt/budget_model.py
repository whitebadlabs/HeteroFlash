#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 expert budget (hook_budget): offline routing tables + allocation of per-layer K (a) and per-(layer, expert) K (b).
  budget_model.py tables XCAP_DIR OUT.npz
      xcap decode routing (ids, w per MoE layer), windows of T=4 consecutive tokens, union rule: expert e's picks in a window are
      executed iff some pick of e there has rank < kx_e (separable per expert). Saves H[l,e,r,m] = picks of e at rank r whose
      window-min-rank of e is m, G[l,e,m] = (window, e) pairs with min rank m, tokens/windows per layer.
  budget_model.py alloc TABLES.npz MAP.csv LAYER_SUMMARY.json CAL.json OUTDIR
      CAL.json: {"bands": {name: [layers]}, "ref": {...pass}, "passes": {name: {"kl": x, "exec_layer": {L: picks/token}, ...}}}
      with passes ref, <band>_k3, <band>_k5 (rest at K 4). Writes OUTDIR/alloc.json + kx CSVs + phase-2 entries (stdout lines).
Value model (b): u[l,e,r] = alpha_b * g[l,e,r]; g = per-pick stand-in error (err_tabx - err_q4, analysis2 expert_map.csv, rank 4 and
ranks 5-7, shrunk to the layer mean with N0 20) / layer mean MoE energy per token; rank 3 = beta_b * g(rank 4). alpha_b from the band's
measured K4->K5 subset KL change, beta_b from its K4->K3 change. Cost = executed picks per token (sim, scaled to live by the ref ratio)."""
import csv, itertools, json, os, sys
import numpy as np

NE, L0, L1, T = 288, 3, 44, 4
LAYERS = list(range(L0, L1 + 1)); NL = len(LAYERS)


def tables(xdir, out):
    import glob
    H = np.zeros((NL, NE, 8, 9), np.int64); G = np.zeros((NL, NE, 9), np.int64); ntok = np.zeros(NL, np.int64); nwin = np.zeros(NL, np.int64)
    for f in sorted(glob.glob(os.path.join(xdir, "xcap_*.npz"))):
        z = np.load(f)
        for li in range(NL):
            if f"ids_{li}" not in z.files:
                continue
            ids = z[f"ids_{li}"].astype(np.int64); w = z[f"w_{li}"].astype(np.float32)
            n = (ids.shape[0] // T) * T; ids, w = ids[:n], w[:n]
            order = np.argsort(-w, axis=1, kind="stable"); rank = np.empty_like(order); np.put_along_axis(rank, order, np.arange(8)[None, :].repeat(n, 0), 1)
            win = np.repeat(np.arange(n // T), T)[:, None].repeat(8, 1)
            ok = (ids >= 0) & (ids < NE)
            e, r, wi = ids[ok], rank[ok], win[ok]
            key = wi * NE + e
            mr = np.full((n // T) * NE, 8, np.int64); np.minimum.at(mr, key, r)
            m = mr[key]
            np.add.at(H[li], (e, r, m), 1)
            u = np.unique(key); np.add.at(G[li], (u % NE, mr[u]), 1)
            ntok[li] += n; nwin[li] += n // T
        print(f, "tokens/layer", ntok[0], flush=True)
    np.savez(out, H=H, G=G, ntok=ntok, nwin=nwin)


class Sim:
    def __init__(self, path):
        z = np.load(path); self.H, self.G, self.ntok, self.nwin = z["H"].astype(float), z["G"].astype(float), z["ntok"], z["nwin"]
        # exec[l,e,k,r] picks/token executed when e's threshold is k (k 0..8); reads[l,e,k] (e read) per window
        cs = np.concatenate([np.zeros(self.H.shape[:3] + (1,)), np.cumsum(self.H, axis=3)], axis=3)   # [l,e,r,k] = sum_{m<k}
        self.exec = np.transpose(cs, (0, 1, 3, 2)) / self.ntok[:, None, None, None]                    # [l,e,k,r]
        cg = np.concatenate([np.zeros(self.G.shape[:2] + (1,)), np.cumsum(self.G, axis=2)], axis=2)
        self.reads = cg / self.nwin[:, None, None]                                                       # [l,e,k]
        self.ntot = self.H.sum(axis=3) / self.ntok[:, None, None]                                        # [l,e,r] picks/token

    def cost(self, kx):   # kx [NL, NE] ints -> exec picks/token per layer, reads (U) per window per layer
        li = np.arange(NL)[:, None]; ei = np.arange(NE)[None, :]
        ex = self.exec[li, ei, kx].sum(-1).sum(-1); rd = self.reads[li, ei, kx].sum(-1)
        return ex, rd


def load_g(map_csv, lsum_json, N0=20.0):
    ls = json.load(open(lsum_json)); g = np.zeros((NL, NE, 8))
    rows = list(csv.DictReader(open(map_csv)))
    by = {}
    for r in rows:
        by.setdefault(int(r["layer"]), []).append(r)
    for L, rs in by.items():
        li = L - L0
        rs.sort(key=lambda r: int(r["expert"]))
        f = lambda k: np.array([float(r[k]) for r in rs])
        nw4, nw5, npk = f("n_weak4"), f("n_weak5"), f("n_picks")
        s4 = np.maximum(f("err_tabx4") - f("err_q44"), 0) * nw4; s5 = np.maximum(f("err_tabx5") - f("err_q45"), 0) * nw5
        n4 = np.maximum(nw4 - nw5, 0); r4 = np.maximum(s4 - s5, 0)
        m4 = r4.sum() / max(n4.sum(), 1); m5 = s5.sum() / max(nw5.sum(), 1)
        e4 = (r4 + N0 * m4) / (n4 + N0); e5 = (s5 + N0 * m5) / (nw5 + N0)
        tok = npk.sum() / 8.0
        E = (f("err_tabx5") * nw5).sum() / ls[str(L)]["rel_tabx5"]      # layer MoE output energy (sum over the map's tokens)
        etok = E / tok
        g[li, :, 4] = e4 / etok; g[li, :, 5:] = (e5 / etok)[:, None]; g[li, :, 3] = e4 / etok   # rank 3 scaled by beta later
    return g


def alloc(tab, map_csv, lsum, calf, outdir):
    os.makedirs(outdir, exist_ok=True)
    S = Sim(tab); g = load_g(map_csv, lsum); cal = json.load(open(calf))
    bands = {b: [int(L) for L in Ls] for b, Ls in cal["bands"].items()}
    P = cal["passes"]; ref = P["ref"]
    kl0 = ref["kl"]
    live_ref = np.array([ref["exec_layer"][str(L)] for L in LAYERS])
    k4 = np.full((NL, NE), 4, int)
    sim_ref, simU_ref = S.cost(k4)
    scale = live_ref.sum() / sim_ref.sum()
    rep = {"kl_ref": kl0, "live_exec_ref_mean": live_ref.mean(), "sim_exec_ref_mean": sim_ref.mean(), "sim_to_live": scale,
           "sim_U_ref_mean": simU_ref.mean(), "bands": {}}
    # --- per-band measured deltas + model fit
    alpha = np.zeros(NL); beta = np.ones(NL); meas = {}
    li_ = np.arange(NL)[:, None]; ei_ = np.arange(NE)[None, :]
    def dval(kxa, kxb, mask, ranks):   # sum over masked layers of sum_r g * (exec(kxa) - exec(kxb)) for ranks
        da = S.exec[li_, ei_, kxa] - S.exec[li_, ei_, kxb]            # [NL, NE, 8]
        return float((g[:, :, ranks] * da[:, :, ranks])[mask].sum())
    for b, Ls in bands.items():
        mask = np.zeros(NL, bool); mask[[L - L0 for L in Ls]] = True
        p3, p5 = P.get(f"{b}_k3"), P.get(f"{b}_k5")
        d3 = p3["kl"] - kl0 if p3 else None; d5 = p5["kl"] - kl0 if p5 else None
        ex3 = (np.array([p3["exec_layer"][str(L)] for L in LAYERS]) - live_ref).sum() / NL if p3 else None
        ex5 = (np.array([p5["exec_layer"][str(L)] for L in LAYERS]) - live_ref).sum() / NL if p5 else None
        k3 = np.full((NL, NE), 4, int); k3[mask] = 3; k5 = np.full((NL, NE), 4, int); k5[mask] = 5; k6 = k5.copy(); k6[mask] = 6
        A5 = dval(k5, k4, mask, slice(4, 8))                      # error removed (g units) going 4 -> 5
        B4 = dval(k4, k3, mask, slice(4, 8)); B3 = dval(k4, k3, mask, [3])
        a = max(-d5 / A5, 0.0) if (d5 is not None and A5 > 0) else np.nan
        meas[b] = dict(layers=Ls, d3=d3, d5=d5, ex3=ex3, ex5=ex5, A5=A5, B4=B4, B3=B3, alpha_raw=a)
    aval = [m["alpha_raw"] for m in meas.values() if np.isfinite(m["alpha_raw"]) and m["alpha_raw"] > 0]
    amed = float(np.median(aval)) if aval else 0.0169
    for b, m in meas.items():
        a = m["alpha_raw"]; a = amed * 0.1 if not np.isfinite(a) or a < amed * 0.1 else a
        bt = (m["d3"] / a - m["B4"]) / m["B3"] if (m["d3"] is not None and m["B3"] > 0) else 2.0
        bt = float(np.clip(bt, 0.5, 20.0))
        for L in m["layers"]:
            alpha[L - L0] = a; beta[L - L0] = bt
        m.update(alpha=a, beta=bt)
    U = alpha[:, None, None] * g; U[:, :, 3] *= beta[:, None]          # u[l,e,r] KL per executed-vs-mean pick (per token)
    def kl_model(kx):
        d = (S.exec[li_, ei_, k4] - S.exec[li_, ei_, kx]) * U
        return kl0 + float(d.sum())
    rep["bands"] = meas
    # --- budgets (live exec picks per token, mean over layers)
    k3all_live = live_ref.mean() + sum(m["ex3"] for m in meas.values() if m["ex3"] is not None)
    tg = {"40": live_ref.mean(), "35": 0.5 * (live_ref.mean() + k3all_live), "325": 0.25 * live_ref.mean() + 0.75 * k3all_live}
    rep["targets_live_exec"] = tg; rep["k3_uniform_live_est"] = k3all_live
    # --- (a) per-band K, measured deltas (K6 = K5 + model 5->6, exec from sim x scale)
    names = list(bands)
    opt = {}
    for b in names:
        m = meas[b]; mask = np.zeros(NL, bool); mask[[L - L0 for L in m["layers"]]] = True
        k5 = np.full((NL, NE), 4, int); k5[mask] = 5; k6 = k5.copy(); k6[mask] = 6
        d56 = kl_model(k6) - kl_model(k5); e56 = (S.cost(k6)[0].sum() - S.cost(k5)[0].sum()) * scale / NL
        o = {4: (0.0, 0.0)}
        if m["d3"] is not None: o[3] = (m["d3"], m["ex3"])
        if m["d5"] is not None: o[5] = (m["d5"], m["ex5"]); o[6] = (m["d5"] + d56, m["ex5"] + e56)
        opt[b] = o
    A = {}
    for tname, t in tg.items():
        best = None
        for combo in itertools.product(*[sorted(opt[b]) for b in names]):
            dk = sum(opt[b][k][0] for b, k in zip(names, combo)); de = sum(opt[b][k][1] for b, k in zip(names, combo))
            if live_ref.mean() + de <= t + 1e-9 and (best is None or dk < best[0]):
                best = (dk, de, combo)
        perL = {L: k for b, k in zip(names, best[2]) for L in bands[b]}
        A[tname] = dict(pred_kl=kl0 + best[0], pred_exec=live_ref.mean() + best[1], band_k=dict(zip(names, best[2])), per_layer=perL)
    rep["a"] = A
    # --- (a_m) per-layer K from the model (Lagrangian over layers, K 3..6) and (b) per-(layer, expert) K (3,4,5,6,8)
    def lagr(choices, per_expert, t_live):
        # value/cost per unit (layer or (layer, expert)) for each choice k
        ks = np.array(choices)
        if per_expert:
            val = np.stack([((S.exec[:, :, k, :] - S.exec[:, :, 4, :]) * U).sum(-1) for k in ks], -1)        # [NL, NE, C] KL removed
            cst = np.stack([S.exec[:, :, k, :].sum(-1) for k in ks], -1) * scale                              # picks/token
        else:
            val = np.stack([((S.exec[:, :, k, :] - S.exec[:, :, 4, :]) * U).sum(-1).sum(-1) for k in ks], -1)[:, None, :]
            cst = np.stack([S.exec[:, :, k, :].sum(-1).sum(-1) for k in ks], -1)[:, None, :] * scale
        def pick(lam):
            j = np.argmax(val - lam * cst, -1); return j, np.take_along_axis(cst, j[..., None], -1)[..., 0].sum() / NL
        lo, hi = 0.0, 1.0
        for _ in range(80):
            if pick(hi)[1] <= t_live: break
            hi *= 2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if pick(mid)[1] > t_live: lo = mid
            else: hi = mid
        j, c = pick(hi)
        kx = ks[j] if per_expert else np.repeat(ks[j], NE, axis=1)
        return kx, c
    AM, B = {}, {}
    for tname, t in tg.items():
        kx, c = lagr([3, 4, 5, 6], False, t)
        ex, rd = S.cost(kx)
        AM[tname] = dict(pred_kl=kl_model(kx), pred_exec=float(ex.sum() * scale / NL), U=float(rd.mean()), per_layer={L: int(kx[L - L0, 0]) for L in LAYERS})
        kx, c = lagr([3, 4, 5, 6, 8], True, t)
        ex, rd = S.cost(kx)
        vals, cnts = np.unique(kx, return_counts=True)
        B[tname] = dict(pred_kl=kl_model(kx), pred_exec=float(ex.sum() * scale / NL), U=float(rd.mean()), kx_hist={int(v): int(n) for v, n in zip(vals, cnts)},
                        layer_mean_kx={L: round(float(kx[L - L0].mean()), 2) for L in LAYERS})
        with open(f"{outdir}/b{tname}_kx.csv", "w") as fh:
            fh.write("layer,expert,k\n")
            for li in range(NL):
                for e in range(NE):
                    fh.write(f"{li + L0},{e},{int(kx[li, e])}\n")
        # same check for (a)
        kxa = np.array([[A[tname]["per_layer"][L]] * NE for L in LAYERS]); ex, rd = S.cost(kxa)
        A[tname].update(model_kl=kl_model(kxa), sim_exec=float(ex.sum() * scale / NL), U=float(rd.mean()))
    rep["a_model"] = AM; rep["b"] = B
    rep["ref_model"] = dict(model_kl=kl_model(k4), sim_exec=float(sim_ref.sum() * scale / NL), U=float(simU_ref.mean()))
    json.dump(rep, open(f"{outdir}/alloc.json", "w"), indent=1, default=float)
    # phase-2 entries for run_budget_quality.sh: name|DROP|COV|OPT|LD|KX
    D = lambda perL: "json " + json.dumps({str(L): int(k) for L, k in perL.items()}, separators=(",", ":")) + " 0 0 1 1 0 0 0"
    lines = []
    for tname in ("40", "35", "325"):
        for nm, X in (("a", A), ("am", AM)):   # a uniform-4 allocation is the reference itself: not re-run
            if any(int(k) != 4 for k in X[tname]["per_layer"].values()):
                lines.append(f"{nm}{tname}|{D(X[tname]['per_layer'])}|tcov none|0 1 3 0|0|none")
        lines.append(f"b{tname}|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|0|csv /out/budget_kx/b{tname}_kx.csv")
    for l in lines:
        print(l)


if __name__ == "__main__":
    if sys.argv[1] == "tables":
        tables(sys.argv[2], sys.argv[3])
    else:
        alloc(*sys.argv[2:7])
