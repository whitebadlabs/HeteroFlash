# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-20 IQ2 tier: offline routing simulation from xcap_imx5 (ids, w per MoE layer), windows of T consecutive tokens.
Per K (core picks rank < K), union rule, hot set N (hotset_calib order), IQ2 depth D (weak ranks K..K+D-1 get IQ2, rest mean):
U (core union), cap = round(A U + B) min R, CPU experts = U - cap, weak picks: kept-union / resident (Q4_K exact) / IQ2 / mean,
distinct extra GPU experts per layer-window (resident Q4_K and IQ2), routing-weight shares."""
import glob, json, os, sys
import numpy as np
XC = sorted(glob.glob("/out/xcap_imx5/xcap_00[0-1].npz"))
hot = {int(k): v for k, v in json.load(open("/out/hotset_calib.json")).items()}
T = int(os.environ.get("T", "4")); A, B = 0.5, -1.0
data = {}
for f in XC:
    z = np.load(f)
    for k in z.files:
        if k.startswith("ids_"):
            li = int(k[4:]); data.setdefault(li, {"ids": [], "w": []})
            data[li]["ids"].append(z[k].astype(np.int64)); data[li]["w"].append(z["w_" + k[4:]])
for li in data:
    data[li]["ids"] = np.concatenate(data[li]["ids"]); data[li]["w"] = np.concatenate(data[li]["w"])
print("layers", len(data), "tokens/layer", data[0]["ids"].shape, flush=True)
res = []
for K in (3, 4, 5, 6, 8):
  for N in (112, 96, 80, 64):
    for D in ((0, 1, 2, 8) if K < 8 else (0,)):
      for RES in (1, 0):
        acc = dict(U=0, cap=0, R=0, cpu=0, wk_union=0, wk_res=0, wk_iq2=0, wk_mean=0, dres=0, diq2=0, w_core=0, w_union=0, w_res=0, w_iq2=0, w_mean=0, n=0)
        per_layer = []
        for li in sorted(data):
            L = li + 3; ids, w = data[li]["ids"], data[li]["w"]
            res_set = np.zeros(288, bool); res_set[hot[L][:N]] = True
            rank = np.argsort(np.argsort(-w, axis=1, kind="stable"), axis=1, kind="stable")
            nt = (ids.shape[0] // T) * T
            lay = dict(diq2=0, n=0)
            for t0 in range(0, nt, T):
                I, W, Rk = ids[t0:t0 + T], w[t0:t0 + T], rank[t0:t0 + T]
                core = Rk < K
                cu = np.unique(I[core]); U = len(cu); R = int(res_set[cu].sum())
                cap = max(0, int(A * U + B + 0.5)); cap = min(cap, R)
                incu = np.isin(I, cu)
                weak = ~core
                kept = weak & incu
                rem = weak & ~incu
                tier = rem & (Rk < K + D)
                wr = tier & res_set[I] if RES else np.zeros_like(tier)
                wi = tier & ~wr
                wm = rem & ~tier
                acc["U"] += U; acc["cap"] += cap; acc["R"] += R; acc["cpu"] += U - cap
                acc["wk_union"] += kept.sum(); acc["wk_res"] += wr.sum(); acc["wk_iq2"] += wi.sum(); acc["wk_mean"] += wm.sum()
                acc["dres"] += len(np.unique(I[wr])); di = len(np.unique(I[wi])); acc["diq2"] += di; lay["diq2"] += di; lay["n"] += 1
                acc["w_core"] += W[core].sum(); acc["w_union"] += W[kept].sum(); acc["w_res"] += W[wr].sum(); acc["w_iq2"] += W[wi].sum(); acc["w_mean"] += W[wm].sum()
                acc["n"] += 1
            per_layer.append(round(lay["diq2"] / max(lay["n"], 1), 2))
        n = acc.pop("n"); tw = acc["w_core"] + acc["w_union"] + acc["w_res"] + acc["w_iq2"] + acc["w_mean"]
        out = {"K": K, "N": N, "D": D, "RES": RES}
        out.update({k: round(float(v) / n, 2) for k, v in acc.items() if not k.startswith("w_")})
        out.update({k: round(float(v / tw), 4) for k, v in acc.items() if k.startswith("w_")})
        out["diq2_per_layer"] = per_layer
        print(json.dumps({k: v for k, v in out.items() if k != "diq2_per_layer"}), flush=True)
        res.append(out)
json.dump(res, open(os.environ.get("OUT", "/cache/iq2t/sim_T4.json"), "w"))
