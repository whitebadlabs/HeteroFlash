# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-20 IQ2 tier: coverage of IQ2-tier weak picks when IQ2 copies exist only for hotness ranks [N, N+W) (warm set).
Windows of T=4 consecutive xcap tokens; union rule; RES=1 (resident weak picks exact on the GPU)."""
import glob, json
import numpy as np
hot = {int(k): v for k, v in json.load(open("/out/hotset_calib.json")).items()}
data = {}
for f in sorted(glob.glob("/out/xcap_imx5/xcap_00[0-1].npz")):
    z = np.load(f)
    for k in z.files:
        if k.startswith("ids_"):
            li = int(k[4:]); data.setdefault(li, {"ids": [], "w": []})
            data[li]["ids"].append(z[k].astype(np.int64)); data[li]["w"].append(z["w_" + k[4:]])
for li in data:
    data[li]["ids"] = np.concatenate(data[li]["ids"]); data[li]["w"] = np.concatenate(data[li]["w"])
T = 4
for K in (3, 4, 5):
  for D in (1, 2, 8):
    for N in (112, 104, 96, 88):
      for W in (32, 48, 64, 96, 128, 176):
        if N + W > 288: continue
        a = dict(n=0, iq2=0, mean=0, diq2=0, w_iq2=0., w_mean=0.)
        for li in sorted(data):
            L = li + 3; ids, w = data[li]["ids"], data[li]["w"]
            hr = np.empty(288, int); hr[hot[L]] = np.arange(288)
            rank = np.argsort(np.argsort(-w, axis=1, kind="stable"), axis=1, kind="stable")
            for t0 in range(0, (ids.shape[0] // T) * T, T):
                I, Wt, Rk = ids[t0:t0 + T], w[t0:t0 + T], rank[t0:t0 + T]
                core = Rk < K; cu = np.unique(I[core]); incu = np.isin(I, cu)
                tier = (~core) & ~incu & (Rk < K + D)
                h = hr[I]
                nonres = tier & (h >= N)
                cov = nonres & (h < N + W)
                a["iq2"] += cov.sum(); a["mean"] += (nonres & ~cov).sum(); a["diq2"] += len(np.unique(I[cov]))
                a["w_iq2"] += Wt[cov].sum(); a["w_mean"] += Wt[nonres & ~cov].sum(); a["n"] += 1
        n = a["n"]
        print(json.dumps({"K": K, "D": D, "N": N, "W": W, "iq2_picks": round(a["iq2"] / n, 2), "mean_picks": round(a["mean"] / n, 2),
                          "cov": round(a["iq2"] / max(1, a["iq2"] + a["mean"]), 3), "diq2": round(a["diq2"] / n, 2),
                          "w_iq2": round(float(a["w_iq2"]) / n / T, 4), "w_mean": round(float(a["w_mean"]) / n / T, 4)}), flush=True)
