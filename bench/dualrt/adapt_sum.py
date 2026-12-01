#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-25 adapt: per point of boot ra, the hook_adapt counters (diff of TAG_point_rN_adapt0/1.json for the point's mode):
verify steps, share verifying 3 drafts, draft-3 skips, sync ms per step, mean signal; and an offline analysis of the per-cycle
ring (q1 q2 q3 num_sampled num_rejected mode k) from the fixed-3 cycles: for a pre-threshold on q1*q2 the committed tokens per
cycle if windows below the threshold had verified 2 drafts (committed = min(num_sampled, 3)), plus the oracle (verify 3 only when
all 3 are accepted), and a predicted tok/s from the measured fixed-3 / fixed-2 ms per cycle.
  adapt_sum.py [TAG]"""
import glob, json, os, sys
import numpy as np
FO = "/data/heteroflash/repo/results/2026-11-25-adapt"
TAG = sys.argv[1] if len(sys.argv) > 1 else "ra"
MODE = {"f3": "fixed 3", "f2": "fixed 2", "p30": "pre 0.3", "p50": "pre 0.5", "p70": "pre 0.7", "ps3": "presync 3", "po45": "post 0.45"}
agg = json.load(open(f"{FO}/adapt_agg.json")) if os.path.exists(f"{FO}/adapt_agg.json") else {}
out = {}
for pt, mode in MODE.items():
    rows = []
    for f0 in sorted(glob.glob(f"{FO}/{TAG}_{pt}_r[0-9]_adapt0.json")):
        f1 = f0.replace("_adapt0.json", "_adapt1.json")
        if not os.path.exists(f1):
            continue
        a, b = json.load(open(f0))["st"].get(mode, {}), json.load(open(f1))["st"].get(mode, {})
        rows.append({k: b.get(k, 0) - a.get(k, 0) for k in b})
    if not rows:
        continue
    S = {k: sum(r.get(k, 0) for r in rows) for k in rows[0]}
    n = max(S.get("k2", 0) + S.get("k3", 0), 1)
    o = {"steps": S.get("steps"), "share_k3": round(S.get("k3", 0) / n, 3), "draft3_skipped_share": round(S.get("draft3_skipped", 0) / n, 3),
         "sync_ms_per_step": round(S.get("sync_ms", 0) / S["prod_n"], 3) if S.get("prod_n") else 0,
         "mean_signal": round(S.get("prod_sum", 0) / S["prod_n"], 3) if S.get("prod_n") else None}
    g = agg.get(f"{TAG}:{pt}", {})
    for k in ("committed_robust_median", "ms_robust_median", "tok_s_robust_median", "tok_s_raw_median"):
        o[k] = g.get(k)
    out[pt] = o
    print(f"{pt:5s} {mode:10s} {json.dumps(o)}")
rings = sorted(glob.glob(f"{FO}/{TAG}_*_ring.npy"), key=os.path.getmtime)
if rings:
    R = np.load(rings[-1])
    st = json.load(open(sorted(glob.glob(f"{FO}/{TAG}_*_adapt1.json"), key=os.path.getmtime)[-1]))
    mid = st.get("modes", {}).get("fixed 3")
    if mid is not None:
        F = R[(R[:, 5] == mid) & (R[:, 6] == 3) & (R[:, 3] - 1 + R[:, 4] == 3)]   # verify windows of 3 drafts (not prefill rows)
        ns = F[:, 3]
        q12 = F[:, 0] * F[:, 1]; q123 = q12 * F[:, 2]
        ms3 = out.get("f3", {}).get("ms_robust_median"); ms2 = out.get("f2", {}).get("ms_robust_median")
        print(f"ring: {len(F)} fixed-3 cycles; committed/cycle {ns.mean():.3f}; mean q1 {F[:,0].mean():.3f} q2 {F[:,1].mean():.3f} "
              f"q3 {F[:,2].mean():.3f}; P(all 3 accepted) {np.mean(ns == 4):.3f}")
        res = {"cycles": int(len(F)), "committed_f3": round(float(ns.mean()), 3), "thr": []}
        for name, sig in (("pre q1*q2", q12), ("post q1*q2*q3", q123)):
            for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                skip = sig < thr
                c = np.where(skip, np.minimum(ns, 3), ns).mean()
                e = {"signal": name, "thr": thr, "skip_share": round(float(skip.mean()), 3), "committed": round(float(c), 3),
                     "P(all3|skipped)": round(float(np.mean(ns[skip] == 4)), 3) if skip.any() else None,
                     "P(all3|kept)": round(float(np.mean(ns[~skip] == 4)), 3) if (~skip).any() else None}
                if ms3 and ms2 and name.startswith("pre"):
                    ms = skip.mean() * ms2 + (1 - skip.mean()) * ms3
                    e["pred_tok_s"] = round(1e3 * c / ms, 2)
                res["thr"].append(e)
                print("  " + json.dumps(e))
        if ms3 and ms2 and len(F):
            orc = ns != 4
            c = ns.mean(); ms = orc.mean() * ms2 + (1 - orc.mean()) * ms3
            res["oracle"] = {"skip_share": round(float(orc.mean()), 3), "committed": round(float(c), 3), "pred_tok_s": round(1e3 * c / ms, 2),
                             "f3_pred_tok_s": round(1e3 * c / ms3, 2), "f2_pred_tok_s": round(1e3 * np.minimum(ns, 3).mean() / ms2, 2)}
            print("  oracle " + json.dumps(res["oracle"]))
        out["ring"] = res
json.dump(out, open(f"{FO}/adapt_sum.json", "w"), indent=1)
