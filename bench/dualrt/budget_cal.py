#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 expert budget: collect quality passes of one boot into CAL.json for budget_model.py alloc, and a summary table.
  budget_cal.py cal FO TAG BANDS_JSON OUT.json      (passes ref, <band>_k3, <band>_k5)
  budget_cal.py table FO TAG [REF]                 markdown table of every pass (KL, worst domain, exec picks/token, U, CPU experts/window)"""
import glob, json, os, re, sys
DOMS = ["writing_chat", "knowledge_qa", "math", "code", "multilingual", "instruction_following", "long_context"]


def pstats(fo, tag, n):
    a, b = json.load(open(f"{fo}/q_{tag}_{n}_stats0.json")), json.load(open(f"{fo}/q_{tag}_{n}_stats1.json"))
    pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
    d = {L: [y - x for x, y in zip(pa[L], pb[L])] for L in pa}
    ex = {L: v[9] / max(v[8], 1) for L, v in d.items() if len(v) >= 12}
    win = sum(v[0] for v in d.values()) or 1
    return {"exec_layer": ex, "exec_mean": sum(ex.values()) / max(len(ex), 1),
            "U_win": sum(v[1] for v in d.values()) / win * len(d) / len(d), "U_per_layer_win": sum(v[1] for v in d.values()) / win,
            "gpu_per_layer_win": sum(v[2] for v in d.values()) / win, "cpu_per_layer_win": sum(v[7] for v in d.values()) / win,
            "mean_picks_tok": sum(v[6] for v in d.values()) / max(sum(v[8] for v in d.values() if len(v) >= 12), 1) * len(d),
            "union_picks_tok": sum(v[11] for v in d.values() if len(v) >= 12) / max(sum(v[8] for v in d.values() if len(v) >= 12), 1) * len(d) / len(d),
            "tokens": sum(v[8] for v in d.values() if len(v) >= 12) / len(d)}


def passes(fo, tag):
    out = {}
    for f in sorted(glob.glob(f"{fo}/q_{tag}_*_vs_q8_bal.json"), key=os.path.getmtime):
        n = re.search(rf"q_{tag}_(.+)_vs_q8_bal.json$", f).group(1)
        d = json.load(open(f)); r = {"kl": d["_overall"]["kld_mean"], "dnll": d["_overall"].get("dnll_mean"), "same_top": d["_overall"].get("same_top"),
                                     "dom": {k: d[k]["kld_mean"] for k in DOMS if k in d}}
        try:
            r.update(pstats(fo, tag, n))
        except Exception as ex:  # noqa: BLE001
            r["stats_err"] = repr(ex)
        out[n] = r
    return out


if __name__ == "__main__":
    if sys.argv[1] == "cal":
        fo, tag, bands, outp = sys.argv[2:6]
        json.dump({"bands": json.load(open(bands)), "passes": passes(fo, tag)}, open(outp, "w"), indent=1)
    else:
        fo, tag = sys.argv[2:4]; P = passes(fo, tag); ref = sys.argv[4] if len(sys.argv) > 4 else "ref"; k0 = P.get(ref, {}).get("kl")
        print("| pass | overall KL | vs ref | worst domain | " + " | ".join(DOMS) + " | exec picks/token (mean of layers) | U experts/layer-window | GPU / CPU experts per layer-window | mean picks/token (all layers) |")
        print("|---" * (len(DOMS) + 8) + "|")
        for n, r in P.items():
            w = max(r["dom"], key=r["dom"].get)
            print(f"| {n} | {r['kl']:.4f} | {('%+.4f' % (r['kl'] - k0)) if k0 is not None else '-'} | {w} {r['dom'][w]:.3f} | " + " | ".join(f"{r['dom'].get(k, float('nan')):.3f}" for k in DOMS)
                  + f" | {r.get('exec_mean', float('nan')):.3f} | {r.get('U_per_layer_win', float('nan')):.2f} | {r.get('gpu_per_layer_win', float('nan')):.2f} / {r.get('cpu_per_layer_win', float('nan')):.2f} | {r.get('mean_picks_tok', float('nan')):.1f} |")
