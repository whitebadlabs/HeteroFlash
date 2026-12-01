#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-25 adapt (copy of mtp4_agg.py): per boot (TAG_point), per round and median over rounds: draft-weighted per-position acceptance (any k),
committed/cycle, raw ms/cycle + tok/s (waits.py), robust ms/cycle + tok/s (requests with own ms/cycle < CUT dropped, as
robust_ms.py), MoE-blocked ms per verify window, and per layer-window expert counts from the hook's tier stats
(U = distinct experts in the window union, cpu = workstation experts, gpu = GPU Q4_K, R = resident in union, mean = mean stand-in picks).
  mtp4_agg.py TAG:point ...      env CUT (100)"""
import glob, json, os, statistics, sys
FO = "/data/heteroflash/repo/results/2026-11-25-adapt"
CUT = float(os.environ.get("CUT", "100"))
F = "calls U gpu_q4k R forced_res trunc_experts mean_picks cpu_experts".split()
med = lambda v: round(statistics.median(v), 3)
out = {}
for arg in sys.argv[1:]:
    tag, pt = arg.split(":")
    rounds = []
    for f in sorted(glob.glob(f"{FO}/{tag}_{pt}_r[0-9]_client.jsonl")):
        rs = [json.loads(l) for l in open(f) if l.strip()]
        k = max(len(r["per_pos_accept"]) for r in rs)
        D = sum(r["drafts"] for r in rs)
        pos = [sum(r["per_pos_accept"][i] * r["drafts"] for r in rs if len(r["per_pos_accept"]) > i) / max(D, 1) for i in range(k)]
        keep = [r for r in rs if r["drafts"] and 1e3 * r["s"] / r["drafts"] < CUT]
        s = sum(r["s"] for r in keep); d = sum(r["drafts"] for r in keep); t = sum(r["tokens"] for r in keep)
        w = json.load(open(f.replace("_client.jsonl", "_waits.json")))
        a = json.load(open(f.replace("_client.jsonl", "_stats0.json"))); b = json.load(open(f.replace("_client.jsonl", "_stats1.json")))
        pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
        tot = [sum(pb[L][i] - pa[L][i] for L in pa) for i in range(len(F))]
        per_lw = {F[i]: round(tot[i] / max(tot[0], 1), 3) for i in range(1, len(F))}
        th = None
        if "t_hist_split" in b:
            th = [y - x for x, y in zip(a["t_hist_split"], b["t_hist_split"])]
        rounds.append({"drafts": D, "pos": pos, "committed": w["committed_per_cycle"], "ms_raw": w["ms_per_cycle_incl_prefill"], "tok_s_raw": w["tok_s"],
                       "ms_robust": 1e3 * s / max(d, 1), "tok_s_robust": t / max(s, 1e-9), "committed_robust": t / max(d, 1), "dropped": len(rs) - len(keep),
                       "moe_blocked_ms": w["moe_blocked_ms_per_window"], "windows_per_cycle": w.get("windows_per_cycle"), "per_layer_window": per_lw,
                       "layer_windows": tot[0], "t_hist_split": th})
    if not rounds:
        continue
    D = sum(r["drafts"] for r in rounds); k = max(len(r["pos"]) for r in rounds)
    pos = [sum(r["pos"][i] * r["drafts"] for r in rounds) / D for i in range(k)]
    cond = [pos[0]] + [pos[i] / max(pos[i - 1], 1e-9) for i in range(1, k)]
    o = {"tag": tag, "point": pt, "k": k, "rounds": len(rounds), "drafts": D, "pos": [round(v, 3) for v in pos], "cond": [round(v, 3) for v in cond],
         "accepted_plus1": round(1 + sum(pos), 3)}
    for key in ("committed", "ms_raw", "tok_s_raw", "ms_robust", "tok_s_robust", "committed_robust", "moe_blocked_ms", "windows_per_cycle"):
        o[key + "_per_round"] = [round(r[key], 3) if r[key] is not None else None for r in rounds]
        vals = [r[key] for r in rounds if r[key] is not None]
        o[key + "_median"] = med(vals) if vals else None
    o["dropped_per_round"] = [r["dropped"] for r in rounds]
    o["per_layer_window_median"] = {kk: med([r["per_layer_window"][kk] for r in rounds]) for kk in rounds[0]["per_layer_window"]}
    if rounds[0]["t_hist_split"] is not None:
        o["t_hist_split_sum"] = [sum(r["t_hist_split"][i] for r in rounds) for i in range(len(rounds[0]["t_hist_split"]))]
    out[f"{tag}:{pt}"] = o
    print(f"{tag}:{pt} k={k} pos {o['pos']} cond {o['cond']} acc+1 {o['accepted_plus1']} | committed med {o['committed_median']} | "
          f"ms raw med {o['ms_raw_median']} robust med {o['ms_robust_median']} | tok/s raw {o['tok_s_raw_per_round']} med {o['tok_s_raw_median']} | "
          f"robust {[round(x, 2) for x in o['tok_s_robust_per_round']]} med {o['tok_s_robust_median']} | dropped {o['dropped_per_round']} | "
          f"moe_blocked med {o['moe_blocked_ms_median']} | per layer-window {o['per_layer_window_median']}")
json.dump(out, open(f"{FO}/adapt_agg.json", "w"), indent=1)
