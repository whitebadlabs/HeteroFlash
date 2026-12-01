#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 expert budget speed summaries (late_agg.py + executed picks / experts per layer-window from the 12-field tier stats).
  budget_agg.py point PREFIX        -> PREFIX_late.json (late_agg fields + exec_tok, U_lw, gpu_lw, cpu_lw, kx)
  budget_agg.py table FO TAG names  -> markdown + FO/TAG_table.json (medians over rounds NAME_r*)"""
import glob, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import late_agg


def point(pre):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        late_agg.point(pre)
    out = json.load(open(pre + "_late.json"))
    a, b = json.load(open(pre + "_stats0.json")), json.load(open(pre + "_stats1.json"))
    pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
    d = {L: [y - x for x, y in zip(pa[L], pb[L])] for L in pa}
    win = sum(v[0] for v in d.values()) or 1; tok = sum(v[8] for v in d.values() if len(v) >= 12) or 1
    out.update(exec_tok=round(sum(v[9] for v in d.values() if len(v) >= 12) / tok, 3), U_lw=round(sum(v[1] for v in d.values()) / win, 2),
               gpu_lw=round(sum(v[2] for v in d.values()) / win, 2), cpu_lw=round(sum(v[7] for v in d.values()) / win, 2), kx=b.get("kx"))
    json.dump(out, open(pre + "_late.json", "w")); print(json.dumps(out))


def table(fo, tag, names):
    res = {}
    for n in names:
        rs = [json.load(open(f)) for f in sorted(glob.glob(f"{fo}/{tag}_{n}_r*_late.json")) if re.search(rf"/{tag}_{n}_r\d+_late.json$", f)]
        if not rs:
            continue
        med = lambda k: statistics.median(r[k] for r in rs if r.get(k) is not None)
        res[n] = {"rounds": len(rs), "tok_s": [r["tok_s"] for r in rs], "ms_cycle": [r["ms_cycle"] for r in rs], "dropped_req": [r["dropped_req"] for r in rs],
                  **{f"med_{k}": round(med(k), 3) for k in ("tok_s", "ms_cycle", "committed", "moe_blocked_ms_win", "late_blocked_ms_win", "main_server_ms",
                                                           "late_server_ms", "server_ms_per_win", "exec_tok", "U_lw", "gpu_lw", "cpu_lw", "tok_s_f200")}}
    ref = res.get(names[0], {}).get("med_tok_s")
    print("| point | rounds | tok/s med (per round) | vs ref | committed/cycle | ms/cycle | exec picks/token | experts/layer-window U (GPU / CPU) | MoE blocked ms/win | late blocked | main server ms | server ms/win | dropped req |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in res.items():
        vs = f"{100 * (r['med_tok_s'] / ref - 1):+.1f}%" if ref else "-"
        print(f"| {n} | {r['rounds']} | {r['med_tok_s']:.2f} ({' / '.join(f'{v:.1f}' for v in r['tok_s'])}) | {vs} | {r['med_committed']:.3f} | {r['med_ms_cycle']:.1f} | "
              f"{r['med_exec_tok']:.2f} | {r['med_U_lw']:.2f} ({r['med_gpu_lw']:.2f} / {r['med_cpu_lw']:.2f}) | {r['med_moe_blocked_ms_win']:.2f} | {r['med_late_blocked_ms_win']:.2f} | "
              f"{r['med_main_server_ms']:.3f} | {r['med_server_ms_per_win']:.1f} | {'/'.join(str(v) for v in r['dropped_req'])} |")
    json.dump(res, open(f"{fo}/{tag}_table.json", "w"), indent=1)


if __name__ == "__main__":
    point(sys.argv[2]) if sys.argv[1] == "point" else table(sys.argv[2], sys.argv[3], sys.argv[4:])
