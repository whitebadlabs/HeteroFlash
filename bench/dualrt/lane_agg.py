#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 late lane: late_agg.py + lane fields (lane_conn_on_req_us: requests served on the second lane, their server wall us
including queueing behind main-lane work on the v6 server). Original: 2026-11-25 late weak picks: per-point and per-boot summaries.
  late_agg.py point PREFIX                 (PREFIX = FO/TAG_NAME; reads _stats0/_stats1/_client.jsonl/_waits.json) -> one JSON line, also PREFIX_late.json
  late_agg.py table FO TAG name1 name2 ... (rounds NAME_r1.. of each point; medians) -> markdown table + FO/TAG_table.json
Stall filter (as robust_ms.py): a request counts only if its own ms/cycle < 100."""
import glob, json, os, re, statistics, sys


def point(pre):
    a, b = json.load(open(pre + "_stats0.json")), json.load(open(pre + "_stats1.json"))
    w = json.load(open(pre + "_waits.json"))
    rows = [json.loads(l) for l in open(pre + "_client.jsonl") if l.strip()]
    # 2026-11-26 gpuq: relative stall threshold max(100, 1.4 x median request ms/cycle) -- identical to the old fixed 100 for ~70 ms
    # points, but slow points (FP8 top-8 ~107 ms/cycle) are no longer dropped entirely.
    rms = sorted(1e3 * r["s"] / max(r["drafts"], 1) for r in rows); thr = max(100.0, 1.4 * statistics.median(rms)) if rms else 100.0
    keep = [r for r in rows if 1e3 * r["s"] / max(r["drafts"], 1) < thr]
    s = sum(r["s"] for r in keep); d = sum(r["drafts"] for r in keep); t = sum(r["tokens"] for r in keep)
    k2 = [r for r in rows if 1e3 * r["s"] / max(r["drafts"], 1) < 200]
    s2 = sum(r["s"] for r in k2); t2 = sum(r["tokens"] for r in k2)
    mk = "mailbox_decode_T<=4_req_pairs_serverus_relayus"
    md = [y - x for x, y in zip(a[mk], b[mk])]
    lk = "mailbox_late_req_pairs_serverus_relayus"
    ml = [y - x for x, y in zip(a.get(lk) or [0] * 4, b.get(lk) or [0] * 4)]
    lp = [y - x for x, y in zip(a.get("late_windows_picks_experts") or [0] * 3, b.get("late_windows_picks_experts") or [0] * 3)]
    nwin = max(w["windows_T<=4"], 1)
    mreq = md[0] - ml[0]
    out = {"point": os.path.basename(pre), "tok_s": round(t / s, 2) if s else None, "ms_cycle": round(1e3 * s / max(d, 1), 2),
           "committed": round(t / max(d, 1), 3), "dropped_req": len(rows) - len(keep), "tok_s_f200": round(t2 / s2, 2) if s2 else None,
           "dropped_req_f200": len(rows) - len(k2), "stall_thr_ms": round(thr, 1),
           "raw_tok_s": w["tok_s"], "raw_ms_cycle": w["ms_per_cycle_incl_prefill"], "windows_per_cycle": w.get("windows_per_cycle"),
           "moe_blocked_ms_win": w["moe_blocked_ms_per_window"], "late_blocked_ms_win": w["late_slot_blocked_ms_per_window"],
           "main_req_win": round(mreq / nwin, 1), "main_server_ms": round((md[2] - ml[2]) / max(mreq, 1) / 1e3, 3),
           "main_rt_ms": round((md[3] - ml[3]) / max(mreq, 1) / 1e3, 3), "main_pairs_req": round((md[1] - ml[1]) / max(mreq, 1), 1),
           "late_req_win": round(ml[0] / nwin, 1), "late_server_ms": round(ml[2] / max(ml[0], 1) / 1e3, 3),
           "late_rt_ms": round(ml[3] / max(ml[0], 1) / 1e3, 3), "late_pairs_req": round(ml[1] / max(ml[0], 1), 1),
           "server_ms_per_win": round(md[2] / 1e3 / nwin, 2),
           "late_picks_per_latewin": round(lp[1] / max(lp[0], 1), 2), "late_experts_per_latewin": round(lp[2] / max(lp[0], 1), 2),
           "ceiling_tok_s": w.get("ceiling_tok_s_same_acceptance"), "late_live": lp[0] > 0,
           "late_layer_windows": lp[0], "late_compiled": b.get("late_compiled")}
    la, lb = a.get("lane_conn_on_req_us") or [0] * 4, b.get("lane_conn_on_req_us") or [0] * 4
    out.update({"lane_on": lb[1], "lane_req_win": round((lb[2] - la[2]) / nwin, 1), "lane_server_ms": round((lb[3] - la[3]) / max(lb[2] - la[2], 1) / 1e3, 3),
                "lane_live": lb[2] - la[2] > 0})
    json.dump(out, open(pre + "_late.json", "w"))
    print(json.dumps(out))


def table(fo, tag, names):
    res = {}
    import contextlib, io
    for f in sorted(glob.glob(f"{fo}/{tag}_*_r*_late.json")):   # 2026-11-26 gpuq: refresh rounds with the relative stall threshold
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                point(f[:-len("_late.json")])
            except Exception:
                pass
    for n in names:
        rs = [json.load(open(f)) for f in sorted(glob.glob(f"{fo}/{tag}_{n}_r*_late.json")) if re.search(rf"/{tag}_{n}_r\d+_late.json$", f)]
        if not rs:
            continue
        med = lambda k: statistics.median(r[k] for r in rs if r.get(k) is not None)
        res[n] = {"rounds": len(rs), "tok_s": [r["tok_s"] for r in rs], "ms_cycle": [r["ms_cycle"] for r in rs],
                  **{f"med_{k}": round(med(k), 3) for k in ("tok_s", "ms_cycle", "committed", "moe_blocked_ms_win", "late_blocked_ms_win",
                                                           "main_server_ms", "late_server_ms", "late_req_win", "server_ms_per_win",
                                                           "late_experts_per_latewin", "main_rt_ms", "tok_s_f200", "lane_req_win", "late_rt_ms")},
                  "dropped_req": [r["dropped_req"] for r in rs], "late_live": [r.get("late_live") for r in rs]}
    ref = res.get(names[0], {}).get("med_tok_s")
    print("| point | rounds | tok/s med (per round) | vs ref | tok/s med, filter 200 | dropped req/round | late live | committed/cycle | ms/cycle | MoE blocked ms/win | late blocked | main server ms | late server ms | late req/win | late experts/late win | server ms/win | lane req/win | main rt ms | late rt ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in res.items():
        vs = f"{100 * (r['med_tok_s'] / ref - 1):+.1f}%" if ref else "-"
        print(f"| {n} | {r['rounds']} | {r['med_tok_s']:.2f} ({' / '.join(f'{v:.1f}' for v in r['tok_s'])}) | {vs} | {r['med_tok_s_f200']:.2f} | {'/'.join(str(v) for v in r['dropped_req'])} | {'y' if all(r['late_live']) else ('n' if not any(r['late_live']) else 'part')} | {r['med_committed']:.3f} | {r['med_ms_cycle']:.1f} | "
              f"{r['med_moe_blocked_ms_win']:.2f} | {r['med_late_blocked_ms_win']:.2f} | {r['med_main_server_ms']:.3f} | {r['med_late_server_ms']:.3f} | "
              f"{r['med_late_req_win']:.1f} | {r['med_late_experts_per_latewin']:.2f} | {r['med_server_ms_per_win']:.1f} | {r['med_lane_req_win']:.1f} | {r['med_main_rt_ms']:.3f} | {r['med_late_rt_ms']:.3f} |")
    json.dump(res, open(f"{fo}/{tag}_table.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "point":
        point(sys.argv[2])
    else:
        table(sys.argv[2], sys.argv[3], sys.argv[4:])
