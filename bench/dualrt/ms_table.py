#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""Pool multistream agg files over rounds: ms_table.py DIR [ROUNDS 1,2,3] -> JSON lines per point (mean over rounds)."""
import glob, json, os, sys, collections
d = sys.argv[1]; keep = sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "2", "3"]
g = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(d, "ms_*_r*_agg.json"))):
    n, r = os.path.basename(f)[3:-9].rsplit("_r", 1)
    if r in keep: g[n].append(json.load(open(f)))
K = ["per_stream_tok_s", "total_tok_s", "wall_tok_s", "ttft_s", "committed_per_draft_step", "U", "gpu", "cpu", "ws_calls_per_window",
     "ws_pairs_per_call", "round_trip_ms", "server_ms", "moe_blocked_ms_per_window", "dense_blocked_ms_per_window"]
for n in sorted(g):
    rs = g[n]; out = {"point": n, "N": rs[0]["N"], "rounds": len(rs), "all_ok": all(r["streams_ok"] for r in rs)}
    for k in K: out[k] = round(sum(r[k] for r in rs) / len(rs), 3)
    out["total_tok_s_rounds"] = [r["total_tok_s"] for r in rs]; out["decode_windows"] = sum(r["decode_windows"] for r in rs)
    print(json.dumps(out))
