#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-20 multistream: per point (stats0/stats1 diff of hook_ms, decode bucket = split windows T <= 16) + client rows.
  ms_agg.py STATS0 STATS1 CLIENT.jsonl  -> one JSON line
Per layer-window (assign stats): U = distinct experts after the drop rule, gpu = experts computed on the Spark, cpu = U - gpu
(workstation experts), R = resident experts in the union. Per decode window (one verify forward over 42 MoE layers):
MoE blocked ms (GPU waiting for the workstation, summed over layers), workstation calls (mailbox requests), round trip."""
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
rows = [json.loads(l) for l in open(sys.argv[3]) if l.strip()]
summ = [r for r in rows if r.get("summary")][-1]; st = [r for r in rows if not r.get("summary")]
pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
c = sum(pb[k][0] - pa[k][0] for k in pa) or 1
f = lambda i: sum(pb[k][i] - pa[k][i] for k in pa) / c
wa, wb = a["wait"], b["wait"]
nwin, blk = 0, 0.0
for L in wb["decode_main"]:
    d = [y - x for x, y in zip(wa["decode_main"][L], wb["decode_main"][L])]
    nwin = max(nwin, d[0]); blk += d[1] / 1e6
mk = "mailbox_decode_T<=4_req_pairs_serverus_relayus"   # hook_ms: counts T <= 16 windows
md = [y - x for x, y in zip(a[mk], b[mk])]
ma = [y - x for x, y in zip(a["mailbox_req_pairs_serverus_relayus"], b["mailbox_req_pairs_serverus_relayus"])]
dd = [y - x for x, y in zip(wa["dense"], wb["dense"])]
dense_blk = sum(dd[2 * i + 1] for i in range(len(dd) // 2)) / 1e6
ow = [y - x for L in wb["other_main"] for x, y in zip(wa["other_main"][L][:1], wb["other_main"][L][:1])]
out = {"N": summ["N"], "streams_ok": summ["streams_ok"], "per_stream_tok_s": summ["per_stream_decode_tok_s_mean"],
       "total_tok_s": summ["aggregate_overlap_tok_s_mean"], "wall_tok_s": summ["wall_tok_s_mean"], "ttft_s": summ["ttft_s_mean"],
       "committed_per_draft_step": summ["committed_per_draft_step"],
       "per_stream_min_max": [min(r["decode_tok_s"] for r in st), max(r["decode_tok_s"] for r in st)],
       "layer_windows": c, "decode_windows": nwin, "U": round(f(1), 2), "gpu": round(f(2), 2), "cpu": round(f(1) - f(2), 2), "R": round(f(3), 2),
       "ws_calls_per_window": round(md[0] / max(nwin, 1), 2), "ws_pairs_per_call": round(md[1] / max(md[0], 1), 1),
       "round_trip_ms": round(md[3] / max(md[0], 1) / 1e3, 3), "server_ms": round(md[2] / max(md[0], 1) / 1e3, 3),
       "moe_blocked_ms_per_window": round(blk / max(nwin, 1), 2), "dense_blocked_ms_per_window": round(dense_blk / max(nwin, 1), 2),
       "nonsplit_mailbox_req": ma[0] - md[0], "other_bucket_waits": sum(ow)}
print(json.dumps(out))
