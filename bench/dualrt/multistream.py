#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-20 multistream decode client: N concurrent greedy streams (OpenAI chat API, SSE streaming, ignore_eos, fixed
max_tokens), each a different prompt from the bench pool (client.py's 4 chat prompts + first 4 Hermes-suite items, fixed
order). The PROMPTS pool is split into batches of N started together (batch b, slot s = prompt b*N + s), so every point
generates the same prompts x MAXTOK tokens whatever N is. Per stream: TTFT, decode tok/s excluding TTFT
((tokens-1) / (t_last - t_first)), finish_reason. Per batch: aggregate tok/s over the full-overlap window
[max t_first, min t_last] (cumulative completion_tokens per chunk via continuous_usage_stats) and wall tok/s.
MTP acceptance from /metrics before/after the point.   env URL N MAXTOK NPROMPT HERMES   -> JSON lines on stdout"""
import json, os, re, sys, threading, time, urllib.request
U = os.environ.get("URL", "http://127.0.0.1:8095"); N = int(os.environ.get("N", "1")); MAXTOK = int(os.environ.get("MAXTOK", "512"))
NP = int(os.environ.get("NPROMPT", "8")); HS = os.environ.get("HERMES", "/data/heteroflash/cache/hermes_suite/items")
chats = [
  "Write a detailed essay about the history of river navigation and its effect on European trade.",
  "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using pytest.",
  "I'm planning a 3-day trip to Kyoto in November. Suggest an itinerary with food recommendations.",
  "A train leaves at 9:40 and travels 230 km at 82 km/h, then 140 km at 61 km/h with a 12 minute stop between. When does it arrive? Explain step by step.",
]
pool = [("chat%d" % i, [{"role": "user", "content": p}], None) for i, p in enumerate(chats)]
for cat in ["tool_calling", "multi_turn", "coding", "prose", "reasoning"]:
    for line in open(os.path.join(HS, cat + ".jsonl")).readlines()[:1]:
        it = json.loads(line); pool.append((it["id"], it["messages"], it.get("tools")))
pool = pool[:NP]
def metrics():
    txt = urllib.request.urlopen(U + "/metrics").read().decode(); tot = {}
    for line in txt.splitlines():
        m = re.match(r'vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{.*\} ([0-9.e+]+)', line)
        if m: tot[m.group(1)] = float(m.group(2))
    return tot
def stream(i, name, msgs, tools, res, t_go):
    b = {"model": "GLM-5.3-Flash", "messages": msgs, "max_tokens": MAXTOK, "temperature": 0, "ignore_eos": True, "stream": True,
         "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    if tools: b["tools"] = tools
    r = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    while time.perf_counter() < t_go: pass
    t0 = time.perf_counter(); pts = []; fin = None; ntok = 0
    with urllib.request.urlopen(r, timeout=3600) as f:
        for raw in f:
            line = raw.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            o = json.loads(d); t = time.perf_counter()
            u = o.get("usage") or {}
            if u.get("completion_tokens") is not None and u["completion_tokens"] > ntok:
                ntok = u["completion_tokens"]; pts.append((t, ntok))
            for c in o.get("choices") or []:
                if c.get("finish_reason"): fin = c["finish_reason"]
    tf, tl = pts[0][0], pts[-1][0]
    res[i] = {"prompt": name, "slot": i, "t_send": t0, "t_first": tf, "t_last": tl, "pts": pts, "tokens": ntok, "finish": fin,
              "ttft_s": round(tf - t0, 3), "decode_tok_s": round((ntok - pts[0][1]) / (tl - tf), 2) if tl > tf else None}
def tokens_at(pts, t):
    n = 0
    for tt, k in pts:
        if tt <= t: n = k
        else: break
    return n
m0 = metrics(); batches = [pool[k:k + N] for k in range(0, len(pool), N)]; allrows = []; bsum = []
for bi, bat in enumerate(batches):
    res = [None] * len(bat); t_go = time.perf_counter() + 0.05
    th = [threading.Thread(target=stream, args=(s, *bat[s], res, t_go)) for s in range(len(bat))]
    [t.start() for t in th]; [t.join() for t in th]
    a, z = max(r["t_first"] for r in res), min(r["t_last"] for r in res)
    ov = sum(tokens_at(r["pts"], z) - tokens_at(r["pts"], a) for r in res) / (z - a) if z > a else None
    ts = min(r["t_send"] for r in res); te = max(r["t_last"] for r in res)
    for r in res:
        row = {k: v for k, v in r.items() if k not in ("pts", "t_send", "t_first", "t_last")}; row["batch"] = bi; row["N"] = N
        print(json.dumps(row), flush=True); allrows.append(row)
    bsum.append({"batch": bi, "overlap_s": round(z - a, 3), "overlap_tok_s": round(ov, 2) if ov else None,
                 "wall_s": round(te - ts, 3), "wall_tok_s": round(sum(r["tokens"] for r in res) / (te - ts), 2)})
m1 = metrics(); d = m1.get("drafts", 0) - m0.get("drafts", 0); acc = m1.get("accepted_tokens", 0) - m0.get("accepted_tokens", 0)
ok = all(r["tokens"] == MAXTOK for r in allrows)   # finish may read tool_calls (parser) with ignore_eos; tokens are what count
ps = [r["decode_tok_s"] for r in allrows if r["decode_tok_s"]]
print(json.dumps({"summary": True, "N": N, "streams_ok": ok, "per_stream_decode_tok_s_mean": round(sum(ps) / len(ps), 2),
                  "aggregate_overlap_tok_s_mean": round(sum(b["overlap_tok_s"] for b in bsum) / len(bsum), 2),
                  "wall_tok_s_mean": round(sum(b["wall_tok_s"] for b in bsum) / len(bsum), 2),
                  "ttft_s_mean": round(sum(r["ttft_s"] for r in allrows) / len(allrows), 3),
                  "drafts": d, "committed_per_draft_step": round(1 + acc / max(d, 1), 3), "batches": bsum}), flush=True)
