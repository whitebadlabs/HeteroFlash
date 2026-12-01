#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
"""c=1 decode tok/s + 2K TTFT against a running llama-server. Usage: bench_dsv4.py PORT OUT.json"""
import json, os, sys, time, urllib.request
PORT, OUT = int(sys.argv[1]), sys.argv[2]
NPRED = int(os.environ.get("NPRED", "48")); NPROMPT = int(os.environ.get("NPROMPT", "2")); TTFT = int(os.environ.get("TTFT", "1"))
BASE = f"http://127.0.0.1:{PORT}"
PROMPTS = [
    "Explain the difference between a food chain and a food web, with two concrete examples of each.",
    "A train leaves at 9:40 and travels 210 km at 84 km/h. A second train leaves at 10:05 on the same track at 105 km/h. When does the second catch up? Show the steps.",
    "Write a Python function that returns the n-th prime number, with a docstring and two unit tests.",
    "Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle.",
    "Summarize the causes and consequences of the 1929 stock market crash in five bullet points.",
    "Translate into French and explain any idioms: The early bird catches the worm, but the second mouse gets the cheese.",
    "Write a SQL query that returns, for each customer, their three most recent orders and the total amount of those orders.",
    "What are the main differences between TCP and UDP? Give one application that suits each and explain why.",
]
def post(path, body, timeout=7200):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
t0 = time.time()
while True:
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
            if r.status == 200: break
    except Exception: pass
    if time.time() - t0 > 3600: sys.exit("server not ready")
    time.sleep(3)
res = {"load_s": time.time() - t0, "decode": [], "ttft": []}
print("ready after", round(res["load_s"]), "s", flush=True)
for i, p in enumerate(PROMPTS[:NPROMPT]):
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": NPRED, "temperature": 0, "cache_prompt": False})
    tm = r.get("timings", {})
    d = {"prompt": i, "n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "pp_ms": tm.get("prompt_ms"),
         "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
         "text": (r["choices"][0]["message"].get("reasoning_content") or "")[:300] + " || " + (r["choices"][0]["message"].get("content") or "")[:300]}
    res["decode"].append(d); print(json.dumps(d), flush=True)
if TTFT:
    TN = int(os.environ.get("TTFT_N", "2048"))
    text = open("/data/dsv4/data/q_kld_holdout.txt", encoding="utf-8").read()[:max(30000, TN * 6)]
    toks = post("/tokenize", {"content": text})["tokens"][:TN]
    assert len(toks) == TN, len(toks)
    for _ in range(TTFT):
        r = post("/completion", {"prompt": toks, "n_predict": 1, "cache_prompt": False, "temperature": 0})
        tm = r["timings"]; res["ttft"].append({"prompt_n": tm["prompt_n"], "prompt_ms": tm["prompt_ms"]}); print(json.dumps(res["ttft"][-1]), flush=True)
tps = sorted(d["tps"] for d in res["decode"] if d["tps"])
res["decode_tps_median"] = tps[len(tps)//2] if tps else None
res["decode_tps_mean"] = sum(tps) / len(tps) if tps else None
late = [d["tps"] for d in res["decode"][4:] if d["tps"]]
if late: res["decode_tps_mean_last4"] = sum(late) / len(late)
res["ttft_ms_median"] = sorted(x["prompt_ms"] for x in res["ttft"])[len(res["ttft"])//2] if res["ttft"] else None
acc = [(d["draft_n"], d["draft_acc"]) for d in res["decode"] if d.get("draft_n")]
if acc: res["draft_accept"] = sum(a for _, a in acc) / max(1, sum(n for n, _ in acc))
json.dump(res, open(OUT, "w"), indent=1)
print("SUMMARY", json.dumps({k: v for k, v in res.items() if k not in ("decode", "ttft")}), flush=True)
