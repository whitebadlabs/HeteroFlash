#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
"""greedy decode check: 2 prompts x 128 tokens, save the full reasoning + content token text. usage: dcheck.py PORT OUT.json"""
import json, sys, time, urllib.request
PORT, OUT = int(sys.argv[1]), sys.argv[2]
B = f"http://127.0.0.1:{PORT}"
def post(p, b):
    r = urllib.request.Request(B + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=3600).read())
t0 = time.time()
while time.time() - t0 < 900:
    try:
        if urllib.request.urlopen(B + "/health", timeout=5).status == 200: break
    except Exception: time.sleep(3)
P = ["Explain the difference between a food chain and a food web, with two concrete examples of each.",
     "Write a Python function that returns the n-th prime number, with a docstring and two unit tests."]
res = []
for p in P:
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": 128, "temperature": 0, "cache_prompt": False})
    m = r["choices"][0]["message"]
    res.append({"text": (m.get("reasoning_content") or "") + "||" + (m.get("content") or ""), "tps": r["timings"]["predicted_per_second"]})
json.dump(res, open(OUT, "w"), indent=1)
print(OUT, [x["tps"] for x in res])
