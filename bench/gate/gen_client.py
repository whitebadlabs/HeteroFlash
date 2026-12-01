#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate B1 generation smoke: 32 fixed prompts (4 cycle-anatomy chats + 10 Hermes items + 18 short tasks), MTP on (server),
max_tokens 256, temperature 0 unless env TEMP (generation-path fault: sampler not greedy; seed fixed), env MODE:
  chat (default) = /v1/chat/completions;  raw = the same user text sent to /v1/completions with NO chat template (template drift);
  eos = chat + ignore_eos (stop-token drift).  One JSON line per request (text = reasoning|content|tool_calls, tokens, finish, accept)."""
import json, os, re, sys, time, urllib.request
sys.path.insert(0, "/data/heteroflash/repo/bench/dualrt")
U = os.environ.get("URL", "http://127.0.0.1:8095"); TEMP = float(os.environ.get("TEMP", "0")); MODE = os.environ.get("MODE", "chat")
HS = "/data/heteroflash/cache/hermes_suite/items"
def post(path, body):
    r = urllib.request.Request(U + path, data=json.dumps(dict(body, model="GLM-5.3-Flash")).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); o = json.load(urllib.request.urlopen(r, timeout=3600)); return o, time.perf_counter() - t0
def metrics():
    txt = urllib.request.urlopen(U + "/metrics").read().decode(); acc, tot = {}, {}
    for line in txt.splitlines():
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{.*position="(\d+)".*\} ([0-9.e+]+)', line)
        if m: acc[int(m.group(1))] = float(m.group(2))
        m = re.match(r'vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{.*\} ([0-9.e+]+)', line)
        if m: tot[m.group(1)] = float(m.group(2))
    return acc, tot
P = [("prose", "Write a detailed essay about the history of river navigation and its effect on European trade.", None),
     ("code", "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using pytest.", None),
     ("chat", "I'm planning a 3-day trip to Kyoto in November. Suggest an itinerary with food recommendations.", None),
     ("reasoning", "A train leaves at 9:40 and travels 230 km at 82 km/h, then 140 km at 61 km/h with a 12 minute stop between. When does it arrive? Explain step by step.", None)]
for cat in ["tool_calling", "multi_turn", "coding", "prose", "reasoning"]:
    for line in open(os.path.join(HS, cat + ".jsonl")).readlines()[0:2]:
        it = json.loads(line); P.append(("hermes:" + it["id"], it["messages"], it.get("tools")))
for i, q in enumerate(["Summarise the causes of the French Revolution in five bullet points.", "Translate into German: 'The meeting was moved to Thursday because the manager is ill.'",
    "Write a haiku about winter light.", "Explain what a hash table is to a 10-year-old.", "List the first 15 prime numbers.", "Write a SQL query that returns the top 3 customers by total order value.",
    "What is the derivative of x^3 * sin(x)?", "Give three tips for writing clear commit messages.", "Write a short dialogue between a cat and a dog about breakfast.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.", "Explain the difference between TCP and UDP.", "Write a bash one-liner that counts lines in all .py files recursively.",
    "Describe the water cycle in four sentences.", "What are the main differences between a list and a tuple in Python?", "Write a limerick about a programmer.",
    "Name five countries in South America and their capitals.", "Explain why the sky is blue.", "Write a JSON object describing a book with title, author, year and tags."]):
    P.append((f"short{i:02d}", q, None))
assert len(P) == 32
post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
for name, msg, tools in P:
    msgs = msg if isinstance(msg, list) else [{"role": "user", "content": msg}]
    a0, t0 = metrics()
    b = {"max_tokens": 256, "temperature": TEMP}
    if TEMP > 0: b["seed"] = 1234
    if MODE == "raw":
        o, dt = post("/v1/completions", dict(b, prompt="\n\n".join(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content")) for m in msgs)))
        c = o["choices"][0]; text = c["text"]
    else:
        if MODE == "eos": b["ignore_eos"] = True
        if tools: b["tools"] = tools
        o, dt = post("/v1/chat/completions", dict(b, messages=msgs)); c = o["choices"][0]; m = c["message"]
        text = (m.get("reasoning_content") or m.get("reasoning") or "") + "|" + (m.get("content") or "") + "|" + json.dumps(m.get("tool_calls") or [])
    a1, t1 = metrics(); d = t1.get("drafts", 0) - t0.get("drafts", 0)
    print(json.dumps({"workload": name, "tokens": o["usage"]["completion_tokens"], "finish": c.get("finish_reason"), "s": round(dt, 3),
                      "tok_s": round(o["usage"]["completion_tokens"] / dt, 2), "drafts": d,
                      "per_pos_accept": [round((a1.get(i, 0) - a0.get(i, 0)) / max(d, 1), 3) for i in range(3)], "text": text}), flush=True)
