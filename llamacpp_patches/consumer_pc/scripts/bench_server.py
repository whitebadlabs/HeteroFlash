#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
"""c=1 decode tok/s and 2K TTFT against a running llama-server. Usage: bench_server.py PORT OUT.json [n_predict]"""
import json, os, sys, time, urllib.request
PORT, OUT = int(sys.argv[1]), sys.argv[2]
NPRED = int(sys.argv[3]) if len(sys.argv) > 3 else 192
BASE = f"http://127.0.0.1:{PORT}"
PROMPTS = [
    "Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle.",
    "Explain the difference between a food chain and a food web, with two concrete examples of each.",
    "Write a Python function that returns the n-th prime number, with a docstring and two unit tests.",
    "A train leaves at 9:40 and travels 210 km at 84 km/h. A second train leaves at 10:05 on the same track at 105 km/h. When does the second catch up? Show the steps.",
]
def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
def wait_ready(t=1800):
    t0 = time.time()
    while time.time() - t0 < t:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(3)
    return False
assert wait_ready(), "server not ready"
res = {"decode": [], "ttft": None}
# warmup (also fills caches for the expert cache runs)
post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0, "cache_prompt": False})
REPS = int(os.environ.get("BENCH_REPS", "2")); TREPS = int(os.environ.get("BENCH_TTFT_REPS", "3"))
for rep in range(REPS):
    for i, p in enumerate(PROMPTS):
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": NPRED, "temperature": 0,
                                         "cache_prompt": False, "timings_per_token": False})
        tm = r.get("timings", {})
        d = {"rep": rep, "prompt": i, "n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"),
             "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
             "text_head": r["choices"][0]["message"].get("content", "")[:80]}
        res["decode"].append(d); print(json.dumps(d), flush=True)
# TTFT at 2048 prompt tokens
text = open("/data/pc/data/q_kld_holdout.txt", encoding="utf-8").read()[:20000]
toks = post("/tokenize", {"content": text})["tokens"][:2048]
tt = []
for rep in range(TREPS):
    r = post("/completion", {"prompt": toks, "n_predict": 1, "cache_prompt": False, "temperature": 0})
    tm = r["timings"]; tt.append({"prompt_n": tm["prompt_n"], "prompt_ms": tm["prompt_ms"], "pp_tps": tm["prompt_per_second"]})
    print(json.dumps(tt[-1]), flush=True)
res["ttft"] = tt
tps = sorted(d["tps"] for d in res["decode"] if d["tps"])
res["decode_tps_median"] = tps[len(tps)//2]
res["ttft_ms_median"] = sorted(x["prompt_ms"] for x in tt)[len(tt)//2]
acc = [(d["draft_n"], d["draft_acc"]) for d in res["decode"] if d.get("draft_n")]
if acc: res["draft_accept"] = sum(a for _, a in acc) / max(1, sum(n for n, _ in acc))
json.dump(res, open(OUT, "w"), indent=1)
print("SUMMARY", json.dumps({k: v for k, v in res.items() if k not in ("decode", "ttft")}))
