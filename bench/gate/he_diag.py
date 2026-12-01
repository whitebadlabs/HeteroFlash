# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
import json, subprocess, sys, collections
T = "/data/heteroflash/repo/data/gate/tasks"; R = "/data/heteroflash/repo/results/2026-11-28-gate/runs"
items = {it["id"]: it for it in (json.loads(l) for l in open(f"{T}/humaneval.jsonl"))}
for pt in ("ref", "k8", "L32"):
    c = collections.Counter(); fin = collections.Counter(); ex = []
    for l in open(f"{R}/gg2_{pt}_humaneval.jsonl"):
        r = json.loads(l); it = items[r["id"]]; fin[r["finish"]] += 1
        prog = it["prompt"] + r["text"] + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
        try:
            p = subprocess.run([sys.executable, "-I", "-c", prog], capture_output=True, timeout=20, text=True)
            err = "ok" if p.returncode == 0 else (p.stderr.strip().splitlines() or ["?"])[-1].split(":")[0]
        except subprocess.TimeoutExpired: err = "Timeout"
        c[err] += 1
        if pt == "ref" and err not in ("ok", "AssertionError") and len(ex) < 5: ex.append((r["id"], err, r["finish"], r["tokens"], r["text"][:160]))
    print(pt, dict(c), dict(fin))
    for e in ex: print("   ", e)
