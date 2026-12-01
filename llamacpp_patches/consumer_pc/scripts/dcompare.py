#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
import json, sys
def load(t): return json.load(open(f"/data/pc/out/dc-{t}.json"))
def agree(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n
pairs = [p.split(":") for p in sys.argv[1:]]
for a, b in pairs:
    A, Bv = load(a), load(b)
    print(f"{a} vs {b}: common prefix chars per prompt", [agree(x["text"], y["text"]) for x, y in zip(A, Bv)], "of", [len(x["text"]) for x in A])
