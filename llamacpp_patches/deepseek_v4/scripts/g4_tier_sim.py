#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Tier simulation on route_dump output: static GPU top-18% (by calib frequency) + RAM tier of 26% of experts as
# (a) static next-by-frequency or (b) LRU (reset per 4096-token chunk). Scored on held-out chunks. NVMe = misses.
import sys, json, collections, importlib.util
import numpy as np
NE = 384; G = int(NE * 0.18); R = int(NE * 0.26)
import struct
f = open(sys.argv[1], "rb"); recs = collections.defaultdict(dict); chunk = None
while True:
    b = f.read(4)
    if len(b) < 4: break
    nl = struct.unpack("<i", b)[0]
    if nl == -1: chunk = struct.unpack("<q", f.read(8))[0]; continue
    name = f.read(nl).decode(); ty = struct.unpack("<i", f.read(4))[0]; ne0, ne1 = struct.unpack("<qq", f.read(16))
    raw = f.read(ne0 * ne1 * 4)
    if len(raw) < ne0 * ne1 * 4: break
    if name.startswith("ffn_moe_topk-") and " " not in name:
        recs[int(name.split("-")[1])][chunk] = np.frombuffer(raw, dtype=np.int32).reshape(ne1, ne0)
out = {}
for il in sorted(recs):
    t = recs[il]; calib = [c for c in t if c % 4 in (0, 1)]; hold = sorted(c for c in t if c % 4 in (2, 3))
    order = np.argsort(-np.bincount(np.concatenate([t[c].ravel() for c in calib]), minlength=NE))
    gpu = set(order[:G].tolist()); ram_static = set(order[G:G + R].tolist())
    tot = g = rs = rl = 0
    for c in hold:
        lru = collections.OrderedDict()
        for row in t[c]:
            for e in row.tolist():
                tot += 1
                if e in gpu: g += 1; continue
                if e in ram_static: rs += 1
                if e in lru: rl += 1; lru.move_to_end(e)
                else:
                    lru[e] = 1
                    if len(lru) > R: lru.popitem(last=False)
    out[f"L{il}"] = dict(gpu=round(g / tot, 3), ram_static=round(rs / tot, 3), nvme_static=round(1 - (g + rs) / tot, 3),
                         ram_lru=round(rl / tot, 3), nvme_lru=round(1 - (g + rl) / tot, 3))
    print(il, out[f"L{il}"], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
