#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-24 gpuopt: robust ms/cycle per speed round. Some rounds contain short hermes requests with a fixed ~2.5 s stall
(per-request ms/cycle 450-530 instead of ~75; seen in every config, e.g. go1 ref r2, go2a k1e0 r2, go2f r2/r3). Here a request
counts only if its own ms/cycle is < 100; ms/cycle = sum(s) / sum(drafts), tok/s = sum(tokens) / sum(s) over the kept requests."""
import json, glob, os, re, statistics, sys
FO = "/data/heteroflash/repo/results/2026-11-24-gpuopt"
pts = {}
for f in sorted(glob.glob(f"{FO}/go*_r[0-9]_client.jsonl")):
    m = re.match(r"(go\w+?)_(\w+)_r(\d)_client.jsonl", os.path.basename(f))
    rows = [json.loads(l) for l in open(f) if l.strip()]
    keep = [r for r in rows if 1e3 * r["s"] / max(r["drafts"], 1) < 100]
    s = sum(r["s"] for r in keep); d = sum(r["drafts"] for r in keep); t = sum(r["tokens"] for r in keep)
    pts.setdefault(f"{m.group(1)} {m.group(2)}", []).append((round(1e3 * s / d, 2), round(t / d, 3), round(t / s, 2), len(rows) - len(keep)))
out = {}
for k, v in pts.items():
    out[k] = {"ms": [x[0] for x in v], "committed": [x[1] for x in v], "tok_s": [x[2] for x in v], "dropped": [x[3] for x in v],
              "med_ms": statistics.median(x[0] for x in v), "med_committed": statistics.median(x[1] for x in v), "med_tok_s": statistics.median(x[2] for x in v)}
    print(f"{k:22s} ms {out[k]['ms']} med {out[k]['med_ms']:.2f} | committed med {out[k]['med_committed']:.3f} | tok/s {out[k]['tok_s']} med {out[k]['med_tok_s']:.2f} | dropped {out[k]['dropped']}")
json.dump(out, open(f"{FO}/robust_ms.json", "w"), indent=1)
