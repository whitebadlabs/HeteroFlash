#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
import glob, json, re, sys
pat = sys.argv[1] if len(sys.argv) > 1 else "*"
print("| tag | decode tok/s (median) | 2K TTFT s | draft accept | VRAM MiB | RSS GB (anon) | env | args |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"/data/pc/out/srv-{pat}.json")):
    d = json.load(open(f))
    acc = d.get("draft_accept")
    srvlog = open(f"/data/pc/logs/srv-{d['tag']}.log", errors="replace").read()
    hits = re.findall(r"llama_moe_cache: (\w+): hits = \d+, misses = \d+ \(\d+ on the CPU\), hit rate = ([\d.]+)%", srvlog)
    hr = (" cache hit " + ",".join(f"{n}={h}%" for n, h in hits[-2:])) if hits else ""
    print(f"| {d['tag']} | {d['decode_tps_median']:.2f} | {d['ttft_ms_median']/1000:.2f} | {'' if acc is None else f'{acc:.2f}'} | {d.get('vram_mib_max','')} | "
          f"{d.get('rss_kb_max',0)/1e6:.1f} ({d.get('rss_anon_kb_max',0)/1e6:.1f}) | {d.get('env','')}{hr} | {d.get('args','').replace(' -m models/','')[:90]} |")
