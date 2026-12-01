#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
import glob, json, re, os
print("SPEED")
for f in sorted(glob.glob("/data/dsv4/out/srv-*.json"), key=os.path.getmtime):
    d = json.load(open(f)); tps = [round(x["tps"], 2) for x in d["decode"] if x.get("tps")]
    print(f"{d['tag']:10s} decode {tps} median {d['decode_tps_median']:.2f} ttft {d['ttft_ms_median'] and round(d['ttft_ms_median']/1000)} s vram {d['vram_mib_max']} load {round(d['load_s'])} acc {d.get('draft_accept')} env [{d['env']}]")
print("KL")
for f in sorted(glob.glob("/data/dsv4/logs/phaseb/kl-*.log"), key=os.path.getmtime):
    s = open(f).read(); g = lambda p: (re.search(p, s) or [None, None])[1]
    print(f"{os.path.basename(f)[3:-4]:6s} PPL {g(r'Mean PPL\(Q\)\s+:\s+([\d.]+)') or g(r'Final estimate: PPL = ([\d.]+)')} KLD {g(r'Mean    KLD:\s+([\d.]+)')} top1 {g(r'Same top p:\s+([\d.]+)')} p99 {g(r'99.0%\s+KLD:\s+([\d.]+)')}")
