#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
import glob, re, sys
for f in sorted(glob.glob("/data/pc/logs/kl-*.log")):
    s = open(f, errors="replace").read()
    def g(pat):
        m = re.search(pat, s); return m.group(1) if m else "-"
    print(f.split("kl-")[1][:-4].ljust(34), "KLD", g(r"Mean    KLD:\s+([-\d.]+\s+±\s+[\d.]+)"), "| top1", g(r"Same top p:\s+([\d.]+ ± [\d.]+) %"),
          "| p99KLD", g(r"99\.0%   KLD:\s+([\d.]+)"), "| PPLQ", g(r"Mean PPL\(Q\)\s+:\s+([\d.]+)"))
