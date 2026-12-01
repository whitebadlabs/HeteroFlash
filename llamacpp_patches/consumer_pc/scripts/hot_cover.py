#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
"""Static hot-expert coverage: choose the GPU-resident experts from calibration counts, score on held-out eval counts.
usage: hot_cover.py CALIB.counts.csv EVAL.counts.csv EXPERT_MIB N_MOE_LAYERS BUDGET_MIB[,BUDGET_MIB...] [top_k]"""
import csv, sys
from collections import defaultdict
def load(p):
    d = defaultdict(dict)
    for r in csv.DictReader(open(p)):
        d[int(r["layer"])][int(r["expert"])] = int(r["count"])
    return d
cal, ev = load(sys.argv[1]), load(sys.argv[2])
emib, nl = float(sys.argv[3]), int(sys.argv[4])
budgets = [float(x) for x in sys.argv[5].split(",")]
layers = sorted(ev)
tot = sum(sum(v.values()) for v in ev.values())
ne = max(len(v) for v in cal.values())
print(f"eval picks {tot}, layers {len(layers)}, experts/layer {ne}, expert {emib:.2f} MiB")
for B in budgets:
    nexp = int(B // emib)
    # layer split: whole layers (the last ones, as -ncmoe keeps the first N on the CPU)
    nlay = min(nl, nexp // ne)
    lay_set = layers[len(layers) - nlay:] if nlay else []
    cov_layer = sum(sum(ev[l].values()) for l in lay_set) / tot
    # global static hot set by calibration count
    allc = sorted(((c, l, e) for l in cal for e, c in cal[l].items()), reverse=True)[:nexp]
    hot = {(l, e) for _, l, e in allc}
    cov_hot = sum(c for l in ev for e, c in ev[l].items() if (l, e) in hot) / tot
    # per-layer equal share
    per = nexp // len(layers)
    hot2 = set()
    for l in layers:
        for e, _ in sorted(cal[l].items(), key=lambda x: -x[1])[:per]: hot2.add((l, e))
    cov_hot2 = sum(c for l in ev for e, c in ev[l].items() if (l, e) in hot2) / tot
    # oracle (eval counts themselves)
    allo = sorted((c for l in ev for c in ev[l].values()), reverse=True)[:nexp]
    print(f"budget {B:.0f} MiB = {nexp} experts ({100*nexp/(ne*len(layers)):.1f}%): layer split {nlay} layers -> {100*cov_layer:.1f}% of picks on GPU; "
          f"static hot (global, calib) {100*cov_hot:.1f}%; static hot (per layer) {100*cov_hot2:.1f}%; oracle {100*sum(allo)/tot:.1f}%")
