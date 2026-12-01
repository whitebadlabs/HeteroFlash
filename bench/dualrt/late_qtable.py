#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-25 late weak picks: quality table for one boot (q_TAG_*_vs_q8_bal.json; paired vs the boot's first pass if present).
  late_qtable.py FO TAG"""
import glob, json, os, re, sys
fo, tag = sys.argv[1:3]
doms = ["writing_chat", "knowledge_qa", "math", "code", "multilingual", "instruction_following", "long_context"]
rows = []
for f in sorted(glob.glob(f"{fo}/q_{tag}_*_vs_q8_bal.json"), key=os.path.getmtime):
    n = re.search(rf"q_{tag}_(.+)_vs_q8_bal.json$", f).group(1); d = json.load(open(f))
    pf = glob.glob(f"{fo}/q_{tag}_{n}_vs_*.json"); pf = [p for p in pf if not p.endswith("_vs_q8_bal.json")]
    pk = None
    if pf:
        try:
            pk = json.load(open(pf[0])).get("_overall", json.load(open(pf[0]))).get("kld_mean")
        except Exception:
            pk = None
    try:
        a, b = json.load(open(f"{fo}/q_{tag}_{n}_stats0.json")), json.load(open(f"{fo}/q_{tag}_{n}_stats1.json"))
        lw = [y - x for x, y in zip(a.get("late_windows_picks_experts") or [0] * 3, b.get("late_windows_picks_experts") or [0] * 3)]
    except Exception:
        lw = [None] * 3
    rows.append((n, d, pk, lw))
print("| pass | overall KL | worst domain | " + " | ".join(doms) + " | dNLL | same_top | paired KL vs first | late layer-windows / picks / experts |")
print("|---" * (len(doms) + 7) + "|")
for n, d, pk, lw in rows:
    w = max(doms, key=lambda k: d[k]["kld_mean"] if k in d else -1)
    o = d["_overall"]
    print(f"| {n} | {o['kld_mean']:.4f} | {w} {d[w]['kld_mean']:.3f} | " + " | ".join(f"{d[k]['kld_mean']:.3f}" if k in d else "-" for k in doms)
          + f" | {o['dnll_mean']:+.4f} | {o['same_top']:.3f} | {pk if pk is None else round(pk, 4)} | {' / '.join(str(v) for v in lw)} |")
