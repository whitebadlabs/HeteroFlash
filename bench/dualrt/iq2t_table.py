# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""iq2t_table.py DIR TAG REF name...: vs-Q8 KL / dNLL / top-1, worst domain, paired KL vs REF, tier stats per pass."""
import json, os, sys
d, tag, ref = sys.argv[1:4]
print("| pass | KL vs Q8 | dNLL | top-1 | worst domain | paired KL vs ref | iq2 exp | forced res | mean picks | cpu exp |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in sys.argv[4:]:
    q = json.load(open(f"{d}/q_{tag}_{n}_vs_q8_bal.json")); o = q["_overall"]
    wd = max((k for k in q if not k.startswith("_")), key=lambda k: q[k]["kld_mean"])
    pf = f"{d}/q_{tag}_{n}_vs_{ref}.json"; pk = json.load(open(pf))["kld_mean"] if os.path.exists(pf) else None
    a, b = json.load(open(f"{d}/q_{tag}_{n}_stats0.json")), json.load(open(f"{d}/q_{tag}_{n}_stats1.json"))
    pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
    c = sum(pb[k][0] - pa[k][0] for k in pa) or 1; f = lambda i: sum(pb[k][i] - pa[k][i] for k in pa) / c
    print(f"| {n} | {o['kld_mean']:.4f} | {o['dnll_mean']:+.4f} | {100 * o['same_top']:.1f}% | {wd} {q[wd]['kld_mean']:.3f} | "
          f"{'-' if pk is None else f'{pk:.4f}'} | {f(5):.2f} | {f(4):.2f} | {f(6):.2f} | {f(7):.2f} |")
