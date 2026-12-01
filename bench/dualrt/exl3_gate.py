# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""Health gate for a speed point-round (2026-11-20): workstation decode round trip vs the d6 fit
rt = 0.272 + 0.0706 x CPU experts per layer-window (11-19, healthy es). ok if measured <= 1.10 x fit.
  exl3_gate.py WAITS.json STATS0.json STATS1.json"""
import json, sys
w = json.load(open(sys.argv[1])); a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
pa, pb = a["per_layer_calls_U_cap_R"], b["per_layer_calls_U_cap_R"]
c = sum(pb[k][0] - pa[k][0] for k in pa) or 1
U = sum(pb[k][1] - pa[k][1] for k in pa) / c; g = sum(pb[k][2] - pa[k][2] for k in pa) / c
fit = 0.272 + 0.0706 * (U - g); rt = w["decode_round_trip_ms"]
print(json.dumps({"tok_s": w["tok_s"], "U": round(U, 2), "gpu": round(g, 2), "cpu": round(U - g, 2), "rt_ms": rt, "fit_ms": round(fit, 3),
                  "ratio": round(rt / fit, 3), "gate": "ok" if rt <= 1.10 * fit else "FAIL"}))
