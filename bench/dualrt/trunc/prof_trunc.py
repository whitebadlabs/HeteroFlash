# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
import os, sys, json, time, numpy as np, torch
sys.argv = ["x"]
src = open("/drt/test_trunc.py").read()
head = src.split("# ---------------------------------------------------------------- (1)")[0]
head = head.replace("HERE = os.path.dirname(os.path.abspath(__file__))", "HERE = \"/drt\""); exec(head)
from torch.profiler import profile, ProfilerActivity
for n_ in (256, 512):
    ok_e = [e for e in range(NE) if tmeta(10, n_)["ok"][e]]
    tpb = build([(10, e, n_, "copy") for e in ok_e]); S = len(ok_e)
    xs = torch.from_numpy(np.load(XCAP)["x_7"][:4].copy()).view(torch.bfloat16).to(dev).contiguous()
    for n in (1, 8, 16):
        lists = [torch.tensor([(l * 16 + k) % S for k in range(n)] + [0] * (32 - n), dtype=torch.int32, device=dev) for l in range(42)]
        cnt = torch.tensor([n], dtype=torch.int32, device=dev); iwb = torch.rand(32 * MT, device=dev) * 0.2; yb = torch.zeros(4, H, device=dev)
        for l in range(42): ext.trunc_moe(xs, lists[l], cnt, iwb, tpb, hbuf2, yb)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for r in range(5):
                for l in range(42): ext.trunc_moe(xs, lists[l], cnt, iwb, tpb, hbuf2, yb)
            torch.cuda.synchronize()
        tot = {}
        for ev in p.events():
            if ev.device_type.name == "CUDA":
                k = "gate_up" if "gate_up" in ev.name else ("down" if "down" in ev.name else ev.name[:30])
                tot[k] = tot.get(k, 0) + ev.device_time_total if hasattr(ev, "device_time_total") else 0
        print(n_, n, {k: round(v / (5 * 42), 1) for k, v in tot.items()}, flush=True)
    KEEP.clear(); torch.cuda.empty_cache()
