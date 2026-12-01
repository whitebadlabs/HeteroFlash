#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate phase 1: build bench/dualrt/hook_fault = hook_lane + run-time fault injection (production hooks untouched).
Switch: /out/drt_fault.req "CLASS S" (or "none"); consumed at the next step (layer 3 MoE call), echoed to drt_fault.done.
Classes (all off = no tensor touched -> must be md5-identical to hook_lane):
  scale S     routed-expert weights x (1+S), all MoE layers (= dequant scale error of every routed expert)
  drop S      zero the highest-weight routed pick in S layers (1: [23]; 8: [5,10,..,40]; else all 3-44)
  router S    router logits + S * std(logits) * N(0,1) (seeded per layer + step)
  pos S       DSA selector positions + S for positions >= 1024 (GLM-5.3-Flash is NoPE: positions only reach the pooled indexer)
  mask S      DSA selector positions - S (clamped >= 0): the selector sees S fewer tokens (off-by-S visibility)
  kv S        MLA latent kv (pre-norm, cached) + S * std * N(0,1) for positions >= 1024 (KV corruption after P = 1024)
  num S       MLA o_proj output: bf16 mantissa truncated to S bits (7 = exact)
Capture: rows [n/2, n-1) for requests longer than 4095 tokens (2K chunks unchanged: rows [1024, 2047))."""
import os, re, shutil, sys
D = "/data/heteroflash/repo/bench/dualrt"; src, dst = f"{D}/hook_lane", f"{D}/hook_fault"
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst)
p = f"{dst}/sitecustomize.py"; s = open(p).read()

def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:60], s.count(old)); s = s.replace(old, new)

G = '''
    # ---- 2026-11-28 hook_fault: run-time fault injection (gate calibration). See bench/gate/mk_hook_fault.py.
    _FREQ = os.environ.get("HF_SPLIT_FAULT_REQ", "/out/drt_fault.req")
    _FT = {"cls": "none", "s": 0.0, "hits": {}, "steps": 0, "pos": None, "set": 0}

    def _fault_poll():
        if not os.path.exists(_FREQ):
            return
        try:
            v = open(_FREQ).read().split()
            _FT.update(cls=(v[0] if v else "none"), s=(float(v[1]) if len(v) > 1 else 0.0), hits={}, steps=0, set=_FT["set"] + 1)
            msg = f"fault set: {_FT['cls']} {_FT['s']}"
        except Exception as ex:  # noqa: BLE001
            msg = f"fault FAILED: {ex!r}"
        _log(msg)
        try:
            os.remove(_FREQ)
        except OSError:
            pass
        with open(_FREQ.replace(".req", ".done"), "w") as f:
            f.write(msg + "\\n")

    def _fhit(k, n=1):
        _FT["hits"][k] = _FT["hits"].get(k, 0) + int(n)

    def _drop_layers(n):
        return {23} if n == 1 else (set(range(5, 41, 5)) if n == 8 else set(range(_FIRST, _LAST + 1)))

    def _fnoise(shape, device, seed):
        import torch
        g = torch.Generator(device=device); g.manual_seed(int(seed) & 0x7FFFFFFF)
        return torch.randn(shape, generator=g, device=device, dtype=torch.float32)

    def _mla_pre(mod, args, kwargs):
        import torch
        pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
        _FT["pos"] = pos
        c = _FT["cls"]
        if c not in ("pos", "mask") or pos is None:
            return None
        k = int(_FT["s"])
        new = torch.where(pos >= 1024, pos + k, pos) if c == "pos" else torch.clamp(pos - k, min=0)
        _fhit(c, int((new != pos).sum()))
        if "positions" in kwargs:
            kwargs = dict(kwargs); kwargs["positions"] = new; return args, kwargs
        a = list(args); a[1] = new; return tuple(a), kwargs

    def _qkv_a_post(mod, args, out):
        if _FT["cls"] != "kv" or _FT["pos"] is None:
            return None
        import torch
        y = out[0] if isinstance(out, tuple) else out
        pos = _FT["pos"]
        if pos.shape[0] != y.shape[0]:
            return None
        sel = pos >= 1024
        if not bool(sel.any()):
            return None
        kv = y[:, 1536:2048].float()
        n = _fnoise(kv.shape, y.device, 7919 * getattr(mod, "_hf_lid", 0) + int(pos[0]))
        kv = torch.where(sel[:, None], kv + _FT["s"] * kv.std() * n, kv)
        y2 = y.clone(); y2[:, 1536:2048] = kv.to(y.dtype); _fhit("kv", int(sel.sum()))
        return (y2,) + tuple(out[1:]) if isinstance(out, tuple) else y2

    def _oproj_post(mod, args, out):
        if _FT["cls"] != "num":
            return None
        import torch
        y = out[0] if isinstance(out, tuple) else out
        if y.dtype != torch.bfloat16:
            return None
        m = max(0, min(7, int(_FT["s"])))
        mask = (~((1 << (7 - m)) - 1)) & 0xFFFF
        mask = mask - 0x10000 if mask >= 0x8000 else mask
        y2 = (y.contiguous().view(torch.int16) & mask).view(torch.bfloat16); _fhit("num", y.shape[0])
        return (y2,) + tuple(out[1:]) if isinstance(out, tuple) else y2

    def _fault_install(model):
        n = 0
        for name, mod in model.named_modules():
            if type(mod).__name__ == "Glm5NextMLAAttention" and ".mtp" not in name and "mtp." not in name:
                m = _layer_re.search(name + "."); lid = int(m.group(1)) if m else -1
                mod.register_forward_pre_hook(_mla_pre, with_kwargs=True)
                if hasattr(mod, "fused_qkv_a_proj"):
                    mod.fused_qkv_a_proj._hf_lid = lid; mod.fused_qkv_a_proj.register_forward_hook(_qkv_a_post)
                mod.o_proj.register_forward_hook(_oproj_post); n += 1
        _log(f"fault hooks installed on {n} MLA attention modules")
'''
rep('''    def _log(msg):
        print(f"[hf-drt] {msg}", flush=True)
''', '''    def _log(msg):
        print(f"[hf-drt] {msg}", flush=True)
''' + G)
# MoE sites: scale / drop at the routed weights, router noise at the router logits; poll once per step (layer 3)
rep('''                return _moe_split(L, x, topk_weights, topk_ids)
''', '''                c = _FT["cls"]
                if c == "scale":
                    topk_weights = topk_weights * (1.0 + _FT["s"]); _fhit("scale")
                elif c == "drop" and L in _drop_layers(int(_FT["s"])):
                    import torch
                    w = topk_weights.clone(); w.scatter_(1, w.argmax(1, keepdim=True), 0.0); topk_weights = w; _fhit("drop", w.shape[0])
                return _moe_split(L, x, topk_weights, topk_ids)
''')
rep('''                _tl.layer = int(m.group(1)) if m else None
                _tl.mb = None
''', '''                _tl.layer = int(m.group(1)) if m else None
                _tl.mb = None
                if _tl.layer == _FIRST:
                    _fault_poll(); _FT["steps"] += 1
                if _FT["cls"] == "router" and _tl.layer is not None and router_logits is not None and router_logits.numel():
                    rl = router_logits.float()
                    router_logits = (rl + _FT["s"] * rl.std() * _fnoise(rl.shape, rl.device, 1000003 * _tl.layer + _FT["steps"])).to(router_logits.dtype)
                    _fhit("router")
''')
rep('''                _free_iq2(model)
                _bufs(dev)
''', '''                _free_iq2(model)
                _bufs(dev)
                _fault_install(model)
''')
# capture: long requests keep their second half
rep('''        if allr.shape[0] >= 2047:
            _cap["n"] += 1
            np.save(os.path.join(_CAP, f"logits_{os.getpid()}_{_cap['n']:05d}.npy"), allr[1024:2047].numpy())''',
'''        if allr.shape[0] >= 2047:
            _cap["n"] += 1
            nr = int(allr.shape[0]); lo, hi = (1024, 2047) if nr < 4096 else (nr // 2, nr - 1)
            np.save(os.path.join(_CAP, f"logits_{os.getpid()}_{_cap['n']:05d}.npy"), allr[lo:hi].numpy())''')
rep('''"lane_conn_on_req_us": _ext().mb_lane_info()}''', '''"lane_conn_on_req_us": _ext().mb_lane_info(),
                       "fault": {"cls": _FT["cls"], "s": _FT["s"], "hits": _FT["hits"], "steps": _FT["steps"], "set": _FT["set"]}}''')
s = s.replace('"""\nimport os\n', '"""\n# 2026-11-28 hook_fault = hook_lane + bench/gate/mk_hook_fault.py fault switches (drt_fault.req)\nimport os\n', 1)
open(p, "w").write(s); print("hook_fault written", len(s))
