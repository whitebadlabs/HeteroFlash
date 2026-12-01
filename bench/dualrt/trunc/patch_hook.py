# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# one-off: derive hook_trunc/sitecustomize.py from hook_iq2t's (2026-11-23)
import sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a[:80], s.count(a))
    s = s.replace(a, b)

rep('If HF_CHAIN_HOOK points to another sitecustomize.py',
'''2026-11-23 hook_trunc (truncated-expert fallback): the tier kernel is unchanged, but class-3 picks ("iq2" field of drt_drop.req
  = TR) are computed from TRUNCATED copies of the expert (hf_trunc.cuh): top-N neurons (N 256 | 512) with the served Q4_K
  gate/up rows, LS-refit down (Q4_K) + bias, built offline on the workstation (trunc_build.py), files HF_SPLIT_TRUNC_DIR
  (/trunc/L{L}_N{N}.bin + .json). Gate/up rows of experts resident in the GPU Q4_K pool are read from the pool (only down +
  bias are loaded); other experts get a copy of their N gate/up rows. drt_tier.req commands (";"-separated):
    "trunc N all [layers]" | "trunc N hot R0 R1 [layers]" | "trunc csv PATH" (layer,expert,n)   load (replaces any load)
    "trunc free"
    "tcov all" | "tcov hot R0 R1" | "tcov csv PATH" | "tcov none"   which loaded copies the tier may use (iq2_use)
    "res N"                                                         RES mask = hot top-N (cov N 0 is accepted as the same)
    "q4kB 0|1" frees the trunc load first (its pool row pointers would dangle). IQ2 commands are refused in this hook.
If HF_CHAIN_HOOK points to another sitecustomize.py''')
rep('name="hf_drt_iq2t"', 'name="hf_drt_trunc"')
rep('''            if _S.get("iq2") is None:''', '''            if _S.get("tr") is None:
                z64 = torch.zeros(1, dtype=torch.int64, device=device); z32 = torch.zeros(_TNMAX, dtype=torch.int32, device=device)
                zf = torch.zeros(_H, dtype=torch.float32, device=device)
                _S["tr"] = {"dummy": (z64, z32, zf), "slot": None,
                            "tp": torch.tensor([z64.data_ptr()] * 3 + [z32.data_ptr()] * 2 + [zf.data_ptr()], dtype=torch.int64, device=device)}
            if _S.get("iq2") is None:''')
rep('''    _T_REQ = os.environ.get("HF_SPLIT_TIER_REQ", "/out/drt_tier.req")''', '''    # ------------------------------------------------------------------ 2026-11-23 truncated-expert copies
    _TDIR = os.environ.get("HF_SPLIT_TRUNC_DIR", "/trunc")
    _TNMAX = 512

    def _trec(n):
        rb = (_H // 256) * 144
        gu = n * rb; dn = _H * (n // 256) * 144
        return gu, dn, 2 * gu + dn + _H * 4

    def _tmeta(L, n):
        c = _S.setdefault("tmeta", {})
        if (L, n) not in c:
            m = json.load(open(f"{_TDIR}/L{L:02d}_N{n}.json"))
            c[(L, n)] = {"ok": m["ok"], "sel": m["sel"]}
        return c[(L, n)]

    def _free_trunc():
        import gc
        import torch
        TR = _S["tr"]
        torch.cuda.synchronize()
        _S["buf"]["iq2_use"].fill_(-1)
        z64, z32, zf = TR["dummy"]
        TR["tp"].copy_(torch.tensor([z64.data_ptr()] * 3 + [z32.data_ptr()] * 2 + [zf.data_ptr()], dtype=torch.int64))
        torch.cuda.synchronize()
        n = 0
        for t in TR.pop("bufs", ()):
            st = t.untyped_storage(); n += st.size(); st.resize_(0)
        TR["slot"] = None; _S["tr_spec"] = None; _S["tcov"] = None
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        return n

    def _trunc_sel(v):
        """v: tokens after "trunc" -> {L: [(e, n)]}"""
        import csv
        if v[0] == "csv":
            out = {}
            for r in csv.DictReader(open(v[1])):
                out.setdefault(int(r["layer"]), []).append((int(r["expert"]), int(r.get("n") or 256)))
            return out
        n = int(v[0]); mode = v[1]
        if mode == "all":
            Ls = _layers(v[2] if len(v) > 2 else "all"); return {L: [(e, n) for e in range(_NE)] for L in Ls}
        if mode == "hot":
            r0, r1 = int(v[2]), int(v[3]); Ls = _layers(v[4] if len(v) > 4 else "all")
            return {L: [(e, n) for e in _order(L)[r0:r1]] for L in Ls}
        raise ValueError(f"bad trunc selection {v!r}")

    def _load_trunc(device, sel, spec):
        import time
        import torch
        _free_trunc()
        P = _S["pool"]; so = P["slot_of"].to("cpu"); ptr = P["ptrs"].to("cpu").tolist()
        recs = _S.setdefault("recs", _read_idx()) if _NRES > 0 else None
        mat = _I * ((_H // 256) * 144)                     # bytes of one Q4_K gate (or up) expert matrix
        items, nbad = [], 0
        for L in sorted(sel):
            li = L - _FIRST
            for e, n in sel[L]:
                if not _tmeta(L, n)["ok"][e]:
                    nbad += 1; continue
                items.append((L, e, n, int(so[li, e])))
        S = len(items)
        if S == 0:
            return 0, 0.0, nbad, 0
        ncopy = sum(2 * _trec(n)[0] for (L, e, n, sl) in items if sl < 0)
        nd = sum(_trec(n)[1] for (L, e, n, sl) in items)
        _guard((ncopy + nd + S * _H * 4 + S * _TNMAX * 4) / 1e9, "trunc")
        t0 = time.time()
        GU = torch.empty(max(ncopy, 1), dtype=torch.uint8, device=device)
        DB = torch.empty(nd, dtype=torch.uint8, device=device)
        TB = torch.empty(S * _H, dtype=torch.float32, device=device)
        tg = torch.zeros(S, dtype=torch.int64); tu = torch.zeros(S, dtype=torch.int64); td = torch.zeros(S, dtype=torch.int64)
        ridx = torch.zeros(S * _TNMAX, dtype=torch.int32); tn = torch.zeros(S, dtype=torch.int32)
        pin = torch.empty(_trec(_TNMAX)[2], dtype=torch.uint8).pin_memory(); pnp = pin.numpy()
        slot = torch.full((_LAST - _FIRST + 1, _NE), -1, dtype=torch.int32)
        fds = {}; go = do = 0; nres = 0
        for s_, (L, e, n, sl) in enumerate(items):
            gu, dn, R = _trec(n)
            fn = f"{_TDIR}/L{L:02d}_N{n}.bin"
            fd = fds.get(fn)
            if fd is None:
                fd = fds[fn] = os.open(fn, os.O_RDONLY)
            base = e * R
            if sl < 0:
                k = os.preadv(fd, [memoryview(pnp)[:R]], base); assert k == R
                GU[go:go + 2 * gu].copy_(pin[:2 * gu])
                tg[s_] = GU.data_ptr() + go; tu[s_] = GU.data_ptr() + go + gu; go += 2 * gu
                ridx[s_ * _TNMAX:s_ * _TNMAX + n] = torch.arange(n, dtype=torch.int32)
                a = 2 * gu
            else:
                k = os.preadv(fd, [memoryview(pnp)[:R - 2 * gu]], base + 2 * gu); assert k == R - 2 * gu
                part, idx = (0, sl) if sl < ptr[6] else (1, sl - ptr[6])
                tg[s_] = ptr[3 * part] + idx * mat; tu[s_] = ptr[3 * part + 1] + idx * mat
                ridx[s_ * _TNMAX:s_ * _TNMAX + n] = torch.tensor(_tmeta(L, n)["sel"][e], dtype=torch.int32)
                a = 0; nres += 1
            DB[do:do + dn].copy_(pin[a:a + dn]); td[s_] = DB.data_ptr() + do; do += dn
            TB[s_ * _H:(s_ + 1) * _H].copy_(pin[a + dn:a + dn + _H * 4].view(torch.float32))
            tn[s_] = n; slot[L - _FIRST, e] = s_
            try:
                os.posix_fadvise(fd, base, R, os.POSIX_FADV_DONTNEED)
            except Exception:  # noqa: BLE001
                pass
        for fd in fds.values():
            os.close(fd)
        dv = [t.to(device) for t in (tg, tu, td, ridx, tn)]
        torch.cuda.synchronize()
        TR = _S["tr"]
        TR["bufs"] = (GU, DB, TB, *dv); TR["slot"] = slot
        TR["tp"].copy_(torch.tensor([dv[0].data_ptr(), dv[1].data_ptr(), dv[2].data_ptr(), dv[3].data_ptr(), dv[4].data_ptr(), TB.data_ptr()], dtype=torch.int64))
        torch.cuda.synchronize()
        gb = (GU.numel() + DB.numel() + TB.numel() * 4) / 1e9
        _S["tr_spec"] = {"spec": spec, "slots": S, "pool_rows": nres, "copies": S - nres, "gb": round(gb, 2), "not_ok": nbad}
        _log(f"trunc load [{spec}]: {S} experts ({nres} with pool gate/up rows, {S - nres} copies), {nbad} without a fit, {gb:.1f} GB in {time.time() - t0:.0f} s")
        return S, gb, nbad, nres

    def _apply_tcov(v):
        import csv
        import torch
        nl = _LAST - _FIRST + 1
        slot = _S["tr"].get("slot")
        use = torch.full((nl, _NE), -1, dtype=torch.int32)
        if v[0] != "none":
            assert slot is not None, "no trunc load"
            want = None
            if v[0] == "csv":
                want = {(int(r["layer"]), int(r["expert"])) for r in csv.DictReader(open(v[1]))}
            for L in range(_FIRST, _LAST + 1):
                li = L - _FIRST
                o = _order(L); rk = {e: i for i, e in enumerate(o)}
                for e in range(_NE):
                    sl = int(slot[li, e])
                    if sl < 0:
                        continue
                    if v[0] == "all" or (v[0] == "hot" and int(v[1]) <= rk[e] < int(v[2])) or (want is not None and (L, e) in want):
                        use[li, e] = sl
        torch.cuda.synchronize(); _S["buf"]["iq2_use"].copy_(use); torch.cuda.synchronize()
        _S["tcov"] = " ".join(v)
        return int((use >= 0).sum())

    def _apply_res(N):
        import torch
        nl = _LAST - _FIRST + 1
        resm = torch.zeros(nl, _NE, dtype=torch.int32)
        for L in range(_FIRST, _LAST + 1):
            resm[L - _FIRST, _order(L)[:N]] = 1
        torch.cuda.synchronize(); _S["buf"]["resm"].copy_(resm); torch.cuda.synchronize()
        _S["cov"] = ("res", N)

    _T_REQ = os.environ.get("HF_SPLIT_TIER_REQ", "/out/drt_tier.req")''')
rep('''                if v[0] == "q4kB":
                    if int(v[1]) == 0:''', '''                if v[0] == "trunc" and v[1] == "free":
                    msgs.append(f"trunc freed {_free_trunc() / 1e9:.1f} GB")
                elif v[0] == "trunc":
                    S_, gb, nbad, nres = _load_trunc(dev, _trunc_sel(v[1:]), " ".join(v[1:]))
                    msgs.append(f"trunc loaded {S_} experts ({nres} pool rows) {gb:.1f} GB, {nbad} without fit")
                elif v[0] == "tcov":
                    msgs.append(f"tcov {' '.join(v[1:])}: {_apply_tcov(v[1:])} trunc experts in use")
                elif v[0] == "res" or (v[0] == "cov" and int(v[2]) == 0):
                    _apply_res(int(v[1])); msgs.append(f"res mask = hot top-{v[1]}")
                elif v[0] in ("iq2", "iq2csv", "covcsv", "cov"):
                    raise ValueError(f"IQ2 command {cmd!r} not supported in hook_trunc")
                elif v[0] == "q4kB":
                    if _S["tr"].get("slot") is not None:
                        msgs.append(f"trunc freed first {_free_trunc() / 1e9:.1f} GB")
                    if int(v[1]) == 0:''')
rep('''            ext.iq2_moe(xb, b["ilist"], b["icount"], b["iw"], Q["ptrs"], b["hbuf2"], y)''',
    '''            ext.trunc_moe(xb, b["ilist"], b["icount"], b["iw"], _S["tr"]["tp"], b["hbuf2"], y)''')
rep('''"cov": _S.get("cov"), "mean_path"''', '''"cov": _S.get("cov"), "trunc": _S.get("tr_spec"), "tcov": _S.get("tcov"), "mean_path"''')
rep('''"stats_fields": "calls U gpu_q4k R forced_res iq2_experts mean_picks cpu_experts"''', '''"stats_fields": "calls U gpu_q4k R forced_res trunc_experts mean_picks cpu_experts"''')
open(p, "w").write(s)
print("patched")
