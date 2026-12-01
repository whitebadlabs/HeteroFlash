# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""HeteroFlash Bet 1 dual-memory runtime hook (2026-11-17), stage M1: routed experts split by expert, both memories at once.

Replaces ops/route3/remote_hook (config B) for the MoE layers 3-44:
  * The workstation CPU still holds every routed expert as Q4_K + imatrix (expert_server_gguf, same GGUF rows).
  * The Spark GPU frees its unused IQ2_XXS copies of layers 3-44 after loading and instead keeps a resident hot set of
    the SAME Q4_K bytes (read from the Spark's copy of the GGUF), so a route computed on either side uses identical
    weights (config-B quality by construction; only activation rounding differs: fp32 on the GPU, q8_K on the CPU).
  * Per layer and step, an in-graph assign kernel takes the window's expert union U, sends every non-resident expert
    and a balancing remainder to the CPU, and keeps cap = round(A*U + B) resident experts on the GPU (per-step
    rebalancing). The GPU computes its experts while the CPU computes the rest; the CPU partial (fp32 by default) is
    added after the shared expert, as in config B. Everything stays inside the CUDA graph (mailbox, no Python breaks).
  * Windows larger than HF_SPLIT_MAXT tokens (prefill chunks) send every route to the CPU (config B behaviour).
  * The MTP layer (45) is unchanged (GPU IQ2 experts, as in config B).

Env:
  HF_REMOTE_ADDR ip:port   workstation expert_server_gguf          HF_REMOTE_FLAGS  wire flags (3 = busy-poll + heartbeat)
  HF_SPLIT_MODE 0|1|2      0 every route to the CPU (config B on this mailbox), 1 balanced, 2 every resident expert on GPU
  HF_SPLIT_A / HF_SPLIT_B  balance rule (cap = round(A*U + B))     HF_SPLIT_MAXT    largest window that is split (16)
  HF_SPLIT_F32 0|1         bf16 (default, project decision 2026-11-17: optimise tok/s) or fp32 partial-sum reply
  HF_SPLIT_HOT json        {layer: [experts, hottest first]}       HF_SPLIT_NRES    resident experts per layer
  HF_SPLIT_GGUF / HF_SPLIT_IDX  Q4_K GGUF + expert index (runtime/gguf_expert_index.py format)
  HF_SPLIT_COUNT path      count decode-window routes per layer (hot-set calibration), dumped every 2000 MoE calls
  HF_SPLIT_STATS path      assign + exchange counters, dumped every 2000 MoE calls
2026-11-17 speed-quality frontier (all switchable at run time on one boot, CUDA graphs stay valid):
  HF_SPLIT_DROP 0|1        compile the expert-drop kernel into layers 3-44 (no-op until set): per-layer kmax, tau, renorm
                           (req file drt_drop.req: "K TAU RENORM" or "json {layer: K, ...} TAU RENORM")
  HF_SPLIT_FRSPEC ids.json FR-Spec draft head: the drafter's argmax over these lm_head rows only (GPU, no exchange);
                           gates[2] switches it (req drt_gates.req "LMH KDA FRS")
  HF_SPLIT_ALT_LAYERS l,.. decode windows of these layers use the workstation's alt (lower-bit) expert table
                           (server env HF_ALT_*); req file drt_alt.req: "l1,l2,..." or "none"
2026-11-18 union-aware drop: drt_drop.req "K TAU RENORM [UNION]"; UNION 1 keeps tail picks whose expert is in the
  window union of core picks (decode windows), so the experts read stay those of plain top-K.
2026-11-18 expert deferral study (decode-size windows T <= HF_SPLIT_MAXT only; prefill chunks unchanged):
  HF_SPLIT_DEFER 0|1       compile a second, gated wait per layer: layer L's workstation partial is added after layer
                           L+1's MoE instead of L's (defer depth 1, the GPU no longer blocks at L). Per-layer mask at run time,
                           req file drt_defer.req: "none" | "all" | "l1,l2,..." [LATE 0|1]; layer 44 is never deferred.
  HF_SPLIT_LATE 0|1        with HF_SPLIT_DROP: experts removed by the drop kernel (e.g. expert 8 under k7) are sent to the
                           workstation in a second slot and added one layer late ("add expert 8 late" vs "drop expert 8");
                           switched by the LATE field of drt_defer.req (layers 3-43; layer 44 drops them).
  GPU wait timers (always on): per layer, blocked ns in the wait kernel and GPU work between pack and wait, in the stats dump.
2026-11-20 hook_iq2t (2-bit fallback tier): decode windows run one tier kernel (hf_iq2t.cuh) instead of drop + assign:
  weak picks (rank >= K) in the core union stay exact (union rule); with depth D, picks of rank < K + D are kept exact when the
  expert is resident Q4_K (RES, forced onto the GPU list, never counted in the cap) or computed from IQ2_XXS copies on the GPU
  (IQ2); all other weak picks get the mean-output stand-in. drt_drop.req "K TAU RENORM UNION SUB [D RES IQ2]" (json form too).
  The Q4_K pool is held in two parts: hot ranks [0, N1) and [N1, NRES) (HF_IQ2T_N1, default NRES), so part 2 can be freed for
  IQ2 copies on the same boot. drt_tier.req, commands separated by ";" (result in drt_tier.done):
    "q4kB 0|1"             free / load Q4_K part 2 (hot ranks N1..NRES-1)
    "iq2 R0 W [layers]"    (re)load IQ2_XXS copies (checkpoint bytes, /m) of hot ranks [R0, R0 + W) in layers ("all", "25-41", "3,5")
    "iq2 free"
    "cov N W [layers]"     resident mask = hot ranks < N (RES rule; equals the pool when N = loaded Q4_K ranks), IQ2 used for hot
                           ranks [N, N + W) in layers (must be loaded)
  Memory guard: every load needs its size + HF_IQ2T_MARGIN (6) GB of cuda free memory.
2026-11-23 hook_trunc (truncated-expert fallback): the tier kernel is unchanged, but class-3 picks ("iq2" field of drt_drop.req
  = TR) are computed from TRUNCATED copies of the expert (hf_trunc.cuh): top-N neurons (N 256 | 512) with the served Q4_K
  gate/up rows, LS-refit down (Q4_K) + bias, built offline on the workstation (trunc_build.py), files HF_SPLIT_TRUNC_DIR
  (/trunc/L{L}_N{N}.bin + .json). Gate/up rows of experts resident in the GPU Q4_K pool are read from the pool (only down +
  bias are loaded); other experts get a copy of their N gate/up rows. drt_tier.req commands (";"-separated):
    "trunc N all [layers]" | "trunc N hot R0 R1 [layers]" | "trunc csv PATH" (layer,expert,n)   load (replaces any load)
    "trunc free"
    "tcov all" | "tcov hot R0 R1" | "tcov csv PATH" | "tcov none"   which loaded copies the tier may use (iq2_use)
    "res N"                                                         RES mask = hot top-N (cov N 0 is accepted as the same)
    "q4kB 0|1" frees the trunc load first (its pool row pointers would dangle). IQ2 commands are refused in this hook.
If HF_CHAIN_HOOK points to another sitecustomize.py (e.g. the logits-capture trace hook), it is executed first.
"""
import os

if os.environ.get("HF_CHAIN_HOOK") and os.path.exists(os.environ["HF_CHAIN_HOOK"]):
    _src = open(os.environ["HF_CHAIN_HOOK"]).read()
    exec(compile(_src, os.environ["HF_CHAIN_HOOK"], "exec"), {"__name__": "hf_chained_hook", "__file__": os.environ["HF_CHAIN_HOOK"]})

import builtins as _bi
if os.environ.get("HF_SPLIT", "0") == "1" and not getattr(_bi, "_hf_drt_loaded", False):
    _bi._hf_drt_loaded = True      # guard: some launch paths execute sitecustomize twice in one process
    import builtins
    import json
    import re
    import struct
    import threading

    _host, _port = os.environ["HF_REMOTE_ADDR"].rsplit(":", 1)
    _FIRST, _LAST = 3, 44
    _H, _I, _NE = 4096, 2048, 288
    _NSUB, _MAXT = 8, 16
    _RGMAXT = 5   # 2026-11-25 hook_mtp4: rgemv sites (kvb, eh, nvg) take windows up to 5 tokens (MTP-4 verify)
    _MODE = int(os.environ.get("HF_SPLIT_MODE", "1"))
    _A = float(os.environ.get("HF_SPLIT_A", "0.5"))
    _B = float(os.environ.get("HF_SPLIT_B", "-1.0"))
    _SPLIT_MAXT = int(os.environ.get("HF_SPLIT_MAXT", "16"))
    _F32 = os.environ.get("HF_SPLIT_F32", "0") == "1"   # project decision 11-17: bf16 partial exchange is the default (faster); fp32 is the option
    _FLAGS = int(os.environ.get("HF_REMOTE_FLAGS", "3")) | (4 if _F32 else 0)
    _NRES = int(os.environ.get("HF_SPLIT_NRES", "0"))
    _HOT = os.environ.get("HF_SPLIT_HOT", "")
    _GGUF = os.environ.get("HF_SPLIT_GGUF", "/gguf/GLM-5.3-Flash-Q8attn-G0_q4kimexp.gguf")
    _IDX = os.environ.get("HF_SPLIT_IDX", "/drt/q4k_experts.idx")
    _COUNT = os.environ.get("HF_SPLIT_COUNT", "")
    _STATS = os.environ.get("HF_SPLIT_STATS", "")
    _LMH_VG = int(os.environ.get("HF_SPLIT_LMHEAD_VG", "0"))   # >0: lm_head rows [0, VG) on the GPU, the rest on the CPU (lid 0)
    _CKPT = os.environ.get("HF_SPLIT_CKPT", "/m")
    _KDA_HC = int(os.environ.get("HF_SPLIT_KDA_HC", "0"))   # >0: q/k/v rows of the last HC heads of every KDA layer on the CPU
    _DROP = os.environ.get("HF_SPLIT_DROP", "0") == "1"
    _FRS = os.environ.get("HF_SPLIT_FRSPEC", "")
    _DEFER = os.environ.get("HF_SPLIT_DEFER", "0") == "1"
    _LATE = False   # hook_iq2t: the late-expert slot is not supported (tier kernel replaces drop + assign on decode windows)
    _N1 = int(os.environ.get("HF_SPLIT_IQ2T_N1", os.environ.get("HF_IQ2T_N1", os.environ.get("HF_SPLIT_NRES", "0"))))   # HF_SPLIT_* only reach the container
    _MARGIN = float(os.environ.get("HF_IQ2T_MARGIN", "6"))
    _MAXGI = 32
    _tl = threading.local()
    _layer_re = re.compile(r"layers\.(\d+)\.")
    _S = {"ext": None, "buf": None, "pool": None, "calls": 0, "done": False, "pw_done": False, "fm_done": False}

    def _log(msg):
        print(f"[hf-drt] {msg}", flush=True)

    _ext_lock = threading.Lock()

    def _ext():
        if _S["ext"] is not None:
            return _S["ext"]
        with _ext_lock:
            if _S["ext"] is None:
                from torch.utils.cpp_extension import load
                src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_drt.cu")
                ext = load(name="hf_drt_adapt", sources=[src], extra_include_paths=[os.path.dirname(src)], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
                ext.mb_init((_LAST - _FIRST + 1) * _NSUB, _host, int(_port), _FLAGS)
                if os.environ.get("HF_SPLIT_ALT_LAYERS"):
                    m, Ls = _alt_mask(os.environ["HF_SPLIT_ALT_LAYERS"]); ext.mb_set_alt(m); _log(f"alt expert table on layers {Ls} at start")
                _S["ext"] = ext
                _log(f"mailbox up: mode={_MODE} A={_A} B={_B} maxT={_SPLIT_MAXT} f32={_F32} flags={_FLAGS}")
        return _S["ext"]

    def _bufs(device):
        if _S["buf"] is None:
            import torch
            nl = _LAST - _FIRST + 1
            b = {
                "remote": torch.ones(_NE, dtype=torch.bool, device=device),
                "remote_all": torch.ones(_NE, dtype=torch.bool, device=device),
                "glist": torch.zeros(64, dtype=torch.int32, device=device),
                "gcount": torch.zeros(1, dtype=torch.int32, device=device),
                "gw": torch.zeros(64 * _MAXT, dtype=torch.float32, device=device),
                "hbuf": torch.zeros(64 * 4 * _I, dtype=torch.float32, device=device),
                "y": torch.zeros(_MAXT * _H, dtype=torch.float32, device=device),
                "stats": torch.zeros(nl, 8, dtype=torch.int64, device=device),
                "tp": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),   # tau rn union D res iq2
                "ilist": torch.zeros(_MAXGI, dtype=torch.int32, device=device),
                "icount": torch.zeros(1, dtype=torch.int32, device=device),
                "iw": torch.zeros(_MAXGI * _MAXT, dtype=torch.float32, device=device),
                "hbuf2": torch.zeros(_MAXGI * 4 * _I, dtype=torch.float32, device=device),
                "resm": torch.zeros(nl, _NE, dtype=torch.int32, device=device),
                "iq2_use": torch.full((nl, _NE), -1, dtype=torch.int32, device=device),
                "ab": torch.tensor([_A, _B], dtype=torch.float32, device=device),
                # run-time switches read by the kernels (CUDA graphs stay valid): [lm_head split on, KDA split on]
                "gates": torch.tensor([int(os.environ.get("HF_SPLIT_LMH_ON", "1")), int(os.environ.get("HF_SPLIT_KDA_ON", "1")),
                                       int(os.environ.get("HF_SPLIT_FRS_ON", "1" if _FRS else "0"))], dtype=torch.int32, device=device),
                "drop_k": torch.full((nl,), int(os.environ.get("HF_SPLIT_DROP_K", "8")), dtype=torch.int32, device=device),
                "drop_tr": torch.tensor([float(os.environ.get("HF_SPLIT_DROP_TAU", "0")), float(os.environ.get("HF_SPLIT_DROP_RENORM", "0")),
                                        float(os.environ.get("HF_SPLIT_DROP_UNION", "0"))],
                                        dtype=torch.float32, device=device),
                "sub": torch.tensor([float(os.environ.get("HF_SPLIT_DROP_SUB", "0"))], dtype=torch.float32, device=device),
                "counts": torch.zeros(nl, _NE, dtype=torch.int64, device=device),
                "defer": torch.zeros(nl, dtype=torch.int32, device=device),     # 1: layer's partial added at layer + 1
                "late": torch.zeros(1, dtype=torch.int32, device=device),       # 1: dropped experts sent + added late
                # 2026-11-24 hook_gpuopt run-time switches (req drt_opt.req "v0 v1 ..."): [0] tier phase 3 0 serial / 1 parallel / 2 verify
                "opt": torch.tensor(([int(v) for v in os.environ.get("HF_SPLIT_OPT", "0").replace(",", " ").split()] + [0] * 8)[:8], dtype=torch.int32, device=device),
                "ostat": torch.zeros(8, dtype=torch.int64, device=device),     # [tier verify windows, tier mismatched windows]
            }
            if _S["pool"] is None:   # resident pool not loaded yet: dummy bases, every slot -1 (all routes to the CPU)
                dummy = torch.zeros(64, dtype=torch.uint8, device=device)
                _S["pool"] = {"dummy": dummy, "ptrs": torch.tensor([dummy.data_ptr()] * 6 + [0], dtype=torch.int64, device=device),
                              "slot_of": torch.full((nl, _NE), -1, dtype=torch.int32, device=device)}
            if _S.get("tr") is None:
                z64 = torch.zeros(1, dtype=torch.int64, device=device); z32 = torch.zeros(_TNMAX, dtype=torch.int32, device=device)
                zf = torch.zeros(_H, dtype=torch.float32, device=device)
                _S["tr"] = {"dummy": (z64, z32, zf), "slot": None,
                            "tp": torch.tensor([z64.data_ptr()] * 3 + [z32.data_ptr()] * 2 + [zf.data_ptr()], dtype=torch.int64, device=device)}
            if _S.get("iq2") is None:
                _S["iq2"] = {"ptrs": torch.tensor([_S["pool"]["dummy"].data_ptr()] * 3, dtype=torch.int64, device=device), "slot": None}
            _S["buf"] = b
            _S["none"] = torch.zeros(0, dtype=torch.int32, device=device)
            if _COUNT or _STATS:
                threading.Thread(target=_dump_loop, daemon=True).start()
        return _S["buf"]

    # ------------------------------------------------------------------ resident Q4_K hot set
    def _read_idx():
        recs = {}
        raw = open(_IDX, "rb").read()
        for i in range(len(raw) // 48):
            L, p, ty, rows, cols, ne, rb, off, nb = struct.unpack("<6i3Q", raw[i * 48:(i + 1) * 48])
            recs[(L, p)] = (ty, rows, cols, ne, rb, off)
        return recs

    def _order(L):
        if "hot" not in _S:
            _S["hot"] = {int(k): v for k, v in json.load(open(_HOT)).items()} if _HOT else {}
        h = list(_S["hot"].get(L, []))
        hs = set(h)
        return h + [e for e in range(_NE) if e not in hs]

    def _guard(need_gb, what):
        import torch
        free, _ = torch.cuda.mem_get_info()
        if free / 1e9 < need_gb + _MARGIN:   # unified memory: never load into swap (EXL3 x1 incident)
            raise MemoryError(f"{what}: need {need_gb:.1f} GB + {_MARGIN} GB margin, cuda free {free / 1e9:.1f} GB")

    def _load_q4k_part(device, part):
        """part 0: hot ranks [0, N1), part 1: [N1, NRES). Slots: part 0 li * N1 + j; part 1 S0 + li * (NRES - N1) + (j - N1)."""
        import time
        import torch
        nl = _LAST - _FIRST + 1
        n1 = min(_N1, _NRES)
        r0, r1 = (0, n1) if part == 0 else (n1, _NRES)
        per = r1 - r0
        P = _S["pool"]
        if per <= 0:
            return
        recs = _S.setdefault("recs", _read_idx())
        gate_rb, down_rb = recs[(_FIRST, 0)][4], recs[(_FIRST, 2)][4]
        ns = nl * per
        _guard(ns * (2 * _I * gate_rb + _H * down_rb) / 1e9, f"Q4_K part {part}")
        G = torch.empty((ns, _I * gate_rb), dtype=torch.uint8, device=device)
        U = torch.empty((ns, _I * gate_rb), dtype=torch.uint8, device=device)
        D = torch.empty((ns, _H * down_rb), dtype=torch.uint8, device=device)
        t0 = time.time()
        fd = os.open(_GGUF, os.O_RDONLY)
        pin = torch.empty(_I * gate_rb, dtype=torch.uint8).pin_memory()
        S0 = nl * n1
        slot_new = {}
        for L in range(_FIRST, _LAST + 1):
            li = L - _FIRST
            sel = _order(L)[r0:r1]
            for p, dst in ((0, G), (1, U), (2, D)):
                ty, rows, cols, ne, rb, off = recs[(L, p)]
                assert ty == 12, f"layer {L} proj {p} is ggml type {ty}, not Q4_K"
                pb = rows * rb
                for j, e in enumerate(sel):
                    o = off + e * pb
                    n = os.preadv(fd, [memoryview(pin.numpy())[:pb]], o)
                    assert n == pb
                    dst[li * per + j].copy_(pin[:pb], non_blocking=False)
                    try:
                        os.posix_fadvise(fd, o, pb, os.POSIX_FADV_DONTNEED)
                    except Exception:  # noqa: BLE001
                        pass
            for j, e in enumerate(sel):
                slot_new[(li, e)] = (0 if part == 0 else S0) + li * per + j
        os.close(fd)
        torch.cuda.synchronize()
        P[f"part{part}"] = (G, U, D)
        so = P["slot_of"].to("cpu")
        for (li, e), sl in slot_new.items():
            so[li, e] = sl
        ptr = P["ptrs"].to("cpu")
        ptr[3 * part:3 * part + 3] = torch.tensor([G.data_ptr(), U.data_ptr(), D.data_ptr()], dtype=torch.int64)
        ptr[6] = S0
        P["ptrs"].copy_(ptr)
        torch.cuda.synchronize()
        P["slot_of"].copy_(so)
        torch.cuda.synchronize()
        P["nres"] = _NRES if ("part1" in P or n1 >= _NRES) else n1
        _log(f"resident Q4_K part {part}: hot ranks {r0}-{r1 - 1}, {ns} experts, {(G.numel() + U.numel() + D.numel()) / 1e9:.1f} GB in {time.time() - t0:.0f} s")

    def _free_q4k_part1():
        import gc
        import torch
        P = _S["pool"]
        if "part1" not in P:
            return 0
        torch.cuda.synchronize()
        so = P["slot_of"].to("cpu")
        so[so >= int(P["ptrs"][6].item())] = -1          # every part-2 route goes to the workstation from now on
        P["slot_of"].copy_(so)
        ptr = P["ptrs"].to("cpu"); ptr[3:6] = P["dummy"].data_ptr(); P["ptrs"].copy_(ptr)
        torch.cuda.synchronize()
        n = 0
        for t in P.pop("part1"):
            st = t.untyped_storage(); n += st.size(); st.resize_(0)
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        P["nres"] = min(_N1, _NRES)
        return n

    def _load_pool(device):
        if _MODE == 0 or _NRES <= 0:
            _log("no resident experts (mode 0 or NRES 0)")
            return
        _load_q4k_part(device, 0)
        _load_q4k_part(device, 1)

    # ------------------------------------------------------------------ IQ2_XXS copies (checkpoint bytes)
    def _st_index():
        if "st" in _S:
            return _S["st"]
        wm = json.load(open(f"{_CKPT}/model.safetensors.index.json"))["weight_map"]
        hdr = {}
        out = {}
        for name, fn in wm.items():
            if ".mlp.experts." not in name or not name.endswith("_proj.weight"):
                continue
            if fn not in hdr:
                with open(f"{_CKPT}/{fn}", "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    hdr[fn] = (8 + n, json.loads(f.read(n)))
            base, h = hdr[fn]
            m = re.search(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj", name)
            L, e, p = int(m.group(1)), int(m.group(2)), {"gate": 0, "up": 1, "down": 2}[m.group(3)]
            info = h[name]
            a, b2 = info["data_offsets"]
            out[(L, e, p)] = (f"{_CKPT}/{fn}", base + a, b2 - a, tuple(info["shape"]))
        _S["st"] = out
        return out

    def _layers(spec):
        spec = (spec or "all").strip()
        if spec == "all":
            return list(range(_FIRST, _LAST + 1))
        Ls = []
        if spec == "none":
            return Ls
        for part in spec.split(","):
            if "-" in part:
                a, b2 = part.split("-"); Ls += list(range(int(a), int(b2) + 1))
            elif part:
                Ls.append(int(part))
        return [L for L in Ls if _FIRST <= L <= _LAST]

    def _free_iq2pool():
        import gc
        import torch
        Q = _S["iq2"]
        torch.cuda.synchronize()
        _S["buf"]["iq2_use"].fill_(-1)
        Q["ptrs"].copy_(torch.tensor([_S["pool"]["dummy"].data_ptr()] * 3, dtype=torch.int64))
        torch.cuda.synchronize()
        n = 0
        for t in Q.pop("bufs", ()):
            st = t.untyped_storage(); n += st.size(); st.resize_(0)
        Q["slot"] = None; Q["spec"] = None
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        return n

    def _load_iq2pool(device, r0, w, layers):
        import time
        import torch
        _free_iq2pool()
        idx = _st_index()
        Ls = _layers(layers)
        sel = _S["sel_override"] if _S.get("sel_override") is not None else {L: _order(L)[r0:r0 + w] for L in Ls}
        Ls = sorted(sel)
        n2 = sum(len(v) for v in sel.values())
        gsz, dsz = _I * (_H // 256) * 66, _H * (_I // 256) * 66
        _guard(n2 * (2 * gsz + dsz) / 1e9, "IQ2 pool")
        t0 = time.time()
        IG = torch.empty((n2, gsz), dtype=torch.uint8, device=device)
        IU = torch.empty((n2, gsz), dtype=torch.uint8, device=device)
        ID = torch.empty((n2, dsz), dtype=torch.uint8, device=device)
        pin = torch.empty(gsz, dtype=torch.uint8).pin_memory()
        slot = torch.full((_LAST - _FIRST + 1, _NE), -1, dtype=torch.int32)
        fds = {}
        s2 = 0
        for L in Ls:
            for e in sel[L]:
                for p, dst, sz in ((0, IG, gsz), (1, IU, gsz), (2, ID, dsz)):
                    fn, off, nb, shp = idx[(L, e, p)]
                    assert nb == sz, (L, e, p, nb, sz, shp)
                    fd = fds.get(fn)
                    if fd is None:
                        fd = fds[fn] = os.open(fn, os.O_RDONLY)
                    n = os.preadv(fd, [memoryview(pin.numpy())[:nb]], off)
                    assert n == nb
                    dst[s2].copy_(pin[:nb], non_blocking=False)
                    try:
                        os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
                    except Exception:  # noqa: BLE001
                        pass
                slot[L - _FIRST, e] = s2
                s2 += 1
        for fd in fds.values():
            os.close(fd)
        torch.cuda.synchronize()
        Q = _S["iq2"]
        Q["bufs"] = (IG, IU, ID); Q["slot"] = slot; Q["spec"] = (r0, w, Ls)
        Q["ptrs"].copy_(torch.tensor([IG.data_ptr(), IU.data_ptr(), ID.data_ptr()], dtype=torch.int64))
        torch.cuda.synchronize()
        gb = (IG.numel() + IU.numel() + ID.numel()) / 1e9
        _log(f"IQ2 pool: hot ranks {r0}-{r0 + w - 1} in {len(Ls)} layers, {n2} experts, {gb:.1f} GB in {time.time() - t0:.0f} s")
        return n2, gb

    def _apply_cov(N, W, layers):
        import torch
        nl = _LAST - _FIRST + 1
        Ls = set(_layers(layers))
        Q = _S["iq2"]
        resm = torch.zeros(nl, _NE, dtype=torch.int32)
        use = torch.full((nl, _NE), -1, dtype=torch.int32)
        for L in range(_FIRST, _LAST + 1):
            o = _order(L)
            li = L - _FIRST
            resm[li, o[:N]] = 1
            if Q.get("slot") is not None and L in Ls and W > 0:
                es = torch.tensor(o[N:N + W], dtype=torch.long)
                use[li, es] = Q["slot"][li, es]
        torch.cuda.synchronize()
        _S["buf"]["resm"].copy_(resm); _S["buf"]["iq2_use"].copy_(use)
        torch.cuda.synchronize()
        _S["cov"] = (N, W, layers or "all")
        return int((use >= 0).sum())

    def _policy(path):
        """per-(layer, expert) policy CSV (layer, expert, tier in iq2 | mean | resident_exact) -> {L: (resident set, iq2 list)}"""
        import csv
        out = {}
        for r in csv.DictReader(open(path)):
            L, e, t = int(r["layer"]), int(r["expert"]), r["tier"].strip()
            d = out.setdefault(L, (set(), []))
            if t == "resident_exact":
                d[0].add(e)
            elif t == "iq2":
                d[1].append(e)
        return out

    def _load_iq2_list(device, sel):
        """IQ2 pool for an explicit {L: [experts]} selection (reuses _load_iq2pool's reader through a fake order)."""
        _S["sel_override"] = sel
        try:
            return _load_iq2pool(device, 0, 288, ",".join(str(L) for L in sorted(sel)) or "none")
        finally:
            _S.pop("sel_override", None)

    def _apply_cov_csv(path):
        import torch
        pol = _policy(path)
        nl = _LAST - _FIRST + 1
        Q = _S["iq2"]
        resm = torch.zeros(nl, _NE, dtype=torch.int32)
        use = torch.full((nl, _NE), -1, dtype=torch.int32)
        miss = 0
        for L, (rs, iq) in pol.items():
            li = L - _FIRST
            if rs:
                resm[li, torch.tensor(sorted(rs), dtype=torch.long)] = 1
            for e in iq:
                sl = int(Q["slot"][li, e]) if Q.get("slot") is not None else -1
                if sl < 0:
                    miss += 1
                use[li, e] = sl
        torch.cuda.synchronize()
        _S["buf"]["resm"].copy_(resm); _S["buf"]["iq2_use"].copy_(use)
        torch.cuda.synchronize()
        _S["cov"] = ("csv", os.path.basename(path))
        return int((use >= 0).sum()), miss

    def _swap_mean(path):
        import numpy as np, torch
        mt = _mean_table(torch.device("cuda", torch.cuda.current_device()))
        a = np.load(path)
        t = torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
        assert t.shape == tuple(mt.shape), t.shape
        torch.cuda.synchronize(); mt.copy_(t); torch.cuda.synchronize()   # in place: captured graphs keep the pointer
        _S["mean_path"] = path

    # ------------------------------------------------------------------ 2026-11-23 truncated-expert copies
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

    _T_REQ = os.environ.get("HF_SPLIT_TIER_REQ", "/out/drt_tier.req")

    def _maybe_tier():
        if _S.get("ah_calls", 0) % 16 or not os.path.exists(_T_REQ) or _S["buf"] is None or not _S.get("pool_loaded"):
            return
        import time
        import torch
        dev = torch.device("cuda", torch.cuda.current_device())
        t0 = time.time(); msgs = []
        try:
            for cmd in open(_T_REQ).read().split(";"):
                v = cmd.split()
                if not v:
                    continue
                if v[0] == "trunc" and v[1] == "free":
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
                    if int(v[1]) == 0:
                        msgs.append(f"q4k part 2 freed {_free_q4k_part1() / 1e9:.1f} GB")
                    elif "part1" not in _S["pool"]:
                        _load_q4k_part(dev, 1); msgs.append("q4k part 2 loaded")
                elif v[0] == "iq2" and v[1] == "free":
                    msgs.append(f"iq2 freed {_free_iq2pool() / 1e9:.1f} GB")
                elif v[0] == "iq2":
                    n2, gb = _load_iq2pool(dev, int(v[1]), int(v[2]), v[3] if len(v) > 3 else "all")
                    msgs.append(f"iq2 loaded {n2} experts {gb:.1f} GB")
                elif v[0] == "iq2csv":
                    pol = _policy(v[1])
                    n2, gb = _load_iq2_list(dev, {L: d[1] for L, d in pol.items() if d[1]})
                    msgs.append(f"iq2 loaded from {os.path.basename(v[1])}: {n2} experts {gb:.1f} GB")
                elif v[0] == "covcsv":
                    nu, miss = _apply_cov_csv(v[1])
                    msgs.append(f"cov from {os.path.basename(v[1])}: {nu} IQ2 experts in use, {miss} not loaded")
                elif v[0] == "mean":
                    _swap_mean(v[1]); msgs.append(f"mean table {v[1]}")
                elif v[0] == "cov":
                    nu = _apply_cov(int(v[1]), int(v[2]), v[3] if len(v) > 3 else "all")
                    msgs.append(f"cov N {v[1]} W {v[2]} layers {v[3] if len(v) > 3 else "all"}: {nu} IQ2 experts in use")
                else:
                    raise ValueError(f"unknown tier command {cmd!r}")
            free, total = torch.cuda.mem_get_info()
            msg = "; ".join(msgs) + f" in {time.time() - t0:.0f} s; cuda free {free / 1e9:.1f} / {total / 1e9:.1f} GB"
        except Exception as ex:  # noqa: BLE001
            msg = "; ".join(msgs) + f" tier request FAILED: {ex!r}"
        _log(msg)
        with open(_T_REQ.replace(".req", ".done"), "w") as f:
            f.write(msg + "\n")
        os.remove(_T_REQ)

    def _free_iq2(model):
        """Drop the unused IQ2 routed-expert tensors of layers 3-44 wherever the b12x method keeps them (module params,
        buffers, plain attributes, and attributes of objects one or two levels down, e.g. the quant method)."""
        import gc
        import torch
        freed, seen, where, keep = 0, set(), {}, []

        def big(v):
            return isinstance(v, torch.Tensor) and v.is_cuda and v.numel() * v.element_size() > (1 << 20)

        def strip(obj, path, depth):
            nonlocal freed
            if id(obj) in seen or depth > 2:
                return
            seen.add(id(obj))
            if isinstance(obj, torch.nn.Module):
                for pn, p in list(obj.named_parameters(recurse=False)):
                    if big(p):
                        freed += p.numel() * p.element_size(); where[path + "." + pn] = tuple(p.shape); keep.append(p)
                for bn, bb in list(obj.named_buffers(recurse=False)):
                    if big(bb):
                        freed += bb.numel() * bb.element_size(); where[path + "." + bn] = tuple(bb.shape); keep.append(bb)
            d = getattr(obj, "__dict__", None)
            if not isinstance(d, dict):
                return
            for k, v in list(d.items()):
                if k in ("_parameters", "_buffers", "_modules"):
                    continue
                if big(v) and not isinstance(v, torch.nn.Parameter):
                    freed += v.numel() * v.element_size(); where[path + "." + k] = tuple(v.shape); keep.append(v)
                elif isinstance(v, (list, tuple)) and v and all(big(t) for t in v):
                    for t in v:
                        freed += t.numel() * t.element_size(); keep.append(t)
                    where[path + "." + k] = f"{len(v)} tensors"
                elif hasattr(v, "__dict__") and not isinstance(v, (torch.Tensor, type)) and not isinstance(v, torch.nn.Module):
                    strip(v, path + "." + k, depth + 1)
        n = 0
        for name, mod in model.named_modules():
            if type(mod).__name__ != "RoutedExperts":
                continue
            m = _layer_re.search(name)
            if not m or not (_FIRST <= int(m.group(1)) <= _LAST):
                continue
            strip(mod, name, 0)
            n += 1
        _S["iq2_keep"] = keep
        ex = list(where.items())[:4]
        _log(f"found {freed / 1e9:.1f} GB of IQ2 routed-expert tensors in {n} modules (layers {_FIRST}-{_LAST}); released after startup (lazy resident load); e.g. {ex}")

    def _release_iq2():
        """Free the IQ2 storages in place (resize to 0): every alias (b12x plans etc.) loses them, which is safe because
        the routed path of layers 3-44 never runs b12x again (forward_modular is replaced)."""
        import gc
        import torch
        torch.cuda.synchronize()
        n = 0
        for t in _S.pop("iq2_keep", []):
            st = t.untyped_storage()
            if st.size() > 0:
                n += st.size(); st.resize_(0)
        gc.collect(); torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        _log(f"released {n / 1e9:.1f} GB of IQ2 storage; cuda free {free / 1e9:.1f} / {total / 1e9:.1f} GB")

    # ------------------------------------------------------------------ lm_head vocabulary split (stage M3a)
    def _ckpt_get(name):
        from safetensors import safe_open
        wm = _S.get("wm")
        if wm is None:
            wm = _S["wm"] = json.load(open(f"{_CKPT}/model.safetensors.index.json"))["weight_map"]
        with safe_open(f"{_CKPT}/{wm[name]}", framework="pt") as f:
            return f.get_tensor(name)

    def _load_lmhead(device):
        if _LMH_VG <= 0:
            return
        import torch
        from safetensors import safe_open
        wm = json.load(open(f"{_CKPT}/model.safetensors.index.json"))["weight_map"]
        w8 = _ckpt_get("lm_head.weight").view(torch.uint8); V = w8.shape[0]
        W = w8[:_LMH_VG].contiguous().to(device); Wc = w8[_LMH_VG:].contiguous().to(device); del w8
        s8 = _ckpt_get("lm_head.weight_scale").view(torch.uint8)
        S = s8[:_LMH_VG].contiguous().to(device); Sc = s8[_LMH_VG:].contiguous().to(device)
        ext = _ext()
        si = ext.dense_register(0, 4096, V - _LMH_VG)
        _S["lmh"] = {"W": W, "S": S, "Wc": Wc, "Sc": Sc, "V": V, "si": si}
        if _FRS:   # FR-Spec draft-only head: rows of the frequent ids (exact FP8 bytes + E8M0 scales of the checkpoint)
            fids = torch.tensor(json.load(open(_FRS))["ids"], dtype=torch.long)
            w8f = _ckpt_get("lm_head.weight").view(torch.uint8)
            _S["frs"] = {"W": w8f[fids].contiguous().to(device), "S": s8[fids].contiguous().to(device), "ids": fids.to(device)}
            del w8f
            _log(f"FR-Spec draft head: {fids.numel()} rows ({_S['frs']['W'].numel() / 1e6:.0f} MB FP8), switch gates[2]")
        _log(f"lm_head split: GPU rows 0-{_LMH_VG - 1}, workstation rows {_LMH_VG}-{V - 1} (dense slot {si})")

    _LOAD_REQ = os.environ.get("HF_SPLIT_LOAD_REQ", "/out/drt_load.req")

    def _maybe_lazy_load():
        _S["ah_calls"] = _S.get("ah_calls", 0) + 1
        if _S.get("pool_loaded") or _S["ah_calls"] % 16 or not os.path.exists(_LOAD_REQ):
            return
        import torch
        _S["pool_loaded"] = True
        try:
            _release_iq2()
            _load_pool(torch.device("cuda", torch.cuda.current_device()))
            free, total = torch.cuda.mem_get_info()
            msg = f"resident pool live; cuda free {free / 1e9:.1f} / {total / 1e9:.1f} GB"
        except Exception as ex:  # noqa: BLE001
            msg = f"resident load FAILED: {ex!r}"
        _log(msg)
        with open(_LOAD_REQ.replace(".req", ".done"), "w") as f:
            f.write(msg + "\n")
        os.remove(_LOAD_REQ)

    _AB_REQ = os.environ.get("HF_SPLIT_AB_REQ", "/out/drt_ab.req")

    _G_REQ = os.environ.get("HF_SPLIT_GATES_REQ", "/out/drt_gates.req")

    def _maybe_set_gates():
        if _S.get("ah_calls", 0) % 16 or not os.path.exists(_G_REQ) or _S["buf"] is None:
            return
        import torch
        try:
            v = [int(t) for t in open(_G_REQ).read().split()[:3]]
            torch.cuda.synchronize()
            _S["buf"]["gates"][: len(v)].copy_(torch.tensor(v, dtype=torch.int32))
            torch.cuda.synchronize()
            _log(f"split switches set: {_S['buf']['gates'].tolist()} (lm_head, kda, frspec)")
        except Exception as ex:  # noqa: BLE001
            _log(f"bad gates request: {ex!r}")
        os.remove(_G_REQ)

    _O_REQ = os.environ.get("HF_SPLIT_OPT_REQ", "/out/drt_opt.req")

    def _maybe_set_opt():
        if _S.get("ah_calls", 0) % 16 or not os.path.exists(_O_REQ) or _S["buf"] is None:
            return
        import torch
        try:
            v = [int(t) for t in open(_O_REQ).read().replace(",", " ").split()[:8]]
            if _S.get("captured"):
                cur = _opt_host()
                bad = [i for i in (1, 2, 3) if i < len(v) and (v[i] == 3) != (cur[i] == 3)]
                if bad:
                    raise ValueError(f"opt sites {bad} moved to/from 3 (original kernel) after CUDA-graph capture; needs a boot")
            torch.cuda.synchronize()
            _S["buf"]["opt"][: len(v)].copy_(torch.tensor(v, dtype=torch.int32))
            torch.cuda.synchronize()
            _S["opt_host"] = _S["buf"]["opt"].tolist()
            _log(f"gpuopt switches set: {_S['buf']['opt'].tolist()}")
        except Exception as ex:  # noqa: BLE001
            _log(f"bad opt request: {ex!r}")
        os.unlink(_O_REQ)

    def _maybe_set_ab():
        if _S.get("ah_calls", 0) % 16 or not os.path.exists(_AB_REQ) or _S["buf"] is None:
            return
        try:
            a, b = (float(v) for v in open(_AB_REQ).read().split()[:2])
            _S["buf"]["ab"].copy_(torch_tensor([a, b]))
            _log(f"balance rule set: cap = round({a} * U + {b})")
        except Exception as ex:  # noqa: BLE001
            _log(f"bad ab request: {ex!r}")
        os.remove(_AB_REQ)

    _D_REQ = os.environ.get("HF_SPLIT_DROP_REQ", "/out/drt_drop.req")
    _ALT_REQ = os.environ.get("HF_SPLIT_ALT_REQ", "/out/drt_alt.req")
    _DEF_REQ = os.environ.get("HF_SPLIT_DEFER_REQ", "/out/drt_defer.req")

    def _alt_mask(spec):
        spec = spec.strip()
        if spec in ("", "none"):
            return 0, []
        Ls = [int(v) for v in spec.split(",") if v.strip()]
        return sum(1 << (L - _FIRST) for L in Ls if _FIRST <= L <= _LAST), Ls

    def _maybe_set_drop_alt():
        if _S.get("ah_calls", 0) % 16 or _S["buf"] is None:
            return
        import torch
        if os.path.exists(_D_REQ):
            try:
                parts = open(_D_REQ).read().split()
                if parts[0] == "json":
                    per = {int(k): int(v) for k, v in json.loads(parts[1]).items()}; kk = [per.get(L, 8) for L in range(_FIRST, _LAST + 1)]
                    tau, rn = float(parts[2]), float(parts[3]); uni = float(parts[4]) if len(parts) > 4 else 0.0; sub = float(parts[5]) if len(parts) > 5 else 0.0
                    tx = [float(v) for v in parts[6:9]]
                else:
                    kk = [int(parts[0])] * (_LAST - _FIRST + 1); tau, rn = float(parts[1]), float(parts[2]); uni = float(parts[3]) if len(parts) > 3 else 0.0; sub = float(parts[4]) if len(parts) > 4 else 0.0
                    tx = [float(v) for v in parts[5:8]]
                tx = (tx + [0.0, 0.0, 0.0])[:3]
                if rn != 0:
                    _log("tier kernel ignores renorm (decode windows use the original weights)")
                torch.cuda.synchronize()
                _S["buf"]["drop_k"].copy_(torch.tensor(kk, dtype=torch.int32)); _S["buf"]["drop_tr"].copy_(torch.tensor([tau, rn, uni], dtype=torch.float32)); _S["buf"]["sub"].fill_(sub)
                _S["buf"]["tp"].copy_(torch.tensor([tau, rn, uni] + tx, dtype=torch.float32))
                torch.cuda.synchronize()
                _log(f"expert drop set: kmax {kk if len(set(kk)) > 1 else kk[0]} tau {tau} renorm {rn} union {uni} sub {sub} tier D/res/iq2 {tx} (mean table: {_S.get("mean") is not None}) (compiled in: {_DROP})")
            except Exception as ex:  # noqa: BLE001
                _log(f"bad drop request: {ex!r}")
            os.remove(_D_REQ)
        if os.path.exists(_DEF_REQ):
            try:
                parts = open(_DEF_REQ).read().split()
                spec = parts[0] if parts else "none"
                Ls = list(range(_FIRST, _LAST)) if spec == "all" else ([] if spec == "none" else [int(v) for v in spec.split(",") if v])
                Ls = [L for L in Ls if _FIRST <= L < _LAST]          # layer 44 has no next MoE layer
                late = int(parts[1]) if len(parts) > 1 else 0
                m = [1 if L in Ls else 0 for L in range(_FIRST, _LAST + 1)]
                torch.cuda.synchronize()
                _S["buf"]["defer"].copy_(torch.tensor(m, dtype=torch.int32)); _S["buf"]["late"].fill_(late)
                torch.cuda.synchronize()
                _log(f"deferral set: layers {Ls} ({len(Ls)}) late {late} (compiled in: defer {_DEFER} late {_LATE})")
            except Exception as ex:  # noqa: BLE001
                _log(f"bad defer request: {ex!r}")
            os.remove(_DEF_REQ)
        if os.path.exists(_ALT_REQ):
            try:
                m, Ls = _alt_mask(open(_ALT_REQ).read())
                _ext().mb_set_alt(m)
                _log(f"alt expert table on layers {Ls} (mask {m:#x})")
            except Exception as ex:  # noqa: BLE001
                _log(f"bad alt request: {ex!r}")
            os.remove(_ALT_REQ)

    def torch_tensor(v):
        import torch
        return torch.tensor(v, dtype=torch.float32)

    # Quality capture for small-batch evals (HF_SPLIT_CAPTURE=dir): the eval client writes the request index to
    # dir/capture.cur before each 2048-token request; every logits row of that request is appended in order and rows
    # [1024, 2047) are saved as logits_<pid>_<n>.npy (log-softmax, fp16), the layout src/control_kld.py compare reads.
    _CAP = os.environ.get("HF_SPLIT_CAPTURE", "")
    _cap = {"id": None, "rows": [], "n": 0, "log": []}

    def _cap_flush():
        import numpy as np
        import torch
        if _cap["id"] is None or not _cap["rows"]:
            return
        # chunked prefill emits, per 16-token step, the prompt-logprob rows (T > 1) and one sampling row (T = 1, a
        # throw-away for partial prefills): keep the multi-row calls only, in order = prompt positions 0..2047.
        rows = [r for r in _cap["rows"] if r.shape[0] > 1]
        allr = torch.cat(rows, 0) if rows else torch.zeros(0)
        _cap["log"].append((_cap["id"], int(allr.shape[0]), len(_cap["rows"]), len(rows)))
        if allr.shape[0] >= 2047:
            _cap["n"] += 1
            np.save(os.path.join(_CAP, f"logits_{os.getpid()}_{_cap['n']:05d}.npy"), allr[1024:2047].numpy())
        with open(os.path.join(_CAP, "capture_rows.json"), "w") as f:
            json.dump(_cap["log"], f)
        _cap["rows"] = []

    def _cap_rows(out):
        import torch
        try:
            cur = open(os.path.join(_CAP, "capture.cur")).read().strip()
        except OSError:
            return
        if cur != _cap["id"]:
            _cap_flush(); _cap["id"] = cur
        if cur == "stop":
            return
        _cap["rows"].append(torch.log_softmax(out.float(), dim=-1).to(torch.float16).cpu())

    def _apply_head_split(orig, self, lm_head, hidden_states, embedding_bias):
        out = _apply_head_split2(orig, self, lm_head, hidden_states, embedding_bias)
        if _CAP:
            _cap_rows(out[..., : getattr(self, "org_vocab_size", out.shape[-1])])
        return out

    def _apply_head_split2(orig, self, lm_head, hidden_states, embedding_bias):
        import torch
        _maybe_lazy_load()
        _maybe_set_ab()
        _maybe_set_gates()
        _maybe_set_opt()
        _maybe_set_drop_alt()
        _maybe_tier()
        L = _S.get("lmh")
        T = int(hidden_states.shape[0])
        if L is None or embedding_bias is not None or T == 0 or T > 16:
            return orig(self, lm_head, hidden_states, embedding_bias)
        if "proto" not in L:      # learn the output layout once (first call is an uncaptured warmup/profile run)
            o = orig(self, lm_head, hidden_states, embedding_bias)
            L["proto"] = (o.dtype, int(o.shape[-1]))
            _log(f"lm_head output dtype {o.dtype}, width {o.shape[-1]} (checkpoint vocab {L['V']})")
            return o
        dt, Vp = L["proto"]
        ext = _ext()
        x = hidden_states.to(torch.bfloat16).contiguous()
        g = _S["buf"]["gates"][0:1]
        ext.dense_pack(L["si"], x, g)
        out = torch.zeros(T, Vp, dtype=torch.bfloat16, device=x.device) if Vp > L["V"] else torch.empty(T, Vp, dtype=torch.bfloat16, device=x.device)
        ext.mxfp8_gemv(L["W"], L["S"], x, out, _S["none"], 0)
        ext.mxfp8_gemv(L["Wc"], L["Sc"], x, out.narrow(1, _LMH_VG, L["V"] - _LMH_VG), g, 0)   # split off: GPU does these rows
        ext.dense_wait_copy(L["si"], T, out, _LMH_VG, 0, -1, g)
        return out if dt == torch.bfloat16 else out.to(dt)

    def _top_tokens(orig, self, lm_head, hidden_states, embedding_bias=None):
        """Draft argmax (LogitsProcessor.get_top_tokens, used by the MTP drafter only). gates[2] = 1: FR-Spec sub-head
        on the GPU, no exchange; 0: the full split head (as _apply_head). Both branches are captured; kernels no-op by gate."""
        import torch
        F, L = _S.get("frs"), _S.get("lmh")
        T = int(hidden_states.shape[0])
        if F is None or L is None or "proto" not in L or embedding_bias is not None or T == 0 or T > 16 \
                or getattr(self, "soft_cap", None) is not None or getattr(self, "scale", 1.0) != 1.0:
            return orig(self, lm_head, hidden_states, embedding_bias)
        ext = _ext(); g = _S["buf"]["gates"]
        fr = g[2:3]
        gl = g[0:1] * (1 - fr)            # exchange on: lm_head split on and FR-Spec off
        gwc = g[0:1] + 2 * fr             # GPU computes the workstation's rows: split off and FR-Spec off (== 0)
        x = hidden_states.to(torch.bfloat16).contiguous()
        ext.dense_pack(L["si"], x, gl)
        out = torch.empty(T, L["V"], dtype=torch.bfloat16, device=x.device)
        ext.mxfp8_gemv(L["W"], L["S"], x, out, fr, 0)
        ext.mxfp8_gemv(L["Wc"], L["Sc"], x, out.narrow(1, _LMH_VG, L["V"] - _LMH_VG), gwc, 0)
        ext.dense_wait_copy(L["si"], T, out, _LMH_VG, 0, -1, gl)
        sub = torch.empty(T, F["W"].shape[0], dtype=torch.bfloat16, device=x.device)
        ext.mxfp8_gemv(F["W"], F["S"], x, sub, fr, 1)
        tok = torch.where(fr.bool(), F["ids"][sub.argmax(dim=-1)], out.argmax(dim=-1))
        _S["frs_calls"] = _S.get("frs_calls", 0) + 1
        if _S["frs_calls"] == 1:
            _log("FR-Spec get_top_tokens path active")
        return tok

    # ------------------------------------------------------------------ KDA q/k/v projection rows by head (stage M3b)
    def _load_kda(model, device):
        if _KDA_HC <= 0:
            return
        import torch
        from safetensors import safe_open
        wm = json.load(open(f"{_CKPT}/model.safetensors.index.json"))["weight_map"]
        ext = _ext()
        n = 0
        for name, mod in model.named_modules():
            if not hasattr(mod, "in_proj_qkv") or not hasattr(mod, "project_split_input"):
                continue
            m = _layer_re.search(name); L = int(m.group(1))
            pre = f"model.language_model.layers.{L}.self_attn."
            parts = []
            for pr in ("q_proj", "k_proj", "v_proj"):
                w = _ckpt_get(pre + pr + ".weight").view(torch.uint8); sc = _ckpt_get(pre + pr + ".weight_scale").view(torch.uint8)
                P = w.shape[0]; g = P - _KDA_HC * 128
                parts.append((w[:g].contiguous().to(device), sc[:g].contiguous().to(device), P, g,
                              w[g:].contiguous().to(device), sc[g:].contiguous().to(device)))
            si = ext.dense_register(1 + n, 4096, 3 * _KDA_HC * 128)
            mod.in_proj_qkv._hf_kda = {"parts": parts, "si": si, "L": L}
            orig_fwd = mod.in_proj_qkv.forward

            def fwd(x, *a, _orig=orig_fwd, _mod=mod.in_proj_qkv, **k):
                T = int(x.shape[0])
                if T == 0 or T > 16 or a or k:
                    return _orig(x, *a, **k)
                d = _mod._hf_kda
                gt = _S["buf"]["gates"][1:2]
                xb = x.to(torch.bfloat16).contiguous()
                ext.dense_pack(d["si"], xb, gt)
                Ptot = sum(p[2] for p in d["parts"])
                out = torch.empty(T, Ptot, dtype=torch.bfloat16, device=x.device)
                off = 0
                for (W, S, P, g, Wc, Sc) in d["parts"]:
                    ext.mxfp8_gemv(W, S, xb, out.narrow(1, off, g), _S["none"], 0)
                    ext.mxfp8_gemv(Wc, Sc, xb, out.narrow(1, off + g, P - g), gt, 0)    # split off: GPU does these rows
                    off += P
                off, yoff, hc = 0, 0, _KDA_HC * 128
                for (W, S, P, g, Wc, Sc) in d["parts"]:
                    ext.dense_wait_copy(d["si"], T, out, off + g, yoff, hc, gt)
                    off += P; yoff += hc
                return out, None
            mod.in_proj_qkv.forward = fwd
            n += 1
        _log(f"KDA q/k/v split: {n} layers, last {_KDA_HC} heads of q, k and v on the workstation (dense slots 1-{n})")

    # ------------------------------------------------------------------ dumps (a thread: CUDA graph replays run no Python)
    import contextlib
    _nullctx = contextlib.nullcontext

    def _dump_loop():
        import time
        import torch
        st = torch.cuda.Stream()
        n = 0
        while True:
            time.sleep(1.0)
            n += 1
            req = (_STATS or _COUNT) + ".req"
            if os.path.exists(req):   # 2026-11-18: request-only (the 30 s dump raced CUDA-graph capture on f2)
                try:
                    _dump(st)
                    if os.path.exists(req):
                        os.remove(req)
                except Exception as ex:  # noqa: BLE001
                    _log(f"dump failed: {ex!r}")
    def _dump(stream=None):
        import torch
        b = _S["buf"]
        if b is None:
            return
        with torch.cuda.stream(stream) if stream is not None else _nullctx():
            counts = b["counts"].to("cpu") if _COUNT else None
            st = b["stats"].to("cpu").tolist()
            ost = b["ostat"].to("cpu").tolist(); opt = b["opt"].to("cpu").tolist()
        if _COUNT:
            json.dump({str(L): counts[L - _FIRST].tolist() for L in range(_FIRST, _LAST + 1)}, open(_COUNT, "w"))
        if _STATS:
            ms = _ext().mb_stats()
            json.dump({"mode": _MODE, "A": _A, "B": _B, "f32": _F32, "nres": (_S["pool"] or {}).get("nres", _NRES), "moe_calls": _S["calls"],
                       "iq2_spec": (lambda q: None if not q or q.get("spec") is None else [q["spec"][0], q["spec"][1], len(q["spec"][2])])(_S.get("iq2")),
                       "cov": _S.get("cov"), "trunc": _S.get("tr_spec"), "tcov": _S.get("tcov"), "mean_path": _S.get("mean_path", _MEAN), "tp": b["tp"].tolist() if b is not None else None,
                       "stats_fields": "calls U gpu_q4k R forced_res trunc_experts mean_picks cpu_experts",
                       "per_layer_calls_U_cap_R": {str(L): st[L - _FIRST] for L in range(_FIRST, _LAST + 1)},
                       "mailbox_req_pairs_serverus_relayus": ms[:4], "mailbox_decode_T<=4_req_pairs_serverus_relayus": ms[4:8], "alt_requests": ms[8] if len(ms) > 8 else 0, "t_hist_split": ms[9:26], "t_hist_chunk": ms[26:43],
                       "dense_req_serverus_relayus": _ext().dense_stats(), "wait": _wait_stats(), "opt": opt, "ostat_tier_verify_windows_bad": ost[:2]}, open(_STATS, "w"))

    def _wait_stats():
        """GPU wait timers (host memory, no CUDA op): per MoE layer, decode (T <= 4) and other windows, main slot and late slot:
        [n, blocked_ns, overlap_ns (pack -> wait start), zero-wait n]; dense slots [n, blocked_ns]."""
        ext = _ext()
        if not hasattr(ext, "mb_wait_stats"):
            return None
        v = ext.mb_wait_stats(); ns = (_LAST - _FIRST + 1) * _NSUB; out = {}
        for bk, bn in ((0, "decode"), (1, "other")):
            for sub, sn in ((0, "main"), (1, "late")):
                out[f"{bn}_{sn}"] = {str(L): v[((bk * ns) + (L - _FIRST) * _NSUB + sub) * 4:((bk * ns) + (L - _FIRST) * _NSUB + sub) * 4 + 4]
                                     for L in range(_FIRST, _LAST + 1)}
        out["dense"] = ext.dense_wait_stats()
        return out

    # ------------------------------------------------------------------ 2026-11-18 mean-output table + MoE-input capture
    _MEAN = os.environ.get("HF_SPLIT_MEAN", "")
    _XCAP = os.environ.get("HF_SPLIT_XCAP_DIR", "")
    _XC = {"n": 0, "buf": {}, "chunk": 0, "lock": threading.Lock()}

    def _mean_table(device):
        if "mean" not in _S:
            import numpy as np, torch
            try:
                a = np.load(_MEAN)
                t = torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16).to(device).contiguous()
                assert t.shape == (_LAST - _FIRST + 1, _NE, _H), t.shape
                _S["mean"] = t
                _log(f"mean-output table loaded: {_MEAN} {tuple(t.shape)}")
            except Exception as ex:  # noqa: BLE001
                _S["mean"] = None
                _log(f"mean-output table NOT loaded: {ex!r}")
        return _S["mean"]

    def _xcap(li, xb, ids, w):
        import numpy as np, torch
        with _XC["lock"]:
            d = _XC["buf"].setdefault(li, {"x": [], "ids": [], "w": []})
            d["x"].append(xb.detach().contiguous().view(torch.int16).to("cpu").numpy().copy())
            d["ids"].append(ids.detach().to("cpu").numpy().astype(np.int16))
            d["w"].append(w.detach().to("cpu").numpy().astype(np.float32))
            _XC["n"] += int(xb.shape[0])
            if _XC["n"] >= 42 * 2048:            # ~2048 tokens per layer per chunk file
                _xcap_flush()

    def _xcap_flush():
        import numpy as np
        os.makedirs(_XCAP, exist_ok=True)
        out = {}
        for li, d in _XC["buf"].items():
            if d["x"]:
                out[f"x_{li}"] = np.concatenate(d["x"]); out[f"ids_{li}"] = np.concatenate(d["ids"]); out[f"w_{li}"] = np.concatenate(d["w"])
        if out:
            np.savez(os.path.join(_XCAP, f"xcap_{_XC['chunk']:03d}.npz"), **out)
            _log(f"xcap chunk {_XC['chunk']} saved ({_XC['n']} layer-tokens)")
            _XC["chunk"] += 1
        _XC["buf"] = {}; _XC["n"] = 0

    if _XCAP:
        import atexit
        atexit.register(lambda: _xcap_flush())

    # ------------------------------------------------------------------ the MoE path
    def _moe_split(L, x, topk_weights, topk_ids):
        import torch
        ext = _ext()
        b = _bufs(x.device)
        P = _S["pool"]
        T = int(x.shape[0])
        xb = (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)).contiguous()
        w = topk_weights.float().contiguous()
        ids = topk_ids.contiguous()
        li = L - _FIRST
        ids_o, w_o = ids, w
        if _XCAP and T <= _SPLIT_MAXT and not torch.cuda.is_current_stream_capturing():
            _xcap(li, xb, ids, w)
        if T <= _SPLIT_MAXT:   # 2026-11-20: tier kernel (drop + union + RES/IQ2/mean classes + assign in one block)
            Q = _S["iq2"]
            ids_x, ids_m = torch.empty_like(ids), torch.empty_like(ids)
            ext.tier(ids, w, b["drop_k"], li, b["tp"], P["slot_of"][li], b["resm"][li], b["iq2_use"][li], b["ab"], _MODE, ids_x, ids_m,
                     b["remote"], b["glist"], b["gcount"], b["gw"], b["ilist"], b["icount"], b["iw"], b["stats"][li], b["opt"], b["ostat"])
            ext.mb_pack(li * _NSUB, li, xb, ids_x, w, b["remote"], _S["none"], 0)
            y = b["y"][: T * _H].view(T, _H)
            ext.q4k_moe(xb, b["glist"], b["gcount"], b["gw"], P["ptrs"], b["hbuf"], y)
            ext.trunc_moe(xb, b["ilist"], b["icount"], b["iw"], _S["tr"]["tp"], b["hbuf2"], y)
            if _MEAN:
                mt = _mean_table(x.device)
                if mt is not None:
                    ext.mean_sub(ids, ids_m, w, mt[li], b["sub"], y)
            _tl.mb = (li, [(0, T)], None)
            return y.to(x.dtype)
        if _DROP:
            ids2, w2 = torch.empty_like(ids), torch.empty_like(w)
            ext.drop(ids, w, b["drop_k"], li, b["drop_tr"], ids2, w2)
            ids, w = ids2, w2
        chunks = [(t0, min(T, t0 + _MAXT)) for t0 in range(0, T, _MAXT)]
        for c, (t0, t1) in enumerate(chunks[:_NSUB]):
            ext.mb_pack(li * _NSUB + c, li | 0x100, xb[t0:t1].contiguous(), ids[t0:t1].contiguous(), w[t0:t1].contiguous(), b["remote_all"], _S["none"], 0)
        _tl.mb = (li, chunks, (xb, ids, w))
        return torch.zeros_like(x)

    def _mb_finish(mb, out):
        ext = _ext()
        li, chunks, rest = mb
        b = _S["buf"]
        for c, (t0, t1) in enumerate(chunks):
            ext.mb_wait_add(li * _NSUB + c % _NSUB, out[t0:t1], _S["none"], 0)
            n = c + _NSUB
            if n < len(chunks):
                xb, ids, w = rest
                a0, a1 = chunks[n]
                ext.mb_pack(li * _NSUB + n % _NSUB, li | 0x100, xb[a0:a1].contiguous(), ids[a0:a1].contiguous(), w[a0:a1].contiguous(), b["remote_all"], _S["none"], 0)
        return out

    def _mb_finish_decode(mb, out):
        """Decode-size window (one slot per layer). Gated waits: own partial now (defer[li] == 0), and the previous layer's
        partial (defer[li-1] == 1) and late experts (late == 1) here, one layer late. Both waits are captured either way."""
        ext = _ext(); b = _S["buf"]
        li = mb[0]; T = int(out.shape[0])
        if not _DEFER:
            ext.mb_wait_add(li * _NSUB, out, _S["none"], 0)
            return out
        ext.mb_wait_add(li * _NSUB, out, b["defer"][li:li + 1], 0)
        p = getattr(_tl, "pend", None)
        if p is not None and p[0] == li - 1 and p[1] == T:
            ext.mb_wait_add((li - 1) * _NSUB, out, b["defer"][li - 1:li], 1)
            if _LATE:
                ext.mb_wait_add((li - 1) * _NSUB + 1, out, b["late"], 1)
        elif li > 0:
            _S["pend_miss"] = _S.get("pend_miss", 0) + 1
            if _S["pend_miss"] <= 5:
                _log(f"deferral: no pending layer {li - 1 + _FIRST} before layer {li + _FIRST} (T {T}, pend {p})")
        _tl.pend = (li, T)
        return out

    # ------------------------------------------------------------------ 2026-11-24 gpuopt: rgemv replacements
    # HF_SPLIT_GO (boot-time, comma list): kvb = MLA absorb bmm (W_UK_T, W_UV) on rgemv, format by opt[1] (0 BF16, 1 MXFP8,
    # 2 NVFP4); eh = MTP eh_proj on rgemv, format by opt[2]; nvg = KDA in_proj_qkvgfab + o_proj NVFP4 on rgemv (same bytes).
    # HF_SPLIT_RW: rows per warp per site, e.g. "kvb=2,eh=2,nvq=2,nvo=2".
    _GO = set(v for v in os.environ.get("HF_SPLIT_GO", "").split(",") if v)
    _RW = {k: int(v) for k, v in (t.split("=") for t in os.environ.get("HF_SPLIT_RW", "").split(",") if "=" in t)}
    _KVB = {}

    def _opt_host(i=None):
        o = _S.get("opt_host")
        if o is None:
            o = _S["opt_host"] = ([int(v) for v in os.environ.get("HF_SPLIT_OPT", "0").replace(",", " ").split()] + [0] * 8)[:8]
        return o if i is None else o[i]

    def _orig_site(i):
        """True: run the original kernel for site i (opt 3). Notes captures so later 3-moves are refused."""
        import torch
        if torch.cuda.is_current_stream_capturing():
            _S["captured"] = True
        return _opt_host(i) == 3

    def torch_uint8():
        import torch
        return torch.uint8

    def _rg_formats(Wb):
        """BF16 [.., N, K] -> {0: (bytes, S, g), 1: MXFP8, 2: NVFP4} rgemv operands on the same device."""
        import torch
        import importlib.util
        if "quant" not in _S:
            sp = importlib.util.spec_from_file_location("hf_gpuopt_quant", os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant.py"))
            q = importlib.util.module_from_spec(sp); sp.loader.exec_module(q); _S["quant"] = q
        q = _S["quant"]
        E = torch.zeros(0, device=Wb.device)
        Wb = Wb.to(torch.bfloat16).contiguous()
        m8, s8 = q.to_mxfp8(Wb)
        p4, s4, g4 = q.to_nvfp4(Wb)
        return {0: (Wb.view(torch.uint8).view(*Wb.shape[:-1], Wb.shape[-1] * 2), E, E), 1: (m8, s8, E), 2: (p4, s4, g4)}

    def _rg3(fmts, x, out, gate, rw):
        ext = _ext()
        for f, (W, S, g) in fmts.items():
            ext.rgemv(f, W, S, g, x, out, gate, f, rw)

    def _gpuopt_post(model):
        import torch
        if not _GO:
            return
        n_kvb = n_eh = n_nv = 0
        b = _bufs(torch.device("cuda", torch.cuda.current_device()))
        for name, mod in model.named_modules():
            if "kvb" in _GO and hasattr(mod, "W_UK_T") and hasattr(mod, "W_UV") and getattr(mod, "W_UK_T", None) is not None:
                uk, uv = mod.W_UK_T, mod.W_UV                    # (N, P, L), (N, L, V)
                for t, rows in ((uk, uk.permute(0, 2, 1)), (uv, uv.permute(0, 2, 1))):
                    _KVB[(t.data_ptr(), tuple(t.shape), tuple(t.stride()))] = _rg_formats(rows)
                n_kvb += 1
            if "eh" in _GO and isinstance(getattr(mod, "eh_proj", None), torch.nn.Linear) and not hasattr(mod.eh_proj, "_hf_rg"):
                lin = mod.eh_proj
                lin._hf_rg = _rg_formats(lin.weight.data)
                orig_f = lin.forward

                def eh_fwd(x, _orig=orig_f, _lin=lin):
                    if x.dim() != 2 or x.shape[0] == 0 or x.shape[0] > _RGMAXT or x.dtype != torch.bfloat16 or _orig_site(2):
                        return _orig(x)
                    xc = x.contiguous()
                    out = torch.empty(x.shape[0], _lin.weight.shape[0], dtype=torch.bfloat16, device=x.device)
                    _rg3(_lin._hf_rg, xc, out, _S["buf"]["opt"][2:3], _RW.get("eh", 2))
                    _S["eh_calls"] = _S.get("eh_calls", 0) + 1
                    if _S["eh_calls"] == 1:
                        _log(f"eh rgemv path active (T {x.shape[0]})")
                    return out
                lin.forward = eh_fwd
                n_eh += 1
            if "nvg" in _GO and hasattr(mod, "o_proj") and (hasattr(mod, "in_proj_qkvgfab") or hasattr(mod, "in_proj_qkv")):
                inp = "in_proj_qkv" if getattr(mod, "split_input_projection", False) and hasattr(mod, "in_proj_qkv") else "in_proj_qkvgfab"
                for sub, key in ((inp, "nvq"), ("o_proj", "nvo")):
                    if not hasattr(mod, sub):
                        continue
                    lin = getattr(mod, sub)
                    st = getattr(lin, "_hf_nv", None)
                    if st is None or hasattr(lin, "_hf_rgnv"):
                        continue
                    W, S, g = st
                    lin._hf_rgnv = (W.contiguous(), S.contiguous(), g.to(W.device))
                    del lin._hf_nv
                    orig_f = lin.forward

                    def nv_fwd(x, *a, _orig=orig_f, _lin=lin, _rw=_RW.get(key, 2), **k):
                        if a or k or x.dim() != 2 or x.shape[0] == 0 or x.shape[0] > _RGMAXT or x.dtype != torch.bfloat16 or _orig_site(3):
                            return _orig(x, *a, **k)
                        W, S, g = _lin._hf_rgnv
                        out = torch.empty(x.shape[0], W.shape[0], dtype=torch.bfloat16, device=x.device)
                        _ext().rgemv(2, W, S, g, x.contiguous(), out, _S["none"], 0, _rw)
                        _S["nv_calls"] = _S.get("nv_calls", 0) + 1
                        if _S["nv_calls"] == 1:
                            _log(f"nvg rgemv path active (T {x.shape[0]}, N {W.shape[0]})")
                        return out, None
                    lin.forward = nv_fwd
                    n_nv += 1
        # drop stashes the KDA replacement did not claim
        for _, mod in model.named_modules():
            if hasattr(mod, "_hf_nv"):
                del mod._hf_nv
        if n_kvb and not _S.get("bmm_patched"):
            import vllm.model_executor.layers.attention.mla_attention as ma
            orig_bmm = ma._bmm_with_disjoint_batches

            def bmm(lhs, rhs, *, out, _orig=orig_bmm):
                e = _KVB.get((rhs.data_ptr(), tuple(rhs.shape), tuple(rhs.stride())))
                if e is None or lhs.dim() != 3 or lhs.shape[1] == 0 or lhs.shape[1] > _RGMAXT or lhs.dtype != torch.bfloat16 \
                        or out.dtype != torch.bfloat16 or out.stride(-1) != 1 or _orig_site(1):
                    return _orig(lhs, rhs, out=out)
                x = lhs if (lhs.stride(-1) == 1 and lhs.stride(0) % 8 == 0 and lhs.stride(1) % 8 == 0) else lhs.contiguous()
                _rg3(e, x, out, _S["buf"]["opt"][1:2], _RW.get("kvb", 2))
                _S["kvb_calls"] = _S.get("kvb_calls", 0) + 1
                if _S["kvb_calls"] == 1:
                    _log(f"kvb rgemv path active (x strides {tuple(lhs.stride())}, out strides {tuple(out.stride())})")
            ma._bmm_with_disjoint_batches = bmm
            _S["bmm_patched"] = True
        free, total = torch.cuda.mem_get_info()
        _log(f"gpuopt post-load ({type(model).__name__}): kvb {n_kvb} MLA layers, eh {n_eh}, nvg {n_nv} KDA projections; "
             f"cuda free {free / 1e9:.1f} GB; GO={sorted(_GO)} RW={_RW}")

    def _install():
        import sys
        mr = sys.modules.get("vllm.model_executor.layers.fused_moe.runner.moe_runner")
        re_ = sys.modules.get("vllm.model_executor.layers.fused_moe.routed_experts")
        if not _S["fm_done"] and mr is not None and re_ is not None and hasattr(mr, "MoERunner") and hasattr(re_, "RoutedExperts"):
            M, R = mr.MoERunner, re_.RoutedExperts
            orig_fwd, orig_fm = M.forward, R.forward_modular

            def forward_modular(self, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None, workspace=None):
                L = getattr(_tl, "layer", None)
                if L is None or not (_FIRST <= L <= _LAST) or x.shape[0] == 0:
                    if workspace is None:
                        return orig_fm(self, x, topk_weights, topk_ids, shared_experts=shared_experts, shared_experts_input=shared_experts_input)
                    return orig_fm(self, x, topk_weights, topk_ids, shared_experts=shared_experts, shared_experts_input=shared_experts_input, workspace=workspace)
                if shared_experts is not None and shared_experts_input is not None:   # runs only if the kernel owned it
                    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
                    shared_experts(shared_experts_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
                return _moe_split(L, x, topk_weights, topk_ids)

            def forward(self, hidden_states, router_logits, *a, **k):
                m = _layer_re.search(str(getattr(self, "layer_name", "")))
                _tl.layer = int(m.group(1)) if m else None
                _tl.mb = None
                out = orig_fwd(self, hidden_states, router_logits, *a, **k)
                mb = getattr(_tl, "mb", None)
                _tl.layer, _tl.mb = None, None
                if mb is not None and mb[2] is None:
                    out = _mb_finish_decode(mb, out)
                elif mb is not None:
                    _tl.pend = None
                    out = _mb_finish(mb, out)
                _S["calls"] += 1
                return out

            R.forward_modular, M.forward = forward_modular, forward
            _S["fm_done"] = True
            _log("MoE hooks installed")
        lp = sys.modules.get("vllm.model_executor.layers.logits_processor")
        if not _S.get("lp_done") and lp is not None and hasattr(lp, "LogitsProcessor") and hasattr(lp.LogitsProcessor, "_apply_head"):
            orig_ah = lp.LogitsProcessor._apply_head

            def _apply_head(self, lm_head, hidden_states, embedding_bias=None, _orig=orig_ah):
                return _apply_head_split(_orig, self, lm_head, hidden_states, embedding_bias)
            lp.LogitsProcessor._apply_head = _apply_head
            if _FRS and hasattr(lp.LogitsProcessor, "get_top_tokens"):
                orig_tt = lp.LogitsProcessor.get_top_tokens

                def get_top_tokens(self, lm_head, hidden_states, embedding_bias=None, _orig=orig_tt):
                    return _top_tokens(_orig, self, lm_head, hidden_states, embedding_bias)
                lp.LogitsProcessor.get_top_tokens = get_top_tokens
                _log("FR-Spec get_top_tokens hook installed")
            _S["lp_done"] = True
            _log("lm_head hook installed")
        nb = sys.modules.get("vllm.model_executor.kernels.linear.nvfp4.b12x")
        if "nvg" in _GO and not _S.get("nv_done") and nb is not None and hasattr(nb, "B12xNvFp4LinearKernel"):
            KC = nb.B12xNvFp4LinearKernel
            orig_kpw = KC.process_weights_after_loading

            def kpw(self, layer, _orig=orig_kpw):
                try:
                    n, pk = layer.weight.shape
                    if (pk * 2 == 4096 and n > 20000) or (n, pk * 2) == (4096, 8192):
                        layer._hf_nv = (layer.weight.data, layer.weight_scale.data.view(torch_uint8()), layer.weight_global_scale.data.float().reshape(1))
                except Exception as ex:  # noqa: BLE001
                    _log(f"nvfp4 stash skipped: {ex!r}")
                return _orig(self, layer)
            KC.process_weights_after_loading = kpw
            _S["nv_done"] = True
            _log("NVFP4 scale stash hook installed (b12x NVFP4 linear)")
        bl = sys.modules.get("vllm.model_executor.model_loader.base_loader")
        if not _S["pw_done"] and bl is not None and hasattr(bl, "process_weights_after_loading"):
            orig_pw = bl.process_weights_after_loading

            def process_weights_after_loading(model, model_config, target_device, _orig=orig_pw):
                r = _orig(model, model_config, target_device)
                try:
                    _gpuopt_post(model)
                except Exception as ex:  # noqa: BLE001
                    _log(f"gpuopt post-load FAILED: {ex!r}")
                    raise
                if _S.get("loaded"):
                    return r
                _S["loaded"] = True
                import torch
                dev = torch.device("cuda", torch.cuda.current_device())
                _free_iq2(model)
                _bufs(dev)
                _load_kda(model, dev)
                _load_lmhead(dev)
                free, total = torch.cuda.mem_get_info()
                _log(f"after resident load: cuda free {free / 1e9:.1f} / {total / 1e9:.1f} GB")
                return r
            bl.process_weights_after_loading = process_weights_after_loading
            _S["pw_done"] = True
            _log("load hook installed (base_loader.process_weights_after_loading)")
        _S["done"] = _S["fm_done"] and _S["pw_done"] and _S.get("lp_done", False) and ("nvg" not in _GO or _S.get("nv_done", False))

    _orig_import = builtins.__import__

    def _hook(name, *a, **k):
        mod = _orig_import(name, *a, **k)
        if not _S["done"] and name.startswith("vllm"):
            try:
                _install()
            except Exception as ex:  # noqa: BLE001
                if repr(ex) != _S.get("last_ex"):
                    _S["last_ex"] = repr(ex)
                    _log(f"install deferred: {ex!r}")
        return mod
    builtins.__import__ = _hook

# ---------------------------------------------------------------------------------------------------------------------------
# 2026-11-25 hook_adapt: adaptive MTP draft length (verify 2 or 3 drafts per cycle), exact (target verification unchanged).
# Vehicle: vLLM's adaptive-verification trimming (speculative_config enable_adaptive_verification=true, needs
# use_local_argmax_reduction=false): the scheduler keeps scheduling 3 draft placeholders, the runner trims the verify window
# on device (exact 1-request FULL graphs for T = 1..4, dense_varlen_decode_shapes) and the scheduler rolls back unverified
# placeholders. Upstream's cost-model budget (get_num_tokens, from one-cycle-STALE confidences) is replaced by the policy below;
# its startup cost profiling (dummy runs up to 8192 tokens through the split hook) is skipped. Fused multi-step draft decode
# is disabled so the drafter loop is per step from Python and draft step 3 can be skipped.
# Signal q_i = top-1 probability of draft i (sigmoid of the acceptance estimator's log-odds feature, raw, not calibrated).
# Run-time modes (req file /out/drt_adapt.req, one line; result in drt_adapt.done; counters in drt_adapt.stat):
#   "fixed 3" | "fixed 2"   always verify 3 | 2 drafts ("fixed 2" also skips draft step 3 = MTP-2 inside an MTP-3 boot)
#   "pre THR"               after draft step 2 (one scalar GPU->CPU sync): continue to draft 3 and verify 3 iff q1*q2 >= THR,
#                           else stop drafting and verify 2 (FRESH signal, saves the draft step and the verify token)
#   "post THR"              draft 3 always; verify 3 iff q1*q2*q3 >= THR (one sync in get_num_tokens; FRESH; verify saving only)
#   "presync 3"             always 3, but with the pre-mode sync (measures the sync cost)
# Per-cycle log (ring, dumped into drt_adapt.ring.npy with the stat): q1 q2 q3 of the graded window, num_sampled, num_rejected,
# mode id, verified k -> offline threshold / oracle analysis.
if os.environ.get("HF_SPLIT", "0") == "1" and os.environ.get("HF_SPLIT_ADAPT", "0") == "1" and not getattr(_bi, "_hf_adapt_loaded", False):
    _bi._hf_adapt_loaded = True
    import builtins as _ab
    import json as _aj
    import sys as _as
    import time as _at
    _AD_REQ = os.environ.get("HF_SPLIT_ADAPT_REQ", "/out/drt_adapt.req")
    _AD_STAT = _AD_REQ.replace(".req", ".stat")
    _AD_NOFUSE = os.environ.get("HF_SPLIT_ADAPT_NOFUSE", "1") == "1"
    _AD_RING = int(os.environ.get("HF_SPLIT_ADAPT_RING", "150000"))
    _AD = {"mode": "fixed", "thr": 3.0, "next_k": None, "last_k": 3, "spec": None, "st": {}, "ncalls": 0,
           "ring": None, "ring_meta": [], "ring_n": 0, "patched": set(), "modes": {}}

    def _ad_log(m):
        print(f"[hf-adapt] {m}", flush=True)

    def _ad_key():
        return f"{_AD['mode']} {_AD['thr']:g}"

    def _ad_stat():
        return _AD["st"].setdefault(_ad_key(), {"steps": 0, "k2": 0, "k3": 0, "other": 0, "sync_ms": 0.0, "prod_sum": 0.0, "prod_n": 0,
                                                 "draft3_skipped": 0})

    def _ad_dump(ring=False):
        try:
            with open(_AD_STAT + ".tmp", "w") as f:
                _aj.dump({"mode": _ad_key(), "ncalls": _AD["ncalls"], "ring_n": _AD["ring_n"], "modes": _AD["modes"], "st": _AD["st"]}, f)
            os.replace(_AD_STAT + ".tmp", _AD_STAT)
            if ring and _AD["ring"] is not None and _AD["ring_n"]:
                import numpy as np
                n = min(_AD["ring_n"], _AD_RING)
                r = _AD["ring"][:n].float().cpu().numpy()
                meta = np.array(_AD["ring_meta"][-n:], dtype=np.float32).reshape(-1, 2)
                m = min(len(r), len(meta))
                np.save(_AD_REQ.replace(".req", ".ring.npy"), np.concatenate([r[:m], meta[:m]], axis=1))
        except Exception as ex:  # noqa: BLE001
            _ad_log(f"dump failed: {ex!r}")

    def _ad_poll():
        if not os.path.exists(_AD_REQ):
            return
        try:
            v = open(_AD_REQ).read().split()
            mode, thr = v[0], float(v[1])
            assert mode in ("fixed", "pre", "post", "presync"), mode
            if mode in ("fixed", "presync"):
                assert thr in (2.0, 3.0), thr
            _ad_dump(ring=True)
            _AD["mode"], _AD["thr"], _AD["next_k"] = mode, thr, None
            _AD["modes"].setdefault(_ad_key(), len(_AD["modes"]) + 1)
            msg = f"mode {_ad_key()} (id {_AD['modes'][_ad_key()]})"
        except Exception as ex:  # noqa: BLE001
            msg = f"adapt request FAILED: {ex!r}"
        _ad_log(msg)
        with open(_AD_REQ.replace(".req", ".done"), "w") as f:
            f.write(msg + "\n")
        os.remove(_AD_REQ)

    def _ad_q(spec, slot_t, n):
        """product of the top-1 probabilities of drafts 1..n of one request (sync)."""
        import torch
        est = spec.acceptance_estimator
        f = est.features.index_select(0, slot_t)[0, :n].float()
        return float(torch.sigmoid(f).prod().item())

    def _ad_patch_ar(mod):
        AR = mod.AutoRegressiveSpeculator
        orig_cfg = AR._configure_fused_multi_step_decode

        def _configure_fused_multi_step_decode(self, _o=orig_cfg):
            _o(self)
            if _AD_NOFUSE and self.use_fused_multi_step_decode:
                self.use_fused_multi_step_decode = False
                _ad_log("fused multi-step draft decode disabled (per-step draft graphs; draft step 3 skippable)")
        AR._configure_fused_multi_step_decode = _configure_fused_multi_step_decode
        CG, bsm = mod.CUDAGraphMode, mod.build_slot_mappings_by_layer

        def _multi_step_decode(self, num_reqs, skip_attn, batch_desc, num_tokens_across_dp, seq_lens_cpu_upper_bound,
                               num_speculative_tokens=None):
            import torch
            if num_speculative_tokens is None:
                num_speculative_tokens = self.num_speculative_steps
            _AD["spec"] = self
            positions = self.input_buffers.positions[:num_reqs]
            query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
            idx_mapping = self.idx_mapping[:num_reqs]
            live = (not skip_attn and num_reqs == 1 and num_speculative_tokens == 3 and self.acceptance_estimator is not None
                    and not torch.cuda.is_current_stream_capturing())
            attn_metadata = None
            slot_mappings_by_layer = None
            for step in range(1, num_speculative_tokens):
                if step == 2 and live and _AD["mode"] in ("pre", "presync", "fixed"):
                    st = _ad_stat()
                    if _AD["mode"] == "fixed":
                        k = int(_AD["thr"])
                    else:
                        t0 = _at.perf_counter()
                        p = _ad_q(self, idx_mapping[:1].long(), 2)
                        st["sync_ms"] += 1e3 * (_at.perf_counter() - t0); st["prod_sum"] += p; st["prod_n"] += 1
                        k = 3 if (_AD["mode"] == "presync" or p >= _AD["thr"]) else 2
                    _AD["next_k"] = k
                    if k == 2:
                        st["draft3_skipped"] += 1
                        break
                if not skip_attn and (self.advance_draft_positions or step == 1):
                    slot_mappings = self.block_tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, batch_desc.num_tokens)
                    slot_mappings_by_layer = bsm(slot_mappings, self.kv_cache_config)
                    attn_metadata = self._build_uniform_attn_metadata(num_reqs=num_reqs, batch_desc=batch_desc, num_query_per_req=1,
                                                                      seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound, step=step)
                self.current_draft_step.fill_(step)
                if batch_desc.cg_mode == CG.FULL:
                    assert self.decode_cudagraph_manager is not None
                    self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    self._generate_draft(num_reqs, batch_desc.num_tokens, attn_metadata, slot_mappings_by_layer,
                                         num_tokens_across_dp=num_tokens_across_dp, cudagraph_runtime_mode=batch_desc.cg_mode)
        AR._multi_step_decode = _multi_step_decode
        _ad_log("AutoRegressiveSpeculator patched (per-step drafter loop with the draft-3 decision)")

    def _ad_patch_av(mod):
        AV = mod.AdaptiveVerificationManager

        def profile_costs(self, run_dummy, step_timing, capture_sizes, full_batch_shapes):
            import numpy as np
            self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0
            self.cost_tables = (np.zeros(self.req_states.max_num_reqs + 1), np.ones(self.req_states.max_num_batched_tokens + 1))
            _ad_log(f"cost profiling skipped (policy replaced); captured token counts {list(capture_sizes)}, full shapes {list(full_batch_shapes)}")
        AV.profile_costs = profile_costs

        def get_num_tokens(self, num_tokens_per_req, draft_tokens):
            _ad_poll()
            _AD["ncalls"] += 1
            req_ids = list(num_tokens_per_req)
            sched = [len(draft_tokens.get(r, ())) for r in req_ids]
            non_draft = {r: int(num_tokens_per_req[r]) - d for r, d in zip(req_ids, sched)}
            total = sum(sched)
            st = _ad_stat(); st["steps"] += 1
            budget = total
            if len(req_ids) == 1 and total == 3:
                mode = _AD["mode"]
                if mode == "post":
                    spec = _AD["spec"]
                    import torch
                    slot = self.req_states.req_id_to_index[req_ids[0]]
                    t0 = _at.perf_counter()
                    p = _ad_q(spec, torch.tensor([slot], device=spec.device), 3) if spec is not None else 1.0
                    st["sync_ms"] += 1e3 * (_at.perf_counter() - t0); st["prod_sum"] += p; st["prod_n"] += 1
                    k = 3 if p >= _AD["thr"] else 2
                else:
                    k = _AD["next_k"] if _AD["next_k"] is not None else (int(_AD["thr"]) if mode == "fixed" else 3)
                budget = k
                st["k2" if k == 2 else "k3"] += 1
            else:
                st["other"] += 1
            _AD["next_k"] = None
            budget = min(budget, max(0, self._max_total_logits - len(req_ids) * self.num_bonus_tokens))
            _AD["last_k"] = budget
            self._batch_budget = ({r: d for r, d in zip(req_ids, sched)}, non_draft, budget)
            if _AD["ncalls"] % 256 == 0:
                _ad_dump()
            return sum(non_draft.values()) + budget
        AV.get_num_tokens = get_num_tokens
        _ad_log("AdaptiveVerificationManager patched (threshold policy, no cost profiling)")

    def _ad_patch_est(mod):
        E = mod.OnlineAcceptanceEstimator
        orig_step = E.step

        def step(self, idx_mapping, num_sampled, num_rejected, _o=orig_step):
            import torch
            try:
                if idx_mapping.shape[0] == 1 and not torch.cuda.is_current_stream_capturing() and _AD_RING > 0:
                    if _AD["ring"] is None:
                        _AD["ring"] = torch.zeros(_AD_RING, 5, dtype=torch.float32, device=self.device)
                    i = _AD["ring_n"] % _AD_RING
                    row = _AD["ring"][i]
                    row[:3].copy_(torch.sigmoid(self.features.index_select(0, idx_mapping[:1].long())[0, :3].float()))
                    row[3:4].copy_(num_sampled[:1].float()); row[4:5].copy_(num_rejected[:1].float())
                    _AD["ring_n"] += 1
                    _AD["ring_meta"].append((_AD["modes"].get(_ad_key(), 0), _AD["last_k"]))
                    if len(_AD["ring_meta"]) > 2 * _AD_RING:
                        del _AD["ring_meta"][:_AD_RING]
            except Exception as ex:  # noqa: BLE001
                if not _AD.get("ring_err"):
                    _AD["ring_err"] = True; _ad_log(f"ring disabled: {ex!r}")
            return _o(self, idx_mapping, num_sampled, num_rejected)
        E.step = step
        _ad_log("OnlineAcceptanceEstimator.step patched (per-cycle ring)")

    _AD_MODS = {"vllm.v1.worker.gpu.spec_decode.autoregressive.speculator": _ad_patch_ar,
                "vllm.v1.worker.gpu.spec_decode.adaptive_verification": _ad_patch_av,
                "vllm.v1.worker.gpu.spec_decode.acceptance_estimator": _ad_patch_est}
    _ad_orig_import = _ab.__import__

    def _ad_hook(name, *a, **k):
        mod = _ad_orig_import(name, *a, **k)
        if len(_AD["patched"]) < len(_AD_MODS) and name.startswith("vllm"):
            for mn, fn in _AD_MODS.items():
                if mn not in _AD["patched"] and mn in _as.modules:
                    m = _as.modules[mn]
                    if fn is _ad_patch_ar and not hasattr(m, "AutoRegressiveSpeculator"):
                        continue
                    if fn is _ad_patch_av and not hasattr(m, "AdaptiveVerificationManager"):
                        continue
                    if fn is _ad_patch_est and not hasattr(m, "OnlineAcceptanceEstimator"):
                        continue
                    _AD["patched"].add(mn)
                    try:
                        fn(m)
                    except Exception as ex:  # noqa: BLE001
                        _ad_log(f"patch {mn} FAILED: {ex!r}")
        return mod
    _ab.__import__ = _ad_hook
