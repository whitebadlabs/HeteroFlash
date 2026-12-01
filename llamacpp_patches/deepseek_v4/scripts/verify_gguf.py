#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Verify the full V4-Pro GGUF: tensor count, data size vs file size, and a few routed-expert slices (incl. deep layers)
# byte-equal to a fresh repack of the safetensors source. Run memory-capped.
import json, os, sys, random
sys.path.insert(0, "/data/dsv4/llama.cpp-conv/gguf-py"); sys.path.insert(0, "/data/dsv4/llama.cpp-conv")
import numpy as np, torch
from gguf import GGUFReader
from safetensors import safe_open
from conversion.base import ModelBase
G = sys.argv[1]; SRC = "/data/models/deepseek-v4-pro"
r = GGUFReader(G)
n = len(r.tensors); end = max(t.data_offset + t.n_bytes for t in r.tensors)
print("tensors", n, "file", os.path.getsize(G), "data_end", end, "arch", bytes(r.fields["general.architecture"].parts[-1]).decode())
by = {t.name: t for t in r.tensors}
wm = json.load(open(f"{SRC}/model.safetensors.index.json"))["weight_map"]
proj = {"ffn_gate_exps": "w1", "ffn_down_exps": "w2", "ffn_up_exps": "w3"}
random.seed(0); ok = 0
for il, gname, eid in [(0, "ffn_gate_exps", 0), (30, "ffn_down_exps", 191), (60, "ffn_up_exps", 383), (60, "ffn_gate_exps", random.randrange(384)), (45, "ffn_down_exps", random.randrange(384))]:
    t = by[f"blk.{il}.{gname}.weight"]
    per = t.n_bytes // 384
    got = np.asarray(t.data).reshape(-1).view(np.uint8)[eid*per:(eid+1)*per]
    wn = f"layers.{il}.ffn.experts.{eid}.{proj[gname]}.weight"; sn = wn[:-6] + "scale"
    with safe_open(f"{SRC}/{wm[wn]}", "pt") as f: w = f.get_tensor(wn)
    with safe_open(f"{SRC}/{wm[sn]}", "pt") as f: s = f.get_tensor(sn)
    ref = ModelBase.repack_mxfp4_blocks(w, s).reshape(-1).view(np.uint8)
    eq = ref.size == got.size and np.array_equal(ref, got); ok += eq
    print(f"blk.{il}.{gname} expert {eid}: {per} B, equal={eq}")
print("VERIFY_GGUF", "OK" if ok == 5 and n == 1894 and end <= os.path.getsize(G) else "FAIL")
