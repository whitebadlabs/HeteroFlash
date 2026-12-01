#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# G4 part 1: expert-usage skew of V4-Pro's 3 hash-routed layers (expert ids = tid2eid[token id]).
import json, struct, subprocess, sys, collections
import numpy as np
from tokenizers import Tokenizer
REV = "72e1d3230f6c080a530b0a1d46f8eb4602340597"
BASE = f"https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/resolve/{REV}/"
ref = "/data/dsv4/ref"
wm = json.load(open(f"{ref}/model.safetensors.index.json"))["weight_map"]
def fetch(name):
    url = BASE + wm[name]
    n = struct.unpack("<Q", subprocess.run(["curl", "-sfL", "-r", "0-7", url], capture_output=True, check=True).stdout)[0]
    hdr = json.loads(subprocess.run(["curl", "-sfL", "-r", f"8-{7+n}", url], capture_output=True, check=True).stdout)
    t = hdr[name]; a, b = t["data_offsets"]
    raw = subprocess.run(["curl", "-sfL", "-r", f"{8+n+a}-{8+n+b-1}", url], capture_output=True, check=True).stdout
    dt = {"I64": np.int64, "I32": np.int32, "I16": np.int16, "U8": np.uint8, "I8": np.int8}[t["dtype"]]
    return np.frombuffer(raw, dtype=dt).reshape(t["shape"]), t["dtype"]
tok = Tokenizer.from_file(f"{ref}/tokenizer.json")
texts = [json.loads(l)["text"] for l in open("/data/ws/ecorr-more/prompts_v1.jsonl")]
texts.append(open("/data/ws/prompts/longctx_corpus.txt").read())
ids = np.concatenate([np.array(tok.encode(t).ids) for t in texts])
print("tokens", len(ids))
out = {"tokens": int(len(ids))}
W = 4  # MTP-3 verify window
for L in range(3):
    t2e, dt = fetch(f"layers.{L}.ffn.gate.tid2eid")
    e = t2e[ids]  # [T, 6]
    cnt = np.bincount(e.ravel(), minlength=384)
    s = np.sort(cnt)[::-1]; cum = np.cumsum(s) / s.sum()
    cov = {f"{p}%": round(float(cum[int(384*p/100)-1]), 3) for p in (10, 18, 25, 35, 44, 50)}
    # union of experts per W-token window vs W*6
    T = len(ids) // W * W
    u = np.mean([len(set(e[i:i+W].ravel())) for i in range(0, T, W)])
    out[f"L{L}"] = dict(dtype=dt, shape=list(t2e.shape), coverage_by_top_experts=cov, union_per_4tok=round(float(u), 2),
                        experts_used=int((cnt > 0).sum()))
    print(L, out[f"L{L}"], flush=True)
json.dump(out, open("/data/dsv4/logs/g4_hash_layers.json", "w"), indent=1)
