#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Build a truncated (first N layers) DeepSeek-V4-Pro-0813 model dir for routing traces: symlinks to the downloaded shards,
# filtered index, patched config. Tensors from shards not yet downloaded are range-fetched from HF into extra.safetensors.
import json, os, struct, subprocess, sys
N = int(sys.argv[1]); out = sys.argv[2]
SRC = "/data/models/deepseek-v4-pro"; REF = "/data/dsv4/ref"
REV = "72e1d3230f6c080a530b0a1d46f8eb4602340597"
BASE = f"https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/resolve/{REV}/"
os.makedirs(out, exist_ok=True)
wm = json.load(open(f"{REF}/model.safetensors.index.json"))["weight_map"]
keep = {k: v for k, v in wm.items() if not k.startswith(("layers.", "mtp.")) or (k.startswith("layers.") and int(k.split(".")[1]) < N)}
missing = sorted({v for v in keep.values() if not os.path.exists(f"{SRC}/{v}")})
extra = {}
for shard in missing:
    names = [k for k, v in keep.items() if v == shard]
    url = BASE + shard
    n = struct.unpack("<Q", subprocess.run(["curl", "-sfL", "-r", "0-7", url], capture_output=True, check=True).stdout)[0]
    hdr = json.loads(subprocess.run(["curl", "-sfL", "-r", f"8-{7+n}", url], capture_output=True, check=True).stdout)
    for k in names:
        a, b = hdr[k]["data_offsets"]
        raw = subprocess.run(["curl", "-sfL", "-r", f"{8+n+a}-{8+n+b-1}", url], capture_output=True, check=True).stdout
        assert len(raw) == b - a, k
        extra[k] = (hdr[k]["dtype"], hdr[k]["shape"], raw)
        print("fetched", k, hdr[k]["dtype"], hdr[k]["shape"], len(raw), flush=True)
if extra:
    meta, off, blobs = {}, 0, []
    for k, (dt, sh, raw) in extra.items():
        meta[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}; off += len(raw); blobs.append(raw)
    h = json.dumps(meta).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    with open(f"{out}/extra.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(x) for x in blobs]
    for k in extra: keep[k] = "extra.safetensors"
for shard in sorted({v for v in keep.values()} - {"extra.safetensors"}):
    dst = f"{out}/{shard}"
    if not os.path.lexists(dst): os.symlink(f"{SRC}/{shard}", dst)
json.dump({"metadata": {}, "weight_map": keep}, open(f"{out}/model.safetensors.index.json", "w"))
cfg = json.load(open(f"{REF}/config.json"))
cfg["num_hidden_layers"] = N; cfg["compress_ratios"] = cfg["compress_ratios"][:N]; cfg["num_nextn_predict_layers"] = 0
for k in [k for k in cfg if k.startswith("dspark")]: del cfg[k]
json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
for f in ["tokenizer.json", "tokenizer_config.json", "generation_config.json"]:
    if not os.path.lexists(f"{out}/{f}"): os.symlink(f"{REF}/{f}", f"{out}/{f}")
print("TRUNC_OK", N, len(keep), "tensors; fetched", len(extra))
