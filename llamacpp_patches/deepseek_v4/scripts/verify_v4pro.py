#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Verify every downloaded file of DeepSeek-V4-Pro-0813 against the HF API (size; sha256 for LFS files) using O_DIRECT reads.
import os, sys, mmap, hashlib, json
from concurrent.futures import ThreadPoolExecutor
import huggingface_hub as h
REV = "72e1d3230f6c080a530b0a1d46f8eb4602340597"; root = "/data/models/deepseek-v4-pro"
fs = [f for f in h.HfApi().list_repo_tree("deepseek-ai/DeepSeek-V4-Pro-0813", revision=REV, recursive=True, expand=True) if hasattr(f, "size")]
only = set(sys.argv[1:])
if only: fs = [f for f in fs if f.path in only]
BS = 16 << 20
def chk(f):
    p = os.path.join(root, f.path)
    if not os.path.exists(p): return (f.path, "MISSING")
    if os.path.getsize(p) != f.size: return (f.path, f"SIZE {os.path.getsize(p)} != {f.size}")
    want = f.lfs.sha256 if f.lfs else None
    m = hashlib.sha256()
    if want:
        fd = os.open(p, os.O_RDONLY | os.O_DIRECT); buf = mmap.mmap(-1, BS); mv = memoryview(buf); off = 0
        while off < f.size:
            n = os.preadv(fd, [buf], off); m.update(mv[:n]); off += n
        os.close(fd)
        return (f.path, "OK" if m.hexdigest() == want else f"SHA {m.hexdigest()} != {want}")
    return (f.path, "OK(size)")
with ThreadPoolExecutor(4) as ex: res = list(ex.map(chk, fs))
bad = [r for r in res if not r[1].startswith("OK")]
json.dump(res, open("/data/dsv4/logs/dl_verify" + ("_partial" if only else "") + ".json", "w"), indent=0)
print("files", len(res), "bad", len(bad), bad[:10]); print("VERIFY_OK" if not bad else "VERIFY_FAIL")
