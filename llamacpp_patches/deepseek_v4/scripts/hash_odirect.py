#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# sha256 every file under a dir with O_DIRECT reads (page-cache neutral). usage: hash_odirect.py ROOT SUBDIR OUT JOBS
import os, sys, mmap, hashlib
from concurrent.futures import ThreadPoolExecutor
root, sub, out, jobs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
BS = 16 << 20
def h(rel):
    p = os.path.join(root, rel); m = hashlib.sha256(); size = os.path.getsize(p)
    try:
        fd = os.open(p, os.O_RDONLY | os.O_DIRECT); buf = mmap.mmap(-1, BS); mv = memoryview(buf); off = 0
        while off < size:
            n = os.preadv(fd, [buf], off)
            if n <= 0: break
            m.update(mv[:n]); off += n
        os.close(fd)
        assert off == size, (p, off, size)
    except OSError:  # fall back to buffered read for odd files
        m = hashlib.sha256(open(p, "rb").read())
    return f"{m.hexdigest()}  {rel}"
files = sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(os.path.join(root, sub)) for f in fs)
with ThreadPoolExecutor(jobs) as ex: lines = list(ex.map(h, files))
open(out, "w").write("\n".join(sorted(lines, key=lambda l: l.split("  ", 1)[1])) + "\n")
print("HASH_DONE", len(lines))
