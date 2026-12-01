#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Parallel O_DIRECT read benchmark (random or sequential), page-cache neutral.
import os, sys, mmap, time, random, threading, json
path = sys.argv[1]; secs = float(sys.argv[2]); out = sys.argv[3]
cfgs = [("seq",1,16),("seq",4,16),("seq",16,16),
    ("rand",1,1),("rand",8,1),("rand",32,1),
    ("rand",1,4),("rand",8,4),("rand",16,4),("rand",32,4),
    ("rand",1,12),("rand",4,12),("rand",8,12),("rand",16,12),("rand",32,12),("rand",64,12),
    ("rand",8,16),("rand",16,16),("rand",32,16),
    ("rand",16,36),("rand",32,36)]
size = os.path.getsize(path)
res = []
for mode, jobs, bsmb in cfgs:
    bs = bsmb << 20
    stop = time.time() + secs
    tot = [0]*jobs; lat = [[] for _ in range(jobs)]
    nblk = size // bs
    def w(i):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        buf = mmap.mmap(-1, bs)
        rng = random.Random(i*7919 + bsmb)
        blk = 0
        if mode == "seq":
            region = nblk // jobs; blk = region * i + rng.randrange(max(1, region//2))
        while time.time() < stop:
            if mode == "rand": blk = rng.randrange(nblk)
            t = time.perf_counter()
            n = os.preadv(fd, [buf], blk * bs)
            lat[i].append(time.perf_counter() - t)
            tot[i] += n
            if mode == "seq": blk += 1
        os.close(fd)
    ts = [threading.Thread(target=w, args=(i,)) for i in range(jobs)]
    t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; el = time.time() - t0
    L = sorted(x for l in lat for x in l)
    r = dict(mode=mode, jobs=jobs, bs_mb=bsmb, GBps=round(sum(tot)/el/1e9, 2),
             p50_ms=round(L[len(L)//2]*1e3, 2), p99_ms=round(L[int(len(L)*0.99)]*1e3, 2), n=len(L))
    print(json.dumps(r), flush=True); res.append(r)
json.dump(res, open(out, "w"), indent=1)
