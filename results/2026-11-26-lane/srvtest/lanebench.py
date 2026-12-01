#!/usr/bin/env python3
"""2026-11-26: chunked late-lane compute vs the monolithic main-lane path for the same late-shaped request (server-reported us).
  lanebench.py HOST MPORT LPORT [NPAIRS ...]   main connection kept in busy-poll mode (flag bit0) as in production; T = 4 tokens."""
import json, random, socket, statistics, struct, sys, time
H = 4096
def bf16(v):
    return (struct.unpack("<I", struct.pack("<f", v))[0] >> 16) & 0xFFFF
def readn(c, n):
    b = bytearray()
    while len(b) < n:
        k = c.recv(n - len(b))
        if not k: raise EOFError
        b += k
    return bytes(b)
def rt(c, msg, T):
    c.sendall(msg); b = readn(c, 1)
    while b == b"\x00": b = readn(c, 1)
    rest = readn(c, 11); _, st, us = struct.unpack("<HHI", rest[3:11]); readn(c, T * H * 4); return us
def conn(p):
    c = socket.create_connection((sys.argv[1], p)); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return c
rnd = random.Random(7); T = 4
x = struct.pack(f"<{T * H}H", *[bf16(rnd.gauss(0, 0.5)) for _ in range(T * H)])
def req(np_, L, fl):
    ex = rnd.sample(range(288), np_)
    pairs = b"".join(struct.pack("<HHf", i % T, e, 0.05) for i, e in enumerate(ex))
    return struct.pack("<I4H", 0x31584648, L, T, np_, fl) + pairs + x
cm, cl = conn(int(sys.argv[2])), conn(int(sys.argv[3]))
rt(cm, req(4, 10, 1 | 4), T)    # busy-poll mode on the main connection (production spin path)
out = {}
for np_ in [int(v) for v in sys.argv[4:]] or [6, 13]:
    m, l = [], []
    for i in range(300):
        L = rnd.randrange(42)
        r = req(np_, L, 1 | 4); m.append(rt(cm, r, T)); time.sleep(0.0005)
        r = req(np_, L, 4); l.append(rt(cl, r, T)); time.sleep(0.0005)
    m, l = m[20:], l[20:]
    out[np_] = {"main_us_med": statistics.median(m), "lane_us_med": statistics.median(l), "lane_over_main": round(statistics.median(l) / statistics.median(m), 3),
                "main_p90": sorted(m)[int(.9 * len(m))], "lane_p90": sorted(l)[int(.9 * len(l))]}
print(json.dumps(out))
