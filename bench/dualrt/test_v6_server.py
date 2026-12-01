#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 v6 late lane checks (pure Python, runs on the workstation).
  test_v6.py golden HOST PORT OUT.bin            record replies of a fixed request set (v5 main lane)
  test_v6.py main   HOST PORT GOLD.bin           replay on a main lane, compare reply payload bytes with the golden
  test_v6.py late   HOST PORT GOLD.bin           replay the HFX1 requests on a late lane, compare with the golden (main-lane) bytes
  test_v6.py conc   HOST MPORT LPORT GOLD.bin N  late lane hammered (N passes) from a thread while the main lane replays; compare all
  test_v6.py lat    HOST MPORT LPORT [late|none] main-lane client RTT (us) for a decode-shaped request, with/without late load
Request set: seeded random layers / tokens (1-4, 16) / pairs / bf16 activations, reply flags 0, 4, 1|4, 3|4, 3 (busy, heartbeat,
fp32), leading 0x00 keep-alive bytes, plus dense HFD1 requests for lids from the dense pack header."""
import json, random, socket, struct, sys, threading, time
H = 4096
PACK = "/data/ws/dualrt/dense_lmh_kda32.pack"


def dense_meta():
    b = open(PACK, "rb").read(8 + 64 * 32)
    assert b[:4] == b"HFDP"
    n = struct.unpack("<I", b[4:8])[0]
    return {struct.unpack("<I", b[8 + i * 32:12 + i * 32])[0]: struct.unpack("<4I", b[8 + i * 32:24 + i * 32]) for i in range(n)}


def bf16(v):
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    return (u >> 16) & 0xFFFF


def requests(seed=20261126, n=240):
    rnd = random.Random(seed); out = []
    dm = dense_meta(); lids = sorted(dm)
    flagset = [4, 0, 5, 7, 3]
    for i in range(n):
        if i % 12 == 11:   # dense request
            lid = lids[rnd.randrange(len(lids))]; _, fmt, N, K = dm[lid]; T = rnd.choice([1, 2, 4])
            x = struct.pack(f"<{T * K}H", *[bf16(rnd.gauss(0, 0.7)) for _ in range(T * K)])
            fl = rnd.choice([0, 1, 3])
            out.append(("D", struct.pack("<I4H", 0x31444648, lid, T, fl, 0) + x, T, N)); continue
        L = rnd.randrange(43); T = rnd.choice([1, 2, 3, 4, 4, 4, 16]); fl = flagset[i % len(flagset)]
        pairs = []
        for t in range(T):
            k = rnd.randint(1, 8) if T <= 4 else rnd.randint(1, 4)
            for e in rnd.sample(range(288), k):
                pairs.append(struct.pack("<HHf", t, e, rnd.uniform(0.01, 0.4)))
        rnd.shuffle(pairs)
        if T > 4 and len(pairs) > 128: pairs = pairs[:128]
        x = struct.pack(f"<{T * H}H", *[bf16(rnd.gauss(0, 0.5)) for _ in range(T * H)])
        lead = b"\x00" * rnd.choice([0, 0, 1, 3])
        out.append(("X", lead + struct.pack("<I4H", 0x31584648, L, T, len(pairs), fl) + b"".join(pairs) + x, T, fl))
    return out


def readn(c, n):
    b = bytearray()
    while len(b) < n:
        k = c.recv(n - len(b))
        if not k: raise EOFError
        b += k
    return bytes(b)


def roundtrip(c, r):
    kind, msg, T, aux = r
    c.sendall(msg)
    b = readn(c, 1)
    while b == b"\x00": b = readn(c, 1)
    rest = readn(c, 11); m = b + rest[:3]
    t, st, us = struct.unpack("<HHI", rest[3:11])
    if kind == "D":
        assert m == b"HFE1", m
        return st, us, readn(c, T * aux * 2)
    assert m == b"HFY1", m
    return st, us, readn(c, T * H * (4 if aux & 4 else 2))


def conn(host, port):
    c = socket.create_connection((host, port), timeout=60); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return c


def save(path, reps):
    with open(path, "wb") as f:
        for st, us, y in reps: f.write(struct.pack("<II", st, len(y))); f.write(y)


def load(path):
    out = []
    with open(path, "rb") as f:
        while (h := f.read(8)):
            st, n = struct.unpack("<II", h); out.append((st, f.read(n)))
    return out


def main():
    mode = sys.argv[1]; host = sys.argv[2]; R = requests()
    if mode == "golden":
        c = conn(host, int(sys.argv[3])); reps = [roundtrip(c, r) for r in R]; c.close()
        save(sys.argv[4], reps); print(json.dumps({"golden": len(reps), "status_nonzero": sum(1 for s, _, _ in reps if s)})); return
    if mode == "main":
        G = load(sys.argv[4]); c = conn(host, int(sys.argv[3])); bad = []
        for i, r in enumerate(R):
            st, us, y = roundtrip(c, r)
            if (st, y) != G[i]: bad.append(i)
        print(json.dumps({"mode": "main", "n": len(R), "mismatch": len(bad), "first_bad": bad[:5], "ok": not bad})); return
    if mode == "late":
        G = load(sys.argv[4]); c = conn(host, int(sys.argv[3])); bad = []; n = 0
        for i, r in enumerate(R):
            if r[0] != "X": continue
            st, us, y = roundtrip(c, r); n += 1
            if (st, y) != G[i]: bad.append(i)
        print(json.dumps({"mode": "late", "n": n, "mismatch": len(bad), "first_bad": bad[:5], "ok": not bad})); return
    if mode == "conc":
        G = load(sys.argv[5]); passes = int(sys.argv[6]); lbad = []; ln = [0]; stop = [False]
        def hammer():
            c = conn(host, int(sys.argv[4]))
            for p in range(passes):
                for i, r in enumerate(R):
                    if r[0] != "X" or r[2] > 4: continue
                    st, us, y = roundtrip(c, r); ln[0] += 1
                    if (st, y) != G[i]: lbad.append(i)
            c.close()
        th = threading.Thread(target=hammer); th.start()
        c = conn(host, int(sys.argv[3])); bad = []; rounds = 0
        while th.is_alive() or rounds == 0:
            for i, r in enumerate(R):
                st, us, y = roundtrip(c, r)
                if (st, y) != G[i]: bad.append(i)
            rounds += 1
        th.join(); c.close()
        print(json.dumps({"mode": "conc", "main_passes": rounds, "main_mismatch": len(bad), "late_requests": ln[0], "late_mismatch": len(lbad),
                          "ok": not bad and not lbad and ln[0] > 0})); return
    if mode == "lat":
        load_on = len(sys.argv) > 5 and sys.argv[5] == "late"
        rq = [r for r in R if r[0] == "X" and r[2] == 4 and (r[3] & 4)][:20]
        stop = [False]; ln = [0]
        def hammer():
            c = conn(host, int(sys.argv[4]))
            while not stop[0]:
                for r in rq:
                    roundtrip(c, r); ln[0] += 1
            c.close()
        th = threading.Thread(target=hammer)
        if load_on: th.start(); time.sleep(0.5)
        c = conn(host, int(sys.argv[3])); rt = []; sv = []
        for p in range(15):
            for r in rq:
                t0 = time.perf_counter(); st, us, y = roundtrip(c, r); rt.append(1e6 * (time.perf_counter() - t0)); sv.append(us)
                time.sleep(0.0007)   # leave a gap like the GPU does between layers
        stop[0] = True
        if load_on: th.join()
        c.close(); rt.sort(); sv.sort()
        print(json.dumps({"mode": "lat", "late_load": load_on, "n": len(rt), "rtt_us_med": round(rt[len(rt) // 2]), "rtt_us_p90": round(rt[int(len(rt) * .9)]),
                          "server_us_med": sv[len(sv) // 2], "late_requests_meanwhile": ln[0]})); return


main()
