#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate scorer (phase 1). Same arithmetic as bench/dualrt/compare_q8.py (KL(ref||run) full vocab, dNLL, same top-1)
plus: kld64 = KL over the reference's top-64 ids + one tail bucket (a lower bound on the full KL), pref_top1 (reference top-1
probability, for conf-flips), lp_tgt (run log-prob of the target), and a per-run top-64 store (~0.5 KB/row):
cand log-probs at the reference top-64 ids, cand tail log-mass, cand own top-64 ids + log-probs.
  ref mode:    score_gate.py ref REF.kld CAPDIR CHUNK_IDS(csv) OUT_PREFIX
  direct mode: score_gate.py direct REFCAPDIR CAPDIR TOKENS.json OUT_PREFIX   (long docs: KL(clean||cand) on the same rows)
Writes OUT_PREFIX_pertoken.npz, OUT_PREFIX_top64.npz, OUT_PREFIX.json"""
import glob, hashlib, json, os, sys
import numpy as np
K = 64

def rows_stats(lp_ref, lp, tgt):
    n = lp_ref.shape[0]; ar = np.arange(n)
    p_ref = np.where(lp_ref > -16.0, np.exp(lp_ref), 0.0)
    kld = (p_ref * (lp_ref - lp)).sum(1)
    dnll = -lp[ar, tgt] + lp_ref[ar, tgt]
    same = (lp_ref.argmax(1) == lp.argmax(1)).astype(np.int8)
    rid = np.argpartition(-lp_ref, K, axis=1)[:, :K]
    lr, lc = np.take_along_axis(lp_ref, rid, 1), np.take_along_axis(lp, rid, 1)
    pr, pc = np.exp(lr), np.exp(lc)
    tr = np.clip(1 - pr.sum(1), 1e-12, 1); tc = np.clip(1 - pc.sum(1), 1e-12, 1)
    kld64 = (pr * (lr - lc)).sum(1) + tr * (np.log(tr) - np.log(tc))
    cid = np.argpartition(-lp, K, axis=1)[:, :K]
    extra = {}
    for KK in (256, 1024):   # 2026-11-28: top-64 lost 4 % of KL on the first run; measure how K moves the truncation error
        r2 = np.argpartition(-lp_ref, KK, axis=1)[:, :KK]; l2, c2 = np.take_along_axis(lp_ref, r2, 1), np.take_along_axis(lp, r2, 1)
        p2, q2 = np.exp(l2), np.exp(c2); t2 = np.clip(1 - p2.sum(1), 1e-12, 1); u2 = np.clip(1 - q2.sum(1), 1e-12, 1)
        extra[f"kld{KK}"] = ((p2 * (l2 - c2)).sum(1) + t2 * (np.log(t2) - np.log(u2))).astype(np.float32)
    return dict(kld=kld.astype(np.float32), kld64=kld64.astype(np.float32), dnll=dnll.astype(np.float32), same=same,
                pref_top1=np.exp(lp_ref.max(1)).astype(np.float32), lp_tgt=lp[ar, tgt].astype(np.float32), **extra), \
           dict(ref_ids=rid.astype(np.int32), cand_lp_at_ref=lc.astype(np.float16), cand_tail_log=np.log(tc).astype(np.float32),
                cand_ids=cid.astype(np.int32), cand_lp=np.take_along_axis(lp, cid, 1).astype(np.float16))

def norm(a):
    a = a.astype(np.float32); m = a.max(1, keepdims=True); return a - (m + np.log(np.exp(a - m).sum(1, keepdims=True)))

def main():
    mode = sys.argv[1]; acc, top = {}, {}
    def add(d, t):
        for k, v in d.items(): acc.setdefault(k, []).append(v)
        for k, v in t.items(): top.setdefault(k, []).append(v)
    if mode == "ref":
        sys.path.insert(0, "/h/src"); from control_kld import read_header
        ref, capdir, ids, outp = sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], sys.argv[5]
        f, n_ctx, n_vocab, n_chunk, toks = read_header(ref)
        nv = 2 * ((n_vocab + 1) // 2) + 4; first = n_ctx // 2; n_rec = n_ctx - 1 - first
        files = sorted(glob.glob(os.path.join(capdir, "logits_*.npy"))); assert len(files) == len(ids), (len(files), len(ids))
        BR = 1024   # 2026-11-29: row blocks (32K chunks: 16383 rows x 154880 would need ~40 GB at once)
        for c in range(n_chunk):
            if c > max(ids): break
            if c not in ids:
                f.seek(n_rec * nv * 2, 1); continue
            cap = np.load(files[ids.index(c)], mmap_mode="r")
            for r0 in range(0, n_rec, BR):
                r1 = min(n_rec, r0 + BR)
                raw = np.frombuffer(f.read((r1 - r0) * nv * 2), dtype=np.uint16).reshape(r1 - r0, nv)
                hdr = raw[:, :4].copy().view(np.float32); q = raw[:, 4:4 + n_vocab].astype(np.float32)
                lp_ref = hdr[:, 1:2] + hdr[:, 0:1] * q
                lp = np.asarray(cap[r0:r1, :n_vocab]).astype(np.float32); lp -= np.log(np.exp(lp).sum(1, keepdims=True))   # = compare_q8.py
                tgt = np.array(toks[c * n_ctx + first + 1 + r0: c * n_ctx + first + 1 + r1])
                d, t = rows_stats(lp_ref, lp, tgt); d["chunk"] = np.full(r1 - r0, c, np.int16); add(d, t)
        order = None
    else:
        rdir, capdir, tokf, outp = sys.argv[2:6]
        chunks = json.load(open(tokf))["chunks"]
        ra, rb = sorted(glob.glob(os.path.join(rdir, "logits_*.npy"))), sorted(glob.glob(os.path.join(capdir, "logits_*.npy")))
        assert len(ra) == len(rb) == len(chunks), (len(ra), len(rb), len(chunks))
        for i, (fa, fb, ch) in enumerate(zip(ra, rb, chunks)):
            a, b = np.load(fa), np.load(fb); n = len(ch); lo = n // 2; nr = a.shape[0]
            for s0 in range(0, nr, 1024):   # row blocks (memory)
                s1 = min(nr, s0 + 1024); tgt = np.array(ch[lo + 1 + s0: lo + 1 + s1])
                d, t = rows_stats(norm(a[s0:s1]), norm(b[s0:s1]), tgt); d["chunk"] = np.full(s1 - s0, i, np.int16); add(d, t)
    P = {k: np.concatenate(v) for k, v in acc.items()}; T = {k: np.concatenate(v) for k, v in top.items()}
    np.savez_compressed(outp + "_pertoken.npz", **P); np.savez_compressed(outp + "_top64.npz", **T)
    md5 = hashlib.md5(b"".join(P[k].tobytes() for k in ("kld", "dnll", "same"))).hexdigest()
    k, k64 = P["kld"].astype(np.float64), P["kld64"].astype(np.float64)
    res = {"mode": mode, "rows": int(k.size), "kld_mean": k.mean(), "kld64_mean": k64.mean(), "kld64_rel_err": float((k.mean() - k64.mean()) / max(k.mean(), 1e-12)), **{f"kld{KK}_rel_err": float((k.mean() - P[f"kld{KK}"].astype(np.float64).mean()) / max(k.mean(), 1e-12)) for KK in (256, 1024) if f"kld{KK}" in P},
           "dnll_mean": float(P["dnll"].mean()), "same_top": float(P["same"].mean()), "kld_p99": float(np.percentile(k, 99)),
           "frac_kl_gt1": float((k > 1).mean()), "conf_flip": float(1 - P["same"][P["pref_top1"] > 0.9].mean()), "md5_kld_dnll_same": md5}
    json.dump(res, open(outp + ".json", "w"), indent=1, default=float); print(json.dumps(res, default=float))

if __name__ == "__main__": main()
