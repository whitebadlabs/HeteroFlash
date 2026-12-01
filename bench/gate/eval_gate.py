#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""Correctness gate (2026-11-26 redesign; constants calibrated 2026-11-28 by gate phase 1 on GLM-5.3-Flash, see notes/eval-gate-phase1.md).
Model- and backend-agnostic: consumes per-token arrays (kld, dnll, same; optional pref_top1) in reference-chunk order,
as written by HeteroFlash bench/dualrt/compare_q8.py with HF_PERTOKEN, plus optional behavioral artifacts.

  eval_gate.py CAND.npz INC.npz [--layout layout.json] [--chunks 0,6,..] [--c 1.28] [--policy A|B]
               [--intended-worse] [--expect-change | --expect-noop]
               [--tool CAND_progress.jsonl,INC_progress.jsonl] [--gen CAND_client.jsonl,INC_client.jsonl]

layout.json (per model/eval set): {"rows_per_chunk": 1023, "n_chunks": 41, "domain_of_chunk": [0,0,...],
  "domains": [...], "subset": [0,6,...], "bar_kl": 0.10, "bar_dom": 0.15, "band_kl": 0.0055, "sub_inflate": 3.0, "c_sub": 1.278}
Default = HeteroFlash q_eval_balanced_v1 (GLM-5.3-Flash). For a new model, band/c_sub/sub_inflate come from its calibration run.
Tiers by token layout: 41 chunks = full (Tier F); 14 chunks (layout "subset14", 2 per domain) = smoke14 (stratified chunk bootstrap,
SE x sqrt(n/(n-1)) for 2 chunks per stratum); 7 chunks = smoke7 (iid SE x sub_inflate). --policy: margin case rule A (point estimate +
review flag; information only) or B (KL <= bar - 1 SE_abs, else FAIL pending the B3 task evals; DEFAULT, chosen 2026-11-29). Optional per-token fields kld64 / pref_top1 are reported.
Exit: 0 PASS / SMOKE-PROMOTE, 1 FAIL / SMOKE-REJECT, 2 PASS-CONDITIONAL (behavioral tier / review), 3 INVESTIGATE.
numpy only."""
import sys, json, argparse, zlib, numpy as np

DEFAULT = dict(rows_per_chunk=1023, n_chunks=41, domain_of_chunk=[min(c // 6, 6) for c in range(41)],
               domains=['writing_chat', 'knowledge_qa', 'math', 'code', 'multilingual', 'instruction_following', 'long_context'],
               subset=[0, 6, 12, 18, 24, 30, 36], bar_kl=0.10, bar_dom=0.15,
               band_kl=0.0062,      # 2026-11-28 calibrated: chunk-bootstrap SE of absolute KL of L32 (0.0996), corrected sqrt(n/(n-1))
               sub_inflate=3.0,     # measured: between-chunk SE / iid-token SE of paired subset KL deltas: median 2.5, max 4.3
               c_sub=1.278,         # measured: full/subset KL of the incumbent; override with --c from the same-boot incumbent
               subset14=[d * 6 + o for d in range(7) for o in (0, 3)], c_sub14=1.121,   # 2026-11-28: full/S14 KL of the incumbent
               p99_over_kl_band=[12.19, 14.82], flag_z=3.0,   # 2026-11-28: healthy configs ref/refK/L46/k8/k6L2 +-5 %
               s14_threshold_abs=dict(kl=0.00302, dnll=0.00475, p99=0.1078, f1=0.00160, top1=0.00409))   # 2026-11-28: smoke14 flag = |delta| over these
               # (max(3 x median known-good paired SE, 1.5 x largest equal-math kernel-swap delta); z > 3 alone false-alarmed on kv_b MXFP8 -> original)
GATED = {'kl': +1, 'dnll': +1, 'p99': +1, 'f1': +1}      # top-1 reported only (Spearman -0.998 with KL; weaker in 12/15 pairs)
REPORTED = {'top1': -1}

def load(p):
    d = np.load(p); return {k: d[k].astype(np.float64) for k in d.files}

def metrics(d, rows, L, ids):
    R = L['rows_per_chunk']; k = d['kld'].reshape(-1, R)[rows]; kf = k.ravel()
    dm = np.array(L['domain_of_chunk'])[ids[rows]]
    dom = {L['domains'][i]: float(k[dm == i].mean()) for i in sorted(set(dm.tolist()))}
    out = dict(kl=kf.mean(), dnll=d['dnll'].reshape(-1, R)[rows].mean(), top1=d['same'].reshape(-1, R)[rows].mean(),
               p99=np.percentile(kf, 99), f1=(kf > 1).mean(), worst=max(dom.values()), dom=dom)
    if 'kld64' in d:
        out['kld64'] = float(d['kld64'].reshape(-1, R)[rows].mean())
    if 'pref_top1' in d:   # reference top-1 prob -> flips on confident tokens
        conf = d['pref_top1'].reshape(-1, R)[rows].ravel() > 0.9
        out['conf_flip'] = float(1 - d['same'].reshape(-1, R)[rows].ravel()[conf].mean())
    return out

def paired_se(c, i, rows, L, ids, B=1000, seed=0):
    R = L['rows_per_chunk']; keys = list(GATED) + list(REPORTED)
    dom = np.array(L['domain_of_chunk'])[ids[rows]]; nper = np.bincount(dom).max() if dom.size else 0
    if nper >= 2:                           # full / smoke14: stratified chunk bootstrap, corrected by sqrt(n/(n-1)) per stratum size
        rng = np.random.default_rng(seed); D = {k: [] for k in keys}; strata = [rows[dom == j] for j in sorted(set(dom.tolist()))]
        corr = float(np.sqrt(np.mean([len(x) for x in strata]) / (np.mean([len(x) for x in strata]) - 1)))
        for _ in range(B):
            bi = np.concatenate([rng.choice(x, len(x)) for x in strata])
            a, b = metrics(c, bi, L, ids), metrics(i, bi, L, ids)
            for k in keys: D[k].append(a[k] - b[k])
        return {k: float(np.std(D[k]) * corr) for k in keys}
    se = {}                                  # subset: one chunk per domain -> iid SE x measured inflation
    for k, m in (('kl', 'kld'), ('dnll', 'dnll'), ('top1', 'same')):
        dt = (c[m].reshape(-1, R)[rows] - i[m].reshape(-1, R)[rows]).ravel(); se[k] = L['sub_inflate'] * dt.std() / np.sqrt(dt.size)
    se['p99'] = se['f1'] = float('inf')      # tails not testable on the subset (renorm case: subset p99 z 1.9, full 7.1)
    return se

def tool_paired(pc, pi):
    def pts(p):
        o = {}
        for l in open(p):
            try: e = json.loads(l)
            except ValueError: continue
            if e.get('event') == 'scenario_result': o[e['scenario_id']] = e['points']
        return o
    a, b = pts(pc), pts(pi); ids = sorted(set(a) & set(b)); d = np.array([a[x] - b[x] for x in ids], float)
    se = float(np.sqrt(d.var(ddof=1) * d.size)) if d.size > 1 else float('inf')
    return dict(scenarios=len(ids), cand_pts=int(sum(a[x] for x in ids)), inc_pts=int(sum(b[x] for x in ids)),
                delta_pts=float(d.sum()), discordant=int((d != 0).sum()), se_pts=se, z_worse=float(-d.sum() / se) if se else 0.0)

def gen_check(gc, gi):
    def run(p):
        z, acc = [], []
        for l in open(p):
            try: e = json.loads(l)
            except ValueError: continue
            t = e.get('text')
            if isinstance(t, str) and len(t) > 300: b = t.encode(); z.append(len(zlib.compress(b, 9)) / len(b))
            if e.get('per_pos_accept'): acc.append(e['per_pos_accept'][0])
        return dict(n=len(z), degen_frac=float(np.mean(np.array(z) < 0.12)) if z else None,
                    zlib_med=float(np.median(z)) if z else None, accept1=float(np.mean(acc)) if acc else None)
    a, b = run(gc), run(gi)
    # measured on 240 healthy runs: degen_frac <= 0.08, zlib median >= 0.49; 5 adapt/trim bug runs: degen_frac 0.34-0.82
    bad = (a['degen_frac'] or 0) > 0.15 or (a['accept1'] is not None and b['accept1'] and a['accept1'] < 0.9 * b['accept1'])
    return dict(cand=a, inc=b, fail=bool(bad))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cand'); ap.add_argument('inc')
    ap.add_argument('--layout'); ap.add_argument('--chunks', default=''); ap.add_argument('--c', type=float)
    ap.add_argument('--intended-worse', action='store_true')
    g = ap.add_mutually_exclusive_group(); g.add_argument('--expect-change', action='store_true'); g.add_argument('--expect-noop', action='store_true')
    ap.add_argument('--tool', default=''); ap.add_argument('--gen', default=''); ap.add_argument('--policy', choices=['A', 'B'], default='B')   # 2026-11-29: rule B chosen as the release rule
    a = ap.parse_args(); L = dict(DEFAULT); L.update(json.load(open(a.layout)) if a.layout else {})
    if a.c: L['c_sub'] = a.c
    C, I = load(a.cand), load(a.inc); R, N = L['rows_per_chunk'], L['n_chunks']
    if C['kld'].size != I['kld'].size: sys.exit('token sets differ: refuse to compare')
    n = C['kld'].size // R
    if n == N:
        ids = np.arange(N); rows = np.array([int(x) for x in a.chunks.split(',')]) if a.chunks else np.arange(N)
    elif n == len(L['subset']):
        ids = np.array(L['subset']); rows = np.arange(n)
    elif n == len(L.get('subset14', [])):
        ids = np.array(L['subset14']); rows = np.arange(n)
    else: sys.exit('unknown token layout: %d chunks' % n)
    sub = len(rows) != N; c_est = L['c_sub14'] if n == len(L.get('subset14', [])) and n != N else L['c_sub']
    mc, mi = metrics(C, rows, L, ids), metrics(I, rows, L, ids); se = paired_se(C, I, rows, L, ids)
    allk = dict(GATED, **REPORTED)
    z = {k: allk[k] * (mc[k] - mi[k]) / se[k] if 0 < se[k] < float('inf') else 0.0 for k in allk}
    identical = all(np.array_equal(C[k], I[k]) for k in ('kld', 'dnll', 'same'))
    out = dict(tier='smoke' if sub else 'full', identical=identical, cand=mc, inc=mi,
               delta={k: mc[k] - mi[k] for k in allk}, se=se, z_worse=z)
    flags = [k for k in GATED if z[k] > L['flag_z']]; out['flags_3se'] = flags
    if n == len(L.get('subset14', [])) and n != N:   # smoke14: calibrated absolute thresholds (worse direction; both ways for --expect-noop)
        th = L['s14_threshold_abs']; sg = {'top1': -1}
        flags = [k for k in GATED if (abs(mc[k] - mi[k]) if a.expect_noop else sg.get(k, 1) * (mc[k] - mi[k])) > th[k]]; out['flags_s14_abs'] = flags
    if a.expect_change and identical:   # Tier 0 validity
        out['verdict'] = 'FAIL (validity: candidate bit-identical to incumbent although a change was expected; site inactive?)'
        print(json.dumps(out, indent=1, default=float)); sys.exit(1)
    if sub:
        est = mc['kl'] * c_est; out['est_full_kl'] = est; out['near_bar'] = bool(est > L['bar_kl'] - 0.007)
        # measured: c x subset predicts full KL with sd 0.0029, max |err| 0.0068 over 22 gate-range configs
        v = 1 if est > L['bar_kl'] + 0.01 else (3 if flags and not a.intended_worse else 0)
        out['verdict'] = {0: 'SMOKE-PROMOTE (run full tier)', 1: 'SMOKE-REJECT (est. full KL above bar)',
                          3: 'SMOKE-INVESTIGATE (unexpected >3 SE change vs incumbent)'}[v]
    else:
        fail = mc['kl'] > L['bar_kl'] or mc['worst'] > L['bar_dom']
        unexpected = bool(flags) and not a.intended_worse
        noop_broken = a.expect_noop and not identical and any(abs(z[k]) > L['flag_z'] for k in GATED)   # both ways ("too good" = leak)
        shape = a.intended_worse and mi['dnll'] > 0 and mc['kl'] > 0 and \
            (mc['dnll'] / mc['kl'] > 1.3 * mi['dnll'] / mi['kl'] or not L['p99_over_kl_band'][0] <= mc['p99'] / mc['kl'] <= L['p99_over_kl_band'][1])
        band = mc['kl'] > L['bar_kl'] - L['band_kl'] or mc['worst'] > L['bar_dom'] - 2 * L['band_kl']
        out.update(in_margin_band=bool(band), shape_review=bool(shape))
        v = 1 if (fail or unexpected or noop_broken) else (2 if (band or shape) else 0)
        if a.policy == 'B' and v == 2 and mc['kl'] > L['bar_kl'] - L['band_kl']:
            v = 1; out['policy_B'] = 'KL above bar - 1 SE_abs: FAIL unless the B3 task evals pass (rerun with their result)'

        out['verdict'] = {0: 'PASS', 1: 'FAIL', 2: 'PASS-CONDITIONAL (behavioral tier / review required)'}[v]
    if a.gen:
        gr = gen_check(*a.gen.split(',')); out['gen'] = gr
        if gr['fail']: v = 1; out['verdict'] = 'FAIL (generation smoke: degeneracy or MTP acceptance drop)'
    if a.tool:
        t = tool_paired(*a.tool.split(',')); out['tool'] = t
        cat = t['z_worse'] > 2.0 or t['delta_pts'] < -10          # catastrophic-only guard (paired SE 3-5 points of 184)
        if cat: v = 1; out['verdict'] = 'FAIL (behavioral: tool-eval)'
        elif v == 2 and not out.get('shape_review') and t['delta_pts'] >= -5:
            v = 0; out['verdict'] = 'PASS (margin band; behavioral tier shows no catastrophic loss; policy decision recorded)'
    print(json.dumps(out, indent=1, default=float)); sys.exit(v)

if __name__ == '__main__': main()
