#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate phase 1 calibration + verdicts (re-runnable after any stage; missing inputs are reported, not fatal).
  gate_calib.py FO      (host without numpy: re-executes itself in local/hf-spark-native:1)
Writes FO/report.md, FO/layout_glm53flash.json, FO/calib.json."""
import glob, hashlib, json, math, os, subprocess, sys, zlib
try:
    import numpy as np
except ImportError:
    H = "/data/heteroflash/repo"
    os.execvp("docker", ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{H}:{H}", "--entrypoint", "python3",
                         "local/hf-spark-native:1", "-I", os.path.abspath(__file__)] + sys.argv[1:])
FO = sys.argv[1]; H = "/data/heteroflash/repo"; RS = f"{H}/results"; RUNS = f"{FO}/runs"
R = 1023; NCH = 41; DOM = ["writing_chat", "knowledge_qa", "math", "code", "multilingual", "instruction_following", "long_context"]
DOM = DOM + ["long32"]
def dom_of(c):   # v1 chunks 0-40, v2 ext chunks 41-83 (6 per domain, long_context 7), 32K docs 100+
    return min(c // 6, 6) if c < 41 else (min((c - 41) // 6, 6) if c < 84 else 7)
S14 = [d * 6 + o for d in range(7) for o in (0, 3)]; S7 = list(range(0, 41, 6))
HIST = {"ref": "2026-11-26-toolval/q_tvq_ref", "refK": "2026-11-24-gpuopt/q_gqf_ref", "L32": "2026-11-25-late/q_lqf_L32",
        "L46": "2026-11-26-toolval/q_tvq_L46", "k8": "2026-11-24-diag/q_dg4_top8", "k6L2": "2026-11-26-gpuq/q_gpqf_k6L2",
        "ref_1124": "2026-11-24-gpuopt/q_gqf_final", "refK_1123": "2026-11-23-trunc/q_tqf_ref"}
GATED = ["kl", "dnll", "p99", "f1"]; REP = ["top1", "conf_flip", "kld64", "worst"]
out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))
def ld(p):
    d = np.load(p); return {k: d[k] for k in d.files}
def hist(name):
    p = f"{RS}/{HIST[name]}_pertoken.npz"
    if not os.path.exists(p): return None
    d = ld(p); d["chunk"] = np.repeat(np.arange(NCH), R).astype(np.int16); return d
def run(tag, name):
    p = f"{RUNS}/{tag}_{name}_pertoken.npz"
    return ld(p) if os.path.exists(p) else None
def rows(d, ids):
    m = np.isin(d["chunk"], ids); return {k: v[m] for k, v in d.items()}
def md5(d): return hashlib.md5(b"".join(np.ascontiguousarray(d[k]).tobytes() for k in ("kld", "dnll", "same"))).hexdigest()
def met(d, ids=None):
    k = d["kld"].astype(np.float64); ch = d["chunk"]
    dm = {}
    for c in np.unique(ch): dm.setdefault(dom_of(int(c)), []).append(k[ch == c])
    dom = {DOM[i]: float(np.concatenate(v).mean()) for i, v in sorted(dm.items())}
    o = dict(kl=k.mean(), dnll=d["dnll"].astype(np.float64).mean(), top1=d["same"].astype(np.float64).mean(), p99=np.percentile(k, 99),
             f1=(k > 1).mean(), worst=max(dom.values()), dom=dom)
    if "kld64" in d: o["kld64"] = d["kld64"].astype(np.float64).mean()
    if "pref_top1" in d:
        cf = d["pref_top1"] > 0.9; o["conf_flip"] = float(1 - d["same"][cf].mean())
    return o
def chunk_index(d):
    ch = d["chunk"]; u = np.unique(ch); return u, [np.where(ch == c)[0] for c in u]
def paired(c, b, B=1000, seed=0):
    """stratified chunk bootstrap of cand - base (same rows), SE corrected by sqrt(n_d/(n_d-1)) (few chunks per stratum)."""
    assert c["kld"].size == b["kld"].size and np.array_equal(c["chunk"], b["chunk"])
    u, ix = chunk_index(c); doms = np.array([dom_of(int(x)) for x in u]); rng = np.random.default_rng(seed)
    mc, mb = met(c), met(b); keys = [k for k in GATED + REP if k in mc and k in mb]
    D = {k: [] for k in keys}
    strata = [np.where(doms == j)[0] for j in sorted(set(doms.tolist()))]
    nd = np.mean([len(s) for s in strata]); corr = math.sqrt(nd / (nd - 1)) if nd > 1 else float("inf")
    for _ in range(B):
        pick = np.concatenate([rng.choice(s, len(s)) for s in strata]); r = np.concatenate([ix[i] for i in pick])
        cc = {k: v[r] for k, v in c.items()}; bb = {k: v[r] for k, v in b.items()}
        # bootstrap rows keep their chunk ids (duplicates allowed) -> per-domain means stay defined
        a1, a2 = met(cc), met(bb)
        for k in keys: D[k].append(a1[k] - a2[k])
    se = {k: float(np.std(D[k]) * corr) for k in keys}
    dl = {k: float(mc[k] - mb[k]) for k in keys}
    iid = {}
    for k, f in (("kl", "kld"), ("dnll", "dnll"), ("top1", "same")):
        x = c[f].astype(np.float64) - b[f].astype(np.float64); iid[k] = float(x.std() / math.sqrt(x.size))
    sign = {"top1": -1}
    z = {k: (sign.get(k, 1) * dl[k] / se[k]) if se[k] > 0 else (0.0 if dl[k] == 0 else float("inf") * np.sign(dl[k])) for k in keys}
    pd = {}
    for dn in mc["dom"]:
        pd[dn] = mc["dom"][dn] - mb["dom"][dn]
    return dict(cand=mc, base=mb, delta=dl, se=se, z=z, iid=iid, dom_delta=pd, identical=md5(c) == md5(b), corr=corr)
def fmt(x, n=4):
    return "-" if x is None else (f"{x:+.{n}f}" if isinstance(x, float) else str(x))
C = {"inputs": {}, "identity": [], "kg": [], "faults": [], "lb": []}
# ---------------------------------------------------------------- Tier 0 identity: re-captures vs stored historical arrays
P("# Gate phase 1 calibration report (auto-generated by bench/gate/gate_calib.py; re-run after every stage)\n")
P("## 1. Tier 0: re-capture identity (S14 rows; md5 over kld, dnll, same)")
P("| this run | stored array (date, boot) | md5 this | md5 stored | identical |"); P("|---|---|---|---|---|")
for tag, name, hn in [("ga1", "ref", "ref"), ("ga1", "refK", "refK"), ("ga1", "L32", "L32"), ("ga1", "L46", "L46"), ("ga1", "k8", "k8"),
                      ("gf1", "ref", "ref"), ("ga1", "ref", "ref_1124")]:
    a, h = run(tag, name), hist(hn)
    if a is None or h is None: P(f"| {tag} {name} | {HIST[hn]} | (missing) | | |"); continue
    hs = rows(h, S14); ok = md5(a) == md5(hs); C["identity"].append([tag, name, HIST[hn], ok])
    note = " (expected: stored 11-24 dg4 ran the original kernels, before gpuopt; this run uses opt 0 1 3 0; dKL %+.5f, same top-1 %.3f)" % (a["kld"].mean() - hs["kld"].mean(), (a["same"] == hs["same"]).mean()) if (name == "k8" and not ok) else ""
    P(f"| {tag} {name} | {HIST[hn]} | {md5(a)[:8]} | {md5(hs)[:8]} | {'yes' if ok else '**NO**'}{note} |")
a, b = run("ga1", "ref"), run("gf1", "ref")
if a is not None and b is not None:
    ok = md5(a) == md5(b); C["identity"].append(["gf1", "ref", "ga1 ref (other boot, max-model-len 16448 vs 8192)", ok])
    P(f"| gf1 ref (max-model-len 16448) | ga1 ref (8192), separate boot | {md5(b)[:8]} | {md5(a)[:8]} | {'yes' if ok else '**NO**'} |")
for h1, h2 in (("ref", "ref_1124"), ("refK", "refK_1123")):
    x, y = hist(h1), hist(h2)
    if x is not None and y is not None: P(f"| (stored) {HIST[h1]} | {HIST[h2]} (full 41) | {md5(x)[:8]} | {md5(y)[:8]} | {'yes' if md5(x) == md5(y) else 'NO'} |")
# ---------------------------------------------------------------- known-good pairs
P("\n## 2. Known-good variants (should not flag): paired vs same-boot base, S14 (14 chunks, 2 per domain)")
KG = [("ga1", "refK", "ref", "all gpuopt kernels -> original (0 3 3 3 vs 0 1 3 0)"), ("ga1", "kvb3", "ref", "kv_b absorb MXFP8 rgemv -> original"),
      ("ga1", "nvg3", "ref", "nvg NVFP4 rgemv -> original"), ("ga1", "tierP", "ref", "tier kernel serial -> parallel"),
      ("ga1", "L32s", "L32", "late lane off vs on (L32)"), ("ga1", "L46s", "L46", "late lane off vs on (L46)"),
      ("ga1", "smk_none2", "smk_none", "1-chunk repeat (same boot)"), ("gf1", "ref", "ga1:ref", "re-boot + max-model-len 16448 vs 8192")]
P("| variant | base | identical | dKL (z) | dNLL (z) | dp99 (z) | dfrac>1 (z) | dtop1 (z) | |z|max | iid SE KL | boot SE KL |"); P("|---|---|---|---|---|---|---|---|---|---|---|")
for tag, cn, bn, what in KG:
    c = run(tag, cn); bt, bnn = (bn.split(":") if ":" in bn else (tag, bn)); b = run(bt, bnn)
    if c is None or b is None: P(f"| {what} | {bn} | (missing) |||||||||"); continue
    if c["kld"].size != b["kld"].size: continue
    r = paired(c, b); zmax = max(abs(r["z"][k]) for k in GATED if np.isfinite(r["z"][k])) if not r["identical"] else 0.0
    C["kg"].append(dict(what=what, cand=f"{tag}:{cn}", base=bn, identical=r["identical"], delta=r["delta"], se=r["se"], z=r["z"], iid=r["iid"], zmax=zmax))
    P(f"| {what} | {bn} | {'yes' if r['identical'] else 'no'} | " + " | ".join(f"{fmt(r['delta'][k], 5)} ({r['z'][k]:+.1f})" for k in ["kl", "dnll", "p99", "f1", "top1"]) +
      f" | {zmax:.1f} | {r['iid']['kl']:.5f} | {r['se']['kl']:.5f} |")
# full-tier known-good (historical): kernels on/off on 41 chunks
x, y = hist("ref"), hist("refK")
if x is not None and y is not None:
    r = paired(x, y); C["kg_full"] = dict(delta=r["delta"], se=r["se"], z=r["z"])
    P(f"\nFull 41-chunk known-good (stored 11-24 gqf: final kernels vs original): " + ", ".join(f"d{k} {r['delta'][k]:+.5f} (z {r['z'][k]:+.1f})" for k in GATED + ["top1"]))
nkg = len([k for k in C["kg"] if not k["identical"]]); nfl = sum(1 for k in C["kg"] if k["zmax"] > 3)
ub = lambda k, n: 1 - 0.05 ** (1 / n) if k == 0 and n else None
P(f"\nFalse alarms (any gated |z| > 3): {nfl} of {len(C['kg'])} known-good S14 pairs ({nkg} not bit-identical; {len(C['kg']) - nkg} bit-identical => trivially 0)."
  + (f" One-sided 95 % upper bound on the per-pair false-alarm rate: {ub(nfl, nkg):.2f} (n = {nkg} non-identical pairs)." if nkg and nfl == 0 else ""))
# ---------------------------------------------------------------- injected faults (S14, vs gf1 ref)
def stats_hits(tag, name):
    p = f"{RUNS}/{tag}_{name}_stats1.json"
    try: return json.load(open(p)).get("fault")
    except Exception: return None
P("\n## 3. Injected faults on the incumbent (top-4), S14, paired vs the same-boot clean pass (gf1 ref)")
P("z > 3 = flagged (one-sided worse; a 'too good' change shows as negative z and is flagged by the |z| > 3 no-op rule). S7 column = the old 7-chunk smoke tier on the same rows (iid SE x sub_inflate 3.0).")
P("| fault | valid (hits, not identical) | dKL | z KL | z dNLL | z p99 | z frac>1 | z top1 | dKL64 | dworst | conf-flip d | S7 z KL | first signal |"); P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
base = run("gf1", "ref")
FAULTS = [f"f_{c}_{s}" for c, ss in (("scale", ("0.01", "0.05", "0.2")), ("drop", ("1", "8", "42")), ("router", ("0.02", "0.1", "0.5")),
          ("pos", ("1", "16", "256")), ("mask", ("1", "4", "64")), ("kv", ("0.05", "0.2", "1.0")), ("num", ("5", "3", "1"))) for s in ss] + ["f_tok1", "f_tok2", "f_tok3"]
for fn in FAULTS:
    c = run("gf1", fn)
    if c is None or base is None: P(f"| {fn} | (not run yet) ||||||||||||"); continue
    r = paired(c, base); hits = stats_hits("gf1", fn)
    hn = sum((hits or {}).get("hits", {}).values()) if hits else None
    valid = (not r["identical"]) and (fn.startswith("f_tok") or (hn or 0) > 0)
    s7 = {k: v for k, v in rows(c, S7).items()}; b7 = rows(base, S7)
    x = s7["kld"].astype(np.float64) - b7["kld"].astype(np.float64); z7 = x.mean() / (3.0 * x.std() / math.sqrt(x.size)) if x.std() > 0 else 0.0
    zz = r["z"]; flagged = [k for k in GATED if abs(zz[k]) > 3]
    first = ("KL" if abs(zz["kl"]) > 3 else (",".join(flagged) if flagged else ("top1" if abs(zz["top1"]) > 3 else "none")))
    C["faults"].append(dict(fault=fn, valid=valid, hits=hn, identical=r["identical"], delta=r["delta"], z=zz, se=r["se"], iid=r["iid"], z_s7=z7, flagged=flagged))
    P(f"| {fn} | {'yes' if valid else '**no**'} ({hn}) | {r['delta']['kl']:+.5f} | {zz['kl']:+.1f} | {zz['dnll']:+.1f} | {zz['p99']:+.1f} | {zz['f1']:+.1f} | {zz['top1']:+.1f} | "
      f"{r['delta'].get('kld64', 0):+.5f} | {r['delta']['worst']:+.4f} | {r['delta'].get('conf_flip', 0):+.4f} | {z7:+.1f} | {first} |")
# ---------------------------------------------------------------- 16K docs (direct KL vs the clean 16K pass of the same boot)
P("\n## 4. 16K-token documents (no Q8 reference: direct KL(clean || fault) on rows 8192..16382 of 2 docs; sparse selection active past ~8K)")
P("| pass | identical to clean | direct KL | KL64 | dNLL vs clean | top-1 agree | p99 | rows |"); P("|---|---|---|---|---|---|---|---|")
for tg, fn in [("gf1", "lb_clean"), ("gf1", "lb_clean2")] + [("gf1", f"lb_{c}_{s}") for c, ss in (("pos", ("1", "16", "256")), ("mask", ("1", "4", "64")), ("kv", ("0.05", "0.2", "1.0"))) for s in ss] \
        + [("gl1", n) for n in ("lb_r1", "lb_r2", "lb_r3", "lb_rkv", "lb_r4")]:
    c = run(tg, fn); fn = f"{tg} {fn}"
    if c is None: P(f"| {fn} | (not run yet) |||||||"); continue
    k = c["kld"].astype(np.float64); ident = bool(np.all(k == 0) and np.all(c["same"] == 1))
    C["lb"].append(dict(name=fn, kl=k.mean(), identical=ident, dnll=float(c["dnll"].mean()), top1=float(c["same"].mean())))
    P(f"| {fn} | {'yes' if ident else 'no'} | {k.mean():.5f} | {c['kld64'].mean():.5f} | {c['dnll'].mean():+.5f} | {c['same'].mean():.4f} | {np.percentile(k, 99):.4f} | {k.size} |")
# ---------------------------------------------------------------- scorer: top-64 + tail vs full vocab
P("\n## 5. Top-64 + tail store vs full-vocab KL (old set, every S14 run)")
errs = []
for j in sorted(glob.glob(f"{RUNS}/g*_*.json")):
    if j.endswith(("_stats0.json", "_stats1.json")) or "capture_rows" in j: continue
    try: o = json.load(open(j))
    except Exception: continue
    if o.get("mode") == "ref" and o.get("kld_mean", 0) > 0: errs.append((os.path.basename(j)[:-5], o["kld_mean"], o["kld64_mean"], o["kld64_rel_err"], o.get("kld256_rel_err"), o.get("kld1024_rel_err")))
if errs:
    re_ = [e[3] for e in errs]; P(f"{len(errs)} runs: KL64 / KL = {1 - max(re_):.5f} .. {1 - min(re_):.5f} (relative truncation error max {max(re_) * 100:.3f} %, "
      f"i.e. {max(e[1] - e[2] for e in errs):.6f} nats at most; the requirement was < 1 % of the 0.10 bar = 0.001).")
    C["kld64_rel_err_max"] = max(re_)
    for i, KK in ((4, 256), (5, 1024)):
        v = [e[i] for e in errs if e[i] is not None]
        if v: P(f"top-{KK} + tail: relative truncation error median {np.median(v) * 100:.2f} %, max {max(v) * 100:.2f} % ({len(v)} runs)."); C[f"kld{KK}_rel_err_max"] = max(v)
    P("Per-run top-64 stores (runs/*_top64.npz: cand log-probs at the reference top-64 ids, tail mass, own top-64) are written for every run.")
# ---------------------------------------------------------------- calibrated constants
P("\n## 6. Calibrated constants (GLM-5.3-Flash, q_eval_balanced_v1, Q8_0 proxy reference)")
L = dict(rows_per_chunk=R, n_chunks=NCH, domain_of_chunk=[dom_of(c) for c in range(NCH)], domains=DOM, subset=S7, subset14=S14, bar_kl=0.10, bar_dom=0.15)
inc = hist("ref")
def boot_abs(d, B=500, seed=1):
    u, ix = chunk_index(d); doms = np.array([dom_of(int(x)) for x in u]); rng = np.random.default_rng(seed); v = []
    strata = [np.where(doms == j)[0] for j in sorted(set(doms.tolist()))]; nd = np.mean([len(s) for s in strata])
    for _ in range(B):
        r = np.concatenate([ix[i] for i in np.concatenate([rng.choice(s, len(s)) for s in strata])]); v.append(d["kld"][r].astype(np.float64).mean())
    return float(np.std(v) * math.sqrt(nd / (nd - 1)))
absse = {}
for n in ("ref", "L32", "L46", "k6L2", "k8"):
    h = hist(n)
    if h is not None: absse[n] = (float(h["kld"].mean()), boot_abs(h))
if absse:
    P("Absolute-KL SE (stratified chunk bootstrap, corrected for 5-6 chunks/stratum): " + ", ".join(f"{n} {v[0]:.4f} +- {v[1]:.4f}" for n, v in absse.items()))
    L["band_kl"] = round(absse.get("L32", absse.get("ref"))[1], 4)
rat = [k["se"]["kl"] / k["iid"]["kl"] for k in C["kg"] + C["faults"] if not k.get("identical") and k["iid"]["kl"] > 0 and k["se"]["kl"] > 0]
if rat:
    L["s14_se_over_iid_allpairs_incl_faults"] = [round(float(np.median(rat)), 2), round(float(max(rat)), 2)]
    P(f"S14 paired SE / iid-token SE: median {np.median(rat):.2f}, max {max(rat):.2f} (n = {len(rat)} pairs) -> design effect for any iid-SE shortcut.")
L["sub_inflate"] = 3.0
if inc is not None:
    for nm, ids in (("c_sub", S7), ("c_sub14", S14)):
        L[nm] = round(float(inc["kld"].mean() / rows(inc, ids)["kld"].mean()), 3)
    P(f"Full/subset KL of the incumbent: S7 c = {L['c_sub']}, S14 c = {L['c_sub14']}.")
# thresholds: per signal max(3 SE, 1.5 x largest |delta| over non-identical known-good S14 pairs)
TH = {}
kgn = [k for k in C["kg"] if not k["identical"]]
for sgl in GATED + ["top1"]:
    ses = [k["se"][sgl] for k in C["kg"] if not k.get("identical") and sgl in k["se"] and np.isfinite(k["se"][sgl])]   # null pairs only
    kgd = max([abs(k["delta"][sgl]) for k in kgn] or [0.0])
    if ses: TH[sgl] = dict(se_median=float(np.median(ses)), kg_max_abs_delta=kgd, threshold_abs=float(max(3 * np.median(ses), 1.5 * kgd)))
if TH:
    P("\nS14 change thresholds (decision rule fixed before results: max(3 x median paired SE of the known-good pairs, 1.5 x largest known-good |delta|)):")
    P("| signal | median paired SE (S14) | largest known-good abs delta | threshold (abs delta) |"); P("|---|---|---|---|")
    for s, v in TH.items(): P(f"| {s} | {v['se_median']:.5f} | {v['kg_max_abs_delta']:.5f} | {v['threshold_abs']:.5f} |")
    L["s14_threshold_abs"] = {s: round(v["threshold_abs"], 6) for s, v in TH.items()}
# detection curve summary: per class, smallest strength flagged by each signal
if C["faults"]:
    P("\nDetection summary (S14, z > 3 or |z| > 3 for 'too good'): per fault class, which strengths each gated signal catches")
    P("| class | strengths run | KL | dNLL | p99 | frac>1 | top-1 | S7 (old smoke) KL |"); P("|---|---|---|---|---|---|---|---|")
    cls = {}
    for f in C["faults"]: cls.setdefault(f["fault"].split("_")[1] if not f["fault"].startswith("f_tok") else "tok", []).append(f)
    for c, fs in cls.items():
        cell = lambda k: ",".join(f["fault"].split("_")[-1] for f in fs if f["valid"] and abs(f["z"][k]) > 3) or "none"
        P(f"| {c} | {', '.join(f['fault'].split('_')[-1] + ('' if f['valid'] else ' (invalid)') for f in fs)} | {cell('kl')} | {cell('dnll')} | {cell('p99')} | {cell('f1')} | {cell('top1')} | "
          f"{','.join(f['fault'].split('_')[-1] for f in fs if f['valid'] and abs(f['z_s7']) > 3) or 'none'} |")
    va = [f for f in C["faults"] if f["valid"]]
    if TH:
        P("\nDetection with the calibrated absolute thresholds (|delta| > threshold, either direction), per fault:")
        P("| fault | " + " | ".join(TH) + " | any |"); P("|---|" + "---|" * (len(TH) + 1))
        for f in C["faults"]:
            hit = [s_ for s_ in TH if abs(f["delta"].get(s_, 0)) > TH[s_]["threshold_abs"]]; f["flag_abs"] = hit
            P(f"| {f['fault']} | " + " | ".join(f"{f['delta'].get(s_, 0):+.5f}{' **x**' if s_ in hit else ''}" for s_ in TH) + f" | {'yes' if hit else 'no'} |")
        kgh = [k["what"] for k in C["kg"] if any(abs(k["delta"].get(s_, 0)) > TH[s_]["threshold_abs"] for s_ in TH)]
        P(f"Known-good pairs over a threshold: {len(kgh)} / {len(C['kg'])} ({', '.join(kgh) or 'none'}). Faults caught: {sum(1 for f in va if f.get('flag_abs'))} / {len(va)}.")
    P(f"\nMutation score (valid faults flagged by any gated signal at S14): {sum(1 for f in va if f['flagged'])} / {len(va)}; by mean KL alone: {sum(1 for f in va if abs(f['z']['kl']) > 3)} / {len(va)}; "
      f"tails/dNLL add: {', '.join(f['fault'] for f in va if f['flagged'] and abs(f['z']['kl']) <= 3) or 'none'}.")
# ---------------------------------------------------------------- Tier B: generation smoke
def gen_stats(p):
    if not os.path.exists(p): return None
    E = [json.loads(l) for l in open(p) if l.startswith("{")]
    if len(E) < 32: return None
    z = [len(zlib.compress(e["text"].encode(), 9)) / len(e["text"].encode()) for e in E if len(e["text"]) > 300]
    return dict(n=len(E), E=E, degen=float(np.mean(np.array(z) < 0.12)) if z else 0.0, zmed=float(np.median(z)) if z else None,
                acc1=float(np.mean([e["per_pos_accept"][0] for e in E if e.get("drafts")])) if any(e.get("drafts") for e in E) else None,
                toks=float(np.mean([e["tokens"] for e in E])), stop=sum(1 for e in E if e.get("finish") == "stop"))
P("\n## 7. Tier B1 generation smoke (32 prompts, 256 tokens, MTP-3, spec boot gg1)")
G = {n: gen_stats(f"{RUNS}/gg1_{n}_gen.jsonl") for n in ["ref", "ref_pc", "ref2", "L32", "L46", "k8", "k2", "g_temp0.3", "g_temp0.7", "g_temp1.5", "g_raw", "g_eos"]}
gr = G.get("ref")
if gr:
    P("| point | degen frac (<0.12) | zlib median | accept pos1 | vs ref | mean tokens | vs ref | finish=stop | identical texts vs ref | rule B1 |"); P("|---|---|---|---|---|---|---|---|---|---|")
    for n, g in G.items():
        if not g: P(f"| {n} | (not run) |||||||||"); continue
        same = sum(1 for a, b in zip(g["E"], gr["E"]) if a["text"] == b["text"])
        ar = g["acc1"] / gr["acc1"] if g["acc1"] and gr["acc1"] else None; lr = g["toks"] / gr["toks"]
        fail = g["degen"] > 0.15 or (ar is not None and ar < 0.9) or not 0.9 <= lr <= 1.1
        C.setdefault("gen", {})[n] = dict(degen=g["degen"], acc_ratio=ar, len_ratio=lr, same=same, fail=fail)
        P(f"| {n} | {g['degen']:.3f} | {g['zmed']:.3f} | {fmt(g['acc1'], 3)} | {fmt(ar, 3)} | {g['toks']:.1f} | {lr:.3f} | {g['stop']} | {same}/32 | {'FAIL' if fail else 'pass'} |")
    P("Historical: the 5 adapt/trim bug runs (11-25) had degen 0.34-0.82 and accept1 0.0-0.06 (framework 3.5): the MTP-path fault class at gross strength.")
# ---------------------------------------------------------------- Tier B2 tool-eval
def tool_pts(d):
    p = f"{d}/benchmark_results.tool-eval/progress.jsonl"
    if not os.path.exists(p): return None
    o = {}
    for l in open(p):
        try: e = json.loads(l)
        except ValueError: continue
        if e.get("event") == "scenario_result": o[e["scenario_id"]] = e["points"]
    return o or None
def tpair(a, b):
    ids = sorted(set(a) & set(b)); d = np.array([a[x] - b[x] for x in ids], float); se = float(np.sqrt(d.var(ddof=1) * d.size)) if d.size > 1 else float("inf")
    return dict(n=len(ids), a=int(sum(a[x] for x in ids)), b=int(sum(b[x] for x in ids)), delta=float(d.sum()), disc=int((d != 0).sum()), se=se, z=float(d.sum() / se) if se else 0.0)
P("\n## 8. Tier B2 tool-eval-bench (92 scenarios x 2 points, seed 42, temperature 0)")
TE = {n: tool_pts(f"{FO}/tooleval_{n}") for n in ["ref_p4a", "ref_p4b", "ref_p1", "L32", "L46", "k8", "k2"]}
TE["ref_1126"] = tool_pts(f"{RS}/2026-11-26-toolval/tooleval_ref"); TE["L32_1126"] = tool_pts(f"{RS}/2026-11-26-toolval/tooleval_L32")
P("| run | vs | points | vs points | delta | discordant | paired SE | z |"); P("|---|---|---|---|---|---|---|---|")
for a, b in [("ref_p4b", "ref_p4a"), ("ref_p1", "ref_p4a"), ("ref_1126", "ref_p4a"), ("L32", "ref_p4a"), ("L46", "ref_p4a"), ("k8", "ref_p4a"), ("k2", "ref_p4a"), ("L32_1126", "ref_1126")]:
    if TE.get(a) and TE.get(b):
        t = tpair(TE[a], TE[b]); C.setdefault("tool", {})[f"{a}-{b}"] = t
        P(f"| {a} | {b} | {t['a']} | {t['b']} | {t['delta']:+.0f} | {t['disc']} | {t['se']:.1f} | {t['z']:+.2f} |")
# ---------------------------------------------------------------- Tier B3 task anchoring
def task_res(pt, k):
    p = f"{RUNS}/gg2_{pt}_{k}{'_exec' if k == 'humaneval' else ''}.jsonl"
    if not os.path.exists(p): return None
    o = {}
    for l in open(p):
        try: e = json.loads(l); o[e["id"]] = bool(e["ok"])
        except Exception: pass
    return o or None
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n; return min(1.0, 2 * p)
P("\n## 9. Tier B3 task anchoring (paired vs ref; ref2 = same config again = self-flip floor)")
KLP = {n: absse[n][0] for n in absse}
k2s = run("ga1", "k2")
if k2s is not None and "c_sub14" in L: KLP["k2"] = float(k2s["kld"].mean() * L["c_sub14"])
P("| point | full KL vs Q8 | task | acc | ref acc | flips (ref ok -> wrong / wrong -> ok) | flip rate | McNemar p | paired bootstrap 95 % CI of d acc |"); P("|---|---|---|---|---|---|---|---|---|")
for pt in ["ref2", "k8", "L46", "L32", "k2"]:
    for k in ["gsm8k", "humaneval", "ifeval", "longkv"]:
        a, b = task_res(pt, k), task_res("ref", k)
        if not a or not b: continue
        ids = sorted(set(a) & set(b)); x = np.array([a[i] for i in ids]); y = np.array([b[i] for i in ids])
        b10, b01 = int((y & ~x).sum()), int((~y & x).sum()); rng = np.random.default_rng(0)
        bs = [float((x[s].mean() - y[s].mean())) for s in (rng.integers(0, len(ids), len(ids)) for _ in range(2000))]
        C.setdefault("tasks", []).append(dict(point=pt, task=k, kl=KLP.get(pt if pt != "ref2" else "ref"), acc=float(x.mean()), ref=float(y.mean()), lost=b10, gained=b01,
                                              flip=(b10 + b01) / len(ids), p=mcnemar(b10, b01), n=len(ids), ci_lo=float(np.percentile(bs, 2.5))))
        P(f"| {pt} | {fmt(KLP.get(pt if pt != 'ref2' else 'ref'), 4)} | {k} | {x.mean():.3f} | {y.mean():.3f} | {b10} / {b01} | {(b10 + b01) / len(ids):.3f} | {mcnemar(b10, b01):.3f} | "
          f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] |")
if C.get("tasks"):
    tt = [t for t in C["tasks"] if t["point"] != "ref2" and t["kl"] is not None]
    if len(tt) >= 4:
        xs = np.array([t["kl"] for t in tt]); ys = np.array([t["flip"] for t in tt]); r = np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys)))[0, 1]
        P(f"\nKL vs flip rate across points x tasks: Spearman {r:.2f} (n = {len(tt)}); self-flip floor (ref2 vs ref): "
          + ", ".join(f"{t['task']} {t['flip']:.3f}" for t in C["tasks"] if t["point"] == "ref2"))
# ---------------------------------------------------------------- verdicts for the current operating points (full 41 chunks, stored arrays)
P("\n## 10. Verdicts: current operating points (full 41-chunk Tier F on the stored per-token arrays + Tier B from this run)")
band = L.get("band_kl", 0.0055)
healthy = [h for h in (hist(n) for n in ("ref", "refK", "L46", "k8", "k6L2")) if h is not None]
pk = [float(np.percentile(h["kld"], 99) / h["kld"].mean()) for h in healthy]
L["p99_over_kl_band"] = [round(min(pk) * 0.95, 2), round(max(pk) * 1.05, 2)] if pk else [10.0, 14.5]
P(f"Healthy p99/KL band (stored arrays of ref, refK, L46, k8, k6L2, +-5 %): {L['p99_over_kl_band']}; margin band = 1 SE_abs = {band:.4f}; domain margin 2 SE_abs.")
OP = [("top-4 (incumbent)", "ref", "SD NVFP4-attn, 39.7-40.0 tok/s", "incumbent"), ("L32 + lane", "L32", "44.1 tok/s", "intended-worse"),
      ("L46 + lane", "L46", "38.9 tok/s", "declared-change"), ("k6L2 (FP8 attn)", "k6L2", "29.4 tok/s", "declared-change")]
toolz = {"L32": C.get("tool", {}).get("L32-ref_p4a") or C.get("tool", {}).get("L32_1126-ref_1126"), "L46": C.get("tool", {}).get("L46-ref_p4a")}
P("| point | speed | full KL | worst domain | paired dKL vs incumbent (z) | z dNLL / p99 / frac>1 | dNLL/KL vs inc | p99/KL | flags | Tier B1 gen | Tier B2 tool | rule A (info only) | VERDICT = rule B (bar - 1 SE) |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
V = {}
for lab, n, spd, decl in OP:
    h = hist(n)
    if h is None or inc is None: P(f"| {lab} | {spd} | (missing) |||||||||||"); continue
    m = met(h); r = paired(h, inc) if n != "ref" else None
    worst = max(m["dom"].items(), key=lambda kv: kv[1])
    flags = [k for k in GATED if r and r["z"][k] > 3]
    ratio = (m["dnll"] / m["kl"]) / (met(inc)["dnll"] / met(inc)["kl"]); pkr = float(m["p99"] / m["kl"])
    shape = r is not None and decl == "intended-worse" and (ratio > 1.3 or not L["p99_over_kl_band"][0] <= pkr <= L["p99_over_kl_band"][1])
    fail_abs = m["kl"] > 0.10 or worst[1] > 0.15
    unexpected = bool(flags) and decl not in ("intended-worse",)
    inband = m["kl"] > 0.10 - band or worst[1] > 0.15 - 2 * band
    g = C.get("gen", {}).get({"ref": "ref", "L32": "L32", "L46": "L46"}.get(n, "x"))
    tz = toolz.get(n); tfail = bool(tz and (tz["z"] < -2 or tz["delta"] < -10))
    gtxt = "-" if not g else ("FAIL" if g["fail"] else "pass")
    ttxt = "-" if not tz else f"{tz['delta']:+.0f} pts (z {tz['z']:+.1f}){' FAIL' if tfail else ''}"
    if fail_abs or unexpected or (g and g["fail"]) or tfail: A = "FAIL"
    elif inband or shape: A = "PASS + review flag" + (" (margin band)" if inband else "") + (" (shape)" if shape else "")
    else: A = "PASS"
    b3 = [t for t in C.get("tasks", []) if t["point"] == n]
    b3ok = None
    if b3:   # pre-registered 2026-11-29: no task with McNemar p < 0.05 and lost > gained, and CI low of d acc >= -0.05 on every task
        b3ok = all(not (t["p"] < 0.05 and t["lost"] > t["gained"]) and t["ci_lo"] >= -0.05 for t in b3) and len(b3) == 4
    if A == "FAIL": Bv = A
    elif m["kl"] > 0.10 - band:
        Bv = "FAIL (in band; B3 task evals not available)" if b3ok is None else ("PASS via B3 task evals (in band)" if b3ok else "FAIL (in band; B3 does not clear it)")
    else: Bv = "PASS + review (shape)" if shape else "PASS"
    V[n] = dict(kl=m["kl"], worst=worst, flags=flags, A=A, B=Bv, ratio=ratio, p99kl=pkr)
    dtxt = "-" if not r else f"{r['delta']['kl']:+.4f} ({r['z']['kl']:+.1f})"
    ztxt = "-" if not r else " / ".join(f"{r['z'][k]:+.1f}" for k in ("dnll", "p99", "f1"))
    P(f"| {lab} | {spd} | {m['kl']:.4f} | {worst[0]} {worst[1]:.3f} | {dtxt} | {ztxt} | {ratio:.2f} | {pkr:.1f} | {','.join(flags) or '-'} ({decl}) | {gtxt} | {ttxt} | {A} | {Bv} |")
C["verdicts"] = V
P("\nRule A = point estimate on the fixed set (status quo) with a recorded review flag in the margin band or on a shape anomaly; rule B = KL must be <= bar - 1 SE_abs"
  f" ({0.10 - band:.4f}); configs in the band need the B3 task evals (section 9) to pass. Rule B is the release rule (chosen 2026-11-29); rule A is shown for information.")
# ---------------------------------------------------------------- eval set v2 (84 chunks) + 32K block
P("\n## 11. Eval set v2 (v1 41 chunks + 43 new = 12-13 per domain) and the 32K block (2 docs, scored 16384..32766, Q8 reference)")
def v2(n, hn):
    e, h = run("gv1", "e_" + n), hist(hn)
    if e is None or h is None: return None
    e = dict(e); e["chunk"] = (e["chunk"].astype(np.int32) + 41).astype(np.int16)
    keys = ("kld", "dnll", "same"); return {k: np.concatenate([h[k], e[k]]) for k in keys} | {"chunk": np.concatenate([h["chunk"], e["chunk"]])}
V2 = {n: v2(n, n) for n in ("ref", "L32", "L46", "k8")}
if V2.get("ref") is not None:
    P("| point | v2 KL (84 chunks) | +- SE_abs | ext-only KL | worst domain (v2, >= 12 chunks) | paired dKL vs ref (z) | dworst-domain (z) | z dNLL / p99 / frac>1 | rule B verdict on v2 |")
    P("|---|---|---|---|---|---|---|---|---|")
    se_v2 = boot_abs(V2["ref"]); L["v2_band_kl_ref"] = round(se_v2, 4)
    for n, d in V2.items():
        if d is None: continue
        m = met(d); sa = boot_abs(d); r = paired(d, V2["ref"]) if n != "ref" else None
        w = max(m["dom"].items(), key=lambda kv: kv[1]); ek = run("gv1", "e_" + n)["kld"].mean()
        vb = "FAIL" if (m["kl"] > 0.10 - sa or w[1] > 0.15) else "PASS"
        C.setdefault("v2", {})[n] = dict(kl=m["kl"], se=sa, worst=w, verdict_B=vb, dz=(r["z"] if r else None))
        P(f"| {n} | {m['kl']:.4f} | {sa:.4f} | {ek:.4f} | {w[0]} {w[1]:.3f} | {'-' if not r else f'{r[chr(100)+chr(101)+chr(108)+chr(116)+chr(97)][chr(107)+chr(108)]:+.4f} ({r[chr(122)][chr(107)+chr(108)]:+.1f})'} | "
          f"{'-' if not r else f'{r[chr(100)+chr(101)+chr(108)+chr(116)+chr(97)][chr(119)+chr(111)+chr(114)+chr(115)+chr(116)]:+.4f} ({r[chr(122)][chr(119)+chr(111)+chr(114)+chr(115)+chr(116)]:+.1f})'} | "
          f"{'-' if not r else ' / '.join(f'{r[chr(122)][k]:+.1f}' for k in ('dnll', 'p99', 'f1'))} | {vb} |")
lr = run("gv1", "l_ref")
if lr is not None:
    lr = dict(lr); lr["chunk"] = (lr["chunk"].astype(np.int32) + 100).astype(np.int16)
    P("\n32K block (rows 16384..32766 of 2 docs; past ~8K tokens the selector's top-2048 x 4-token pools no longer cover the context):")
    P("| pass | KL vs Q8 | dKL vs l_ref | dNLL vs Q8 | top-1 | p99 | identical to l_ref | over the 32K repeat floor |"); P("|---|---|---|---|---|---|---|---|")
    rows32 = []
    for nm in ["l_ref", "l_ref2", "l_ref3", "l_L32", "l_L46", "l_k8"] + [f"lf_{c}_{s_}" for c, ss in (("pos", ("1", "16", "256")), ("mask", ("1", "4", "64")), ("kv", ("0.05", "0.2", "1.0"))) for s_ in ss]:
        c = run("gv1", nm)
        if c is None: P(f"| {nm} | (not run) |||||||"); continue
        rows32.append((nm, c))
    floor = max([abs(float(c["kld"].mean()) - float(lr["kld"].mean())) for nm, c in rows32 if nm in ("l_ref2", "l_ref3")] or [0.0])
    L["long32_repeat_floor_dkl"] = round(floor, 5)
    for nm, c in rows32:
        dk = float(c["kld"].mean()) - float(lr["kld"].mean()); ident = md5(c) == md5(run("gv1", "l_ref"))
        C.setdefault("long32", {})[nm] = dict(kl=float(c["kld"].mean()), dkl=dk, identical=ident)
        P(f"| {nm} | {c['kld'].mean():.4f} | {dk:+.4f} | {c['dnll'].mean():+.4f} | {c['same'].mean():.4f} | {np.percentile(c['kld'], 99):.3f} | {'yes' if ident else 'no'} | "
          f"{'-' if nm in ('l_ref', 'l_ref2', 'l_ref3') else ('yes' if abs(dk) > 1.5 * floor and abs(dk) > 0.003 else 'no')} |")
    P(f"32K repeat floor (largest |dKL| of the clean repeats vs l_ref): {floor:.5f}; detection rule: |dKL| > max(1.5 x floor, 0.003).")
L["calibrated"] = "2026-11-28 gate phase 1 (results/2026-11-28-gate/report.md)"
L["flag_z"] = 3.0
json.dump(L, open(f"{FO}/layout_glm53flash.json", "w"), indent=1)
json.dump(C, open(f"{FO}/calib.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else (bool(o) if isinstance(o, np.bool_) else str(o)))
open(f"{FO}/report.md", "w").write("\n".join(out) + "\n"); print(f"report.md written ({len(out)} lines)")
