#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-24 gpuopt go2 (per-point medians of the 3 rounds): per-item verdicts from the speed boots (go2a kvb/eh formats, nvg off; go2b nvg on; go2c b12x
exhaustive autotune, no rgemv sites) and the 7-chunk KL boots (gq1 kvb, gq2 nvg). Go rule per item: >= 1 ms/cycle saved;
lossy items need subset KL increase <= 0.003 vs the same-boot ref (eh is draft-only: acceptance instead, committed/cycle
drop <= 0.03). Cross-boot reference: go1 tier (opt[0] 1) mean ms/cycle. Prints JSON; --env prints the final boot env."""
import json, sys, os
FO = "/data/heteroflash/repo/results/2026-11-24-gpuopt"
def J(f):
    try: return json.load(open(os.path.join(FO, f)))
    except Exception: return None
go1 = [J(f"go1_tier_r{r}_waits.json") for r in (1, 2, 3)]
import statistics as _st
go1_ms = _st.median(w["ms_per_cycle_incl_prefill"] for w in go1); go1_c = _st.median(w["committed_per_cycle"] for w in go1)
A, B, C = J("go2a_summary.json") or {}, J("go2b_summary.json") or {}, J("go2c_summary.json") or {}
# 2026-11-24: medians, not means (go2a k1e0 r2 had a one-off 84.5 ms round; go1 ref r2 81.4 the same kind of outlier)
import statistics
for S in (A, B, C):
    for v in S.values():
        v["mean_ms"] = statistics.median(v["ms_per_cycle"]); v["mean_committed"] = statistics.median(v["committed"]); v["mean_tok_s"] = statistics.median(v["tok_s"])
def kl(tag, n):
    j = J(f"q_{tag}_{n}_vs_q8_bal.json"); return None if j is None else j.get("_overall", j).get("kld_mean")
out = {"go1_tier_ms": round(go1_ms, 2), "go1_tier_committed": round(go1_c, 3), "items": {}}
# kvb (opt[1]): 0 BF16 rgemv (lossless), 1 MXFP8, 2 NVFP4; ms from go2a k{f}e0 vs go1 tier (cross-boot)
ref1 = kl("gq1", "ref"); best = None
for f in (0, 1, 2):
    p = A.get(f"k{f}e0"); k = kl("gq1", f"kvb{f}")
    if p is None or k is None or ref1 is None: continue
    saved = go1_ms - p["mean_ms"]; dk = k - ref1
    ok = saved >= 1.0 and dk <= 0.003
    out["items"][f"kvb{f}"] = {"ms": p["mean_ms"], "committed": p["mean_committed"], "tok_s": p["mean_tok_s"], "saved_vs_go1": round(saved, 2), "kl_sub": round(k, 4), "dkl_sub": round(dk, 4), "go": ok}
kvb_ok = [(int(n[3]), v["ms"], v["dkl_sub"]) for n, v in out["items"].items() if n.startswith("kvb") and v["go"]]
if kvb_ok:   # fastest, but within the 0.3 ms/cycle cross-round noise prefer the lower KL increase
    m = min(x[1] for x in kvb_ok); best = min((x for x in kvb_ok if x[1] <= m + 0.3), key=lambda x: x[2])
kvb = best[0] if best else 3
# eh (opt[2]): same boot vs k0e0
base = A.get("k0e0"); beh = None
for f in (1, 2):
    p = A.get(f"k0e{f}")
    if p is None or base is None: continue
    saved = base["mean_ms"] - p["mean_ms"]; dc = base["mean_committed"] - p["mean_committed"]
    ok = saved >= 1.0 and dc <= 0.03
    out["items"][f"eh{f}"] = {"ms": p["mean_ms"], "committed": p["mean_committed"], "tok_s": p["mean_tok_s"], "saved_vs_k0e0": round(saved, 2), "committed_drop": round(dc, 3), "go": ok}
    if ok and (beh is None or p["mean_ms"] < beh[1]): beh = (f, p["mean_ms"])
eh = beh[0] if beh else 3
# nvg (opt[3]): go2b k0e0 vs go2a k0e0 (cross-boot); KL gq2 nvg vs gq2 ref
pb = B.get("k0e0"); kn, kr = kl("gq2", "nvg"), kl("gq2", "ref"); nvg = 3
if pb and base:
    saved = base["mean_ms"] - pb["mean_ms"]; dk = None if kn is None or kr is None else kn - kr
    ok = saved >= 1.0 and dk is not None and dk <= 0.003
    out["items"]["nvg"] = {"ms": pb["mean_ms"], "committed": pb["mean_committed"], "tok_s": pb["mean_tok_s"], "saved_vs_go2a_k0e0": round(saved, 2), "dkl_sub": None if dk is None else round(dk, 4), "go": ok}
    nvg = 0 if ok else 3
pc = C.get("tier"); exh = False
if pc:
    saved = go1_ms - pc["mean_ms"]
    out["items"]["exhaustive"] = {"ms": pc["mean_ms"], "committed": pc["mean_committed"], "tok_s": pc["mean_tok_s"], "saved_vs_go1": round(saved, 2), "go": saved >= 1.0}
    exh = saved >= 1.0
go = [s for s, v in (("kvb", kvb != 3), ("eh", eh != 3), ("nvg", nvg != 3)) if v]
out["final"] = {"opt": [1, kvb, eh, nvg], "exhaustive": exh, "GO": ",".join(go)}
json.dump(out, open(os.path.join(FO, "go2_decide.json"), "w"), indent=1)
if "--env" in sys.argv:
    print(f'FGO={out["final"]["GO"]} FOPT={",".join(str(v) for v in out["final"]["opt"])} FEXH={int(exh)} FKVB={kvb} FEH={eh} FNVG={nvg}')
else:
    print(json.dumps(out, indent=1))
