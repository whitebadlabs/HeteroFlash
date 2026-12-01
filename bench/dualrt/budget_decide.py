#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 expert budget decisions (rules fixed before results; see PROGRESS.md).
  budget_decide.py speed FO QTAG                -> speed entries "name|DROP|LD|A B|KX" (ref first) for run_budget_speed.sh
  budget_decide.py full FO QTAG STAG            -> quality entries for the full 41-chunk boot (ref first), FO/STAG_decide_full.json
  budget_decide.py verdict FO QTAG STAG FTAG    -> go-rule verdict JSON (stdout)
Speed points: ref; at each budget (40, 35, 325) the lower-subset-KL of a/am and b; the lowest-KL late (L2) variant.
Full candidates (subset estimate, c = same-boot full/subset ratio of ref = 0.0853/subset ref unless measured):
  type 1 (quality): speed >= 0.98 x ref and c x (KL - KL_ref) <= -0.006 -> lowest KL
  type 2 (speed):   speed >= 1.04 x ref and KL <= KL_ref + 0.002        -> fastest
Go rule (fixed in advance): KEEP if (speed >= 0.98 x same-boot ref and full KL <= ref full - 0.008 and no domain > 0.15)
  or (full KL <= ref full and speed >= 1.04 x ref)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_cal
FULL_REF_KNOWN = 0.0853


def qentries(fo, qtag):
    E = {}
    for f in (f"{fo}/{qtag}_phase2.txt",):
        for l in open(f):
            if l.strip(): E[l.split("|")[0]] = l.strip()
    E["ref"] = "ref|4 0 0 1 1 0 0 0|tcov none|0 1 3 0|0|none"
    return E


def q2s(line):   # quality entry -> speed entry
    n, dr, cv, op, ld, kx = line.split("|")
    return f"{n}|{dr}|{ld}|0.5 -1|{kx}"


def speed(fo, qtag):
    P = budget_cal.passes(fo, qtag); E = qentries(fo, qtag); out = ["ref"]
    for t in ("40", "35", "325"):
        a = [n for n in (f"a{t}", f"am{t}") if n in P]
        if a: out.append(min(a, key=lambda n: P[n]["kl"]))
        if f"b{t}" in P: out.append(f"b{t}")
    l2 = [n for n in P if n.endswith("L2")]
    if l2: out.append(min(l2, key=lambda n: P[n]["kl"]))
    seen = []
    for n in out:
        if n not in seen and n in E: seen.append(n)
    for n in seen: print(q2s(E[n]))


def full(fo, qtag, stag):
    P = budget_cal.passes(fo, qtag); E = qentries(fo, qtag)
    S = json.load(open(f"{fo}/{stag}_table.json")); r0 = S["ref"]["med_tok_s"]; k0 = P["ref"]["kl"]; c = FULL_REF_KNOWN / k0
    rows = {n: dict(speed=S[n]["med_tok_s"] / r0, kl=P[n]["kl"], dkl_full_est=c * (P[n]["kl"] - k0)) for n in S if n in P}
    t1 = [n for n, r in rows.items() if n != "ref" and r["speed"] >= 0.98 and r["dkl_full_est"] <= -0.006]
    t2 = [n for n, r in rows.items() if n != "ref" and r["speed"] >= 1.04 and r["kl"] <= k0 + 0.002]
    pick = []
    if t1: pick.append(min(t1, key=lambda n: rows[n]["kl"]))
    if t2:
        b = max(t2, key=lambda n: rows[n]["speed"])
        if b not in pick: pick.append(b)
    json.dump(dict(c=c, rows=rows, type1=t1, type2=t2, pick=pick), open(f"{fo}/{stag}_decide_full.json", "w"), indent=1)
    if pick:
        print(E["ref"])
        for n in pick: print(E[n])


def verdict(fo, qtag, stag, ftag):
    F = budget_cal.passes(fo, ftag); S = json.load(open(f"{fo}/{stag}_table.json")); r0 = S["ref"]["med_tok_s"]
    k0 = F["ref"]["kl"]; out = {"full_ref_kl": k0, "points": {}}
    for n, r in F.items():
        if n == "ref": continue
        sp = S[n]["med_tok_s"] / r0 if n in S else None; worst = max(r["dom"].values())
        g1 = sp is not None and sp >= 0.98 and r["kl"] <= k0 - 0.008 and worst <= 0.15
        g2 = sp is not None and r["kl"] <= k0 and sp >= 1.04
        out["points"][n] = dict(speed_ratio=sp, full_kl=r["kl"], dkl=r["kl"] - k0, worst_domain=worst, keep_quality=g1, keep_speed=g2, KEEP=g1 or g2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"speed": speed, "full": full, "verdict": verdict}[sys.argv[1]](*sys.argv[2:])
