#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-25 late weak picks: decisions between chain phases (rules fixed before any result).
  late_decide.py phase2  FO TAG entry...   -> phase-2 speed points, only if same-boot k3 (top-3 + mean, the upper bound for K=3
                                              late variants) is >= +5% over ref: L31 / L32 (K 3, LD 1 / 2) and the fastest late
                                              variant of phase 1 at A 0.6 and 0.4. Lines "name|DROP|LD|A B|TIER".
  late_decide.py quality FO TAG entry...   -> 7-chunk subset passes for run_late_quality.sh ("name|DROP|TIER|OPT|LD"): ref first, then
                                              every live late variant (phase 1 + 2; A variants map to their base) with speed >= 0.97 x
                                              same-boot ref, at least the 2 fastest late variants.
  late_decide.py full    FO TAG QTAG entry... -> the full 41-chunk pass (one line) for the best variant, or nothing:
                                              best = fastest live late variant (any A) with subset KL x c <= 0.10 and worst subset
                                              domain x c <= 0.15, c = 0.0853 / same-boot subset ref KL (gqf full ref / subset ref), its
                                              quality pass live, and speed > ref. Report in FO/TAG_decide_full.json.
Speed ratio: phase-1 points (rounds 1-5): median / ref median; phase-2 points (rounds >= 6): median of per-round ratios to the
ref of the same round. Late points with any round showing no late requests (late_live false) are excluded (path not active).
entry = "name|DROP|LD|A B|TIER" (quality OPT = 0 1 3 0, TIER = "tcov none" + "; TIER" if given)."""
import glob, json, os, re, statistics, sys

FULL_REF = 0.0853


def rounds(fo, tag):
    out = {}
    for f in glob.glob(f"{fo}/{tag}_*_r*_late.json"):
        m = re.search(rf"/{tag}_(.+)_r(\d+)_late.json$", f)
        if m:
            out.setdefault(m.group(1), {})[int(m.group(2))] = json.load(open(f))
    return out


def parse(entries):
    d = {}
    for e in entries:
        n, dr, ld, ab, ti = (e.split("|") + [""] * 5)[:5]
        d[n] = {"drop": dr, "ld": int(ld), "ab": ab, "tier": ti, "entry": e}
    return d


def with_p2(fo, tag, ents):
    p = f"{fo}/{tag}_phase2.txt"
    if os.path.exists(p):
        ents.update(parse([l.strip() for l in open(p) if l.strip()]))
    return ents


def speed(fo, tag, ents):
    m = rounds(fo, tag); ref = list(ents)[0]; res = {}
    r1 = [v["tok_s"] for r, v in m.get(ref, {}).items() if r <= 5]
    rref = statistics.median(r1) if r1 else None
    for n, rs in m.items():
        if n not in ents:
            continue
        if ents[n]["ld"] > 0 and not all(v.get("late_live") for v in rs.values()):
            continue
        p1 = [v["tok_s"] for r, v in rs.items() if r <= 5]
        p2 = {r: v["tok_s"] for r, v in rs.items() if r >= 6}
        if n == ref:
            res[n] = 1.0
        elif p1 and rref:
            res[n] = statistics.median(p1) / rref
        elif p2:
            rr = [v / m[ref][r]["tok_s"] for r, v in p2.items() if r in m.get(ref, {})]
            if rr:
                res[n] = statistics.median(rr)
    return res


def base(n):
    return re.sub(r"_a0\d$", "", n)


def qline(e):
    ti = "tcov none" + (f"; {e['tier']}" if e["tier"] else "")
    return f"{e['name']}|{e['drop']}|{ti}|0 1 3 0|{e['ld']}"


def main():
    mode, fo, tag = sys.argv[1:4]
    if mode == "phase2":
        ents = parse(sys.argv[4:]); sp = speed(fo, tag, ents)
        print(json.dumps(sp), file=sys.stderr)
        if sp.get("k3", 0) < 1.05:
            print(f"phase 2 skipped: k3 {sp.get('k3')} < 1.05 x ref", file=sys.stderr); return
        late = sorted((sp[n], n) for n in ents if ents[n]["ld"] > 0 and n in sp)
        print("L31|3 0 0 1 1 0 0 0|1|0.5 -1|"); print("L32|3 0 0 1 1 0 0 0|2|0.5 -1|")
        if late:
            b = ents[late[-1][1]]
            for a in ("0.6", "0.4"):
                print(f"{late[-1][1]}_a{a.replace('.', '')}|{b['drop']}|{b['ld']}|{a} -1|{b['tier']}")
    elif mode == "quality":
        ents = with_p2(fo, tag, parse(sys.argv[4:])); sp = speed(fo, tag, ents); ref = list(ents)[0]
        best = {}
        for n, s in sp.items():
            if ents[n]["ld"] > 0:
                best[base(n)] = max(best.get(base(n), 0), s)
        late = sorted(((s, n) for n, s in best.items()), reverse=True)
        pick = [n for s, n in late if s >= 0.97]
        for s, n in late[:2]:
            if n not in pick:
                pick.append(n)
        for n in [ref] + pick:
            print(qline({**ents[n], "name": n}))
    elif mode == "full":
        qtag = sys.argv[4]; ents = with_p2(fo, tag, parse(sys.argv[5:])); sp = speed(fo, tag, ents); ref = list(ents)[0]
        q = {}
        for n in ents:
            try:
                d = json.load(open(f"{fo}/q_{qtag}_{n}_vs_q8_bal.json"))
                a, b = json.load(open(f"{fo}/q_{qtag}_{n}_stats0.json")), json.load(open(f"{fo}/q_{qtag}_{n}_stats1.json"))
                live = (b.get("late_windows_picks_experts") or [0])[0] - (a.get("late_windows_picks_experts") or [0])[0] > 0
                q[n] = (d["_overall"]["kld_mean"], max(v["kld_mean"] for k, v in d.items() if not k.startswith("_")), live)
            except Exception:
                pass
        if ref not in q:
            print("no same-boot subset reference", file=sys.stderr); return
        c = FULL_REF / q[ref][0]
        cands = []
        for n, s in sp.items():
            bn = base(n)
            if bn in q and ents[bn]["ld"] > 0 and q[bn][2] and s > 1.0 and q[bn][0] * c <= 0.10 and q[bn][1] * c <= 0.15:
                cands.append((s, n, bn))
        rep = {"c": round(c, 3), "speed_ratio": {k: round(v, 4) for k, v in sp.items()}, "subset_kl_worst_live": q,
               "candidates": sorted(cands, reverse=True), "go_5pct": bool(cands) and max(cands)[0] >= 1.05}
        json.dump(rep, open(f"{fo}/{tag}_decide_full.json", "w"), indent=1)
        print(json.dumps(rep), file=sys.stderr)
        if cands:
            s, n, bn = max(cands)
            print(qline({**ents[bn], "name": bn}))


if __name__ == "__main__":
    main()
