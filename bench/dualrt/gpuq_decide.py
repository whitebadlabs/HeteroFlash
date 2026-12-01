#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 gpuq: fastest setting inside the two-GPU EXL3 control bar (rules fixed before any gpuq result).
Bar (full 41-chunk balanced eval vs Q8): KL <= 0.042, dNLL <= +0.0148, top-1 >= 0.940 (control_exl3_3.5bpw: 0.0423 / +0.01482 / 0.9397).
  gpuq_decide.py full  FO STAG QTAG LN   -> up to 3 run_gpuq_quality.sh entries for the full boot (stdout), FO/gpuq_decide_full.json
     estimate full from the 7-chunk subset with the 11-18 FP8 k7 calibration (dq1 -> dq2): KL x 1.40, dNLL x 1.35, top-1 - 0.012.
     predicted inside = all three estimates inside the bar. Order of full passes:
       1. the fastest predicted-inside FP8 candidate (speed = STAG median tok/s);
       2. the next-slower predicted-inside candidate (k8 if none) = fallback that should be inside;
       3. the fastest candidate faster than pass 1 with estimated KL <= 0.050 (boundary probe), if any;
       any free slot (of 3) goes to the best remaining candidate by estimated KL.
     If nothing is predicted inside: k8 first, then the two candidates with the lowest estimated KL.
  gpuq_decide.py final FO STAG QTAG FTAG [SDTAG] -> markdown table (stdout) + FO/gpuq_decision.json
     best = fastest setting whose FULL eval meets all three bar values; closest = the fastest full-evaluated setting that misses
     only by top-1 within 0.2 pt (reported as "top-1 misses by a hair")."""
import json, sys
BAR = {"kl": 0.042, "dnll": 0.0148, "top1": 0.940}
CAL = {"kl": 1.40, "dnll": 1.35, "top1": -0.012}
DOMS = ["writing_chat", "knowledge_qa", "math", "code", "multilingual", "instruction_following", "long_context"]
CANDS = {"k8": ("8 0 0 1 1 0 0 0", 0), "k7m": ("7 0 0 1 1 0 0 0", 0), "k7L1": ("7 0 0 1 1 0 0 0", 1),
         "k6L2": ("6 0 0 1 1 0 0 0", 2), "k5L3": ("5 0 0 1 1 0 0 0", 3)}
OPTQ = "0 1 3 3"


def q(fo, tag, n):
    try:
        d = json.load(open(f"{fo}/q_{tag}_{n}_vs_q8_bal.json"))
    except Exception:
        return None
    o = d["_overall"]; dom = {k: d[k]["kld_mean"] for k in DOMS if k in d}; w = max(dom, key=dom.get)
    return {"kl": o["kld_mean"], "dnll": o["dnll_mean"], "top1": o["same_top"], "worst_domain": w, "worst": dom[w],
            "worst_top1": min(d[k]["same_top"] for k in DOMS if k in d)}


def inside(r):
    return r is not None and r["kl"] <= BAR["kl"] and r["dnll"] <= BAR["dnll"] and r["top1"] >= BAR["top1"]


def est(r):
    return None if r is None else {"kl": r["kl"] * CAL["kl"], "dnll": r["dnll"] * CAL["dnll"], "top1": r["top1"] + CAL["top1"]}


def speed(fo, stag):
    try:
        return json.load(open(f"{fo}/{stag}_table.json"))
    except Exception:
        return {}


def main():
    mode, fo, stag, qtag = sys.argv[1:5]
    sp = speed(fo, stag); med = {n: v["med_tok_s"] for n, v in sp.items()}
    # relaunch 2026-11-26: if the FP8 speed boot failed, order by fewer on-time experts = faster (proxy, flagged in the json)
    PROXY = {"k5L3": -1, "k6L2": -2, "k7L1": -3, "k7m": -4, "k8": -5}
    proxy = [n for n in CANDS if n not in med]
    for n in proxy:
        med[n] = PROXY[n]
    if mode == "full":
        ln = sys.argv[5] if len(sys.argv) > 5 else "1"
        sub = {n: q(fo, qtag, n) for n in CANDS}; e = {n: est(sub[n]) for n in CANDS}
        avail = [n for n in CANDS if e[n] is not None and n in med]
        ins = sorted([n for n in avail if inside(e[n])], key=lambda n: -med[n])
        picks = []
        if ins:
            p1 = ins[0]; picks.append(p1)
            slower = [n for n in ins if med[n] < med[p1]]
            picks.append(slower[0] if slower else ("k8" if "k8" in avail and p1 != "k8" else None))
            faster = sorted([n for n in avail if med[n] > med[p1] and e[n]["kl"] <= 0.050], key=lambda n: -med[n])
            if faster:
                picks.append(faster[0])
        else:
            if "k8" in avail:
                picks.append("k8")
            picks += sorted([n for n in avail if n != "k8"], key=lambda n: e[n]["kl"])[:2]
        picks = [p for i, p in enumerate(picks) if p and p not in picks[:i]][:3]
        for n in sorted(avail, key=lambda n: e[n]["kl"]):   # spare slot: best remaining candidate by estimated KL
            if len(picks) >= 3:
                break
            if n not in picks:
                picks.append(n)
        json.dump({"bar": BAR, "cal": CAL, "speed_med": med, "proxy_speed": proxy, "subset": sub, "estimate": e, "predicted_inside": ins, "full_passes": picks},
                  open(f"{fo}/gpuq_decide_full.json", "w"), indent=1)
        # added 21:5xZ after the subset + 2 gps1 rounds (documented in PROGRESS.md): pass 4 = fastest not-picked candidate faster than
        # pass 1 whose estimate misses ONLY top-1, by <= 0.2 pt (the "by a hair" point the brief asks for)
        if ins:
            hair = sorted([n for n in avail if n not in picks and med[n] > med[ins[0]] and e[n]["kl"] <= BAR["kl"]
                           and e[n]["dnll"] <= BAR["dnll"] and BAR["top1"] - 0.002 <= e[n]["top1"] < BAR["top1"]], key=lambda n: -med[n])
            if hair:
                picks.append(hair[0])
        d = json.load(open(f"{fo}/gpuq_decide_full.json")); d["full_passes"] = picks; json.dump(d, open(f"{fo}/gpuq_decide_full.json", "w"), indent=1)
        for n in picks:
            dr, ld = CANDS[n]
            print(f"{n}|{dr}|tcov none|{OPTQ}|{ld}|{ln}")
        return
    if mode == "full2":   # relaunch 2026-11-26: if no full pass is inside, the not-yet-full candidates fastest first, k8 last (run with STOP_INSIDE=1)
        ftag, ln = sys.argv[5], (sys.argv[6] if len(sys.argv) > 6 else "1")
        full = {n: q(fo, ftag, n) for n in CANDS}
        if any(inside(r) for r in full.values()):
            return
        rest = sorted([n for n in CANDS if full[n] is None and n != "k8"], key=lambda n: -med[n]) + (["k8"] if full["k8"] is None else [])
        sel = rest if len(rest) <= 3 else (rest[:2] + ["k8"] if "k8" in rest else rest[:3])
        json.dump({"proxy_speed": proxy, "full_done": [n for n in CANDS if full[n]], "full2_passes": sel},
                  open(f"{fo}/gpuq_decide_full2.json", "w"), indent=1)
        for n in sel:
            dr, ld = CANDS[n]
            print(f"{n}|{dr}|tcov none|{OPTQ}|{ld}|{ln}")
        return
    ftag = sys.argv[5]; sdtag = sys.argv[6] if len(sys.argv) > 6 else None
    sd = speed(fo, sdtag) if sdtag else {}
    rows = []
    for n, v in speed(fo, stag).items():
        rows.append(("FP8 attn", n, v, q(fo, qtag, n), q(fo, ftag, n)))
    for n, v in sd.items():
        rows.append(("NVFP4 attn (SD)", n, v, None, None))
    print("| checkpoint | point | tok/s med | ms/cycle | committed/cycle | subset KL | full KL | full dNLL | full top-1 | worst domain (full) | inside bar |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    best, close = None, None
    for ck, n, v, s, f in sorted(rows, key=lambda r: -r[2]["med_tok_s"]):
        ib = "-" if f is None else ("yes" if inside(f) else "no")
        print(f"| {ck} | {n} | {v['med_tok_s']:.2f} | {v['med_ms_cycle']:.1f} | {v['med_committed']:.3f} | "
              + (f"{s['kl']:.4f}" if s else "-") + " | "
              + (f"{f['kl']:.4f} | {f['dnll']:+.4f} | {100 * f['top1']:.2f}% | {f['worst_domain']} {f['worst']:.3f}" if f else "- | - | - | -")
              + f" | {ib} |")
        if f and inside(f) and best is None:
            best = (n, v["med_tok_s"], f)
        if f and not inside(f) and close is None and best is None and f["kl"] <= BAR["kl"] and f["dnll"] <= BAR["dnll"] and f["top1"] >= BAR["top1"] - 0.002:
            close = (n, v["med_tok_s"], f)
    dec = {"best_inside": best, "faster_hair_miss": close}
    json.dump(dec, open(f"{fo}/gpuq_decision.json", "w"), indent=1)
    print()
    print(f"best inside the bar: {best[0]} at {best[1]:.2f} tok/s (full KL {best[2]['kl']:.4f}, dNLL {best[2]['dnll']:+.4f}, top-1 {100 * best[2]['top1']:.2f}%)" if best else "best inside the bar: none of the full-evaluated settings")
    if close:
        print(f"faster point missing only top-1 by <= 0.2 pt: {close[0]} at {close[1]:.2f} tok/s (top-1 {100 * close[2]['top1']:.2f}%)")


main()
