#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-26 late lane: decisions (rules fixed before any lane result; go rule fixed 2026-11-26).
  lane_decide.py full  FO STAG QTAG       -> one run_lane_quality.sh line for the full 41-chunk pass, or nothing:
        best new fast candidate = the fastest new lane variant (L36 = top-3 + ranks 4-6 late, L48 = top-4 + ranks 5-8 late) with
        live late + lane traffic and subset KL x c <= 0.10 and worst subset domain x c <= 0.15, c = 0.0853 / same-boot subset ref KL.
  lane_decide.py final FO STAG QTAG FTAG  -> FO/lane_decision.json + markdown on stdout:
        (a) adopt "quality mode at no speed cost" if L46 (lane) median tok/s >= 0.99 x the same-boot top-4 reference
            (the faster of ref = lane on and refs = lane off, so lane scaffolding cannot lower the bar);
        (b) adopt a new variant if its median tok/s >= 1.03 x the same-boot L32 (the faster of L32 lane / L32s single-lane)
            and its full 41-chunk KL <= 0.10 with no domain > 0.15.
        keep_v6 (leave expert_server_gguf_v6 running in es): main-lane bit-identity checks passed (FO/insitu_ok) and the
            same-boot ref looks like v5 (main server ms <= 1.05 x 0.626 and ms/cycle <= 1.03 x 71.8, the 11-25 lt1 ref on v5).
Speed: per-point median over rounds of the stall-filtered tok/s (lane_agg.py table json)."""
import json, os, sys
FULL_REF, V5_MAIN_MS, V5_MS_CYC = 0.0853, 0.626, 71.8
NEW = {"L36": "3 0 0 1 1 0 0 0|3", "L48": "4 0 0 1 1 0 0 0|4"}


def q(fo, qtag, n):
    try:
        d = json.load(open(f"{fo}/q_{qtag}_{n}_vs_q8_bal.json"))
        a, b = json.load(open(f"{fo}/q_{qtag}_{n}_stats0.json")), json.load(open(f"{fo}/q_{qtag}_{n}_stats1.json"))
        live = (b.get("late_windows_picks_experts") or [0])[0] - (a.get("late_windows_picks_experts") or [0])[0] > 0
        dom = {k: v["kld_mean"] for k, v in d.items() if not k.startswith("_")}
        w = max(dom, key=dom.get)
        return {"kl": d["_overall"]["kld_mean"], "worst": dom[w], "worst_domain": w, "late_live": live}
    except Exception:
        return None


def main():
    mode, fo, stag = sys.argv[1:4]
    sp = json.load(open(f"{fo}/{stag}_table.json"))
    med = {n: v["med_tok_s"] for n, v in sp.items()}
    lane_live = {n: all(v.get("late_live") or [False]) for n, v in sp.items()}
    qtag = sys.argv[4]
    qs = {n: q(fo, qtag, n) for n in ("ref", "L46", "L46s", "L36", "L48")}
    c = FULL_REF / qs["ref"]["kl"] if qs.get("ref") else None
    l32 = max(med.get("L32", 0), med.get("L32s", 0))
    cands = []
    for n in NEW:
        if n in med and qs.get(n) and c and qs[n]["late_live"] and lane_live.get(n) and qs[n]["kl"] * c <= 0.10 and qs[n]["worst"] * c <= 0.15:
            cands.append((med[n], n))
    if mode == "full":
        rep = {"c": c, "speed_med": med, "vs_L32": {n: med[n] / l32 for n in NEW if n in med and l32}, "subset": qs, "candidates": sorted(cands, reverse=True)}
        json.dump(rep, open(f"{fo}/lane_decide_full.json", "w"), indent=1)
        print(json.dumps(rep), file=sys.stderr)
        if cands:
            n = max(cands)[1]; dr, ld = NEW[n].split("|")
            print(f"{n}|{dr}|tcov none|0 1 3 0|{ld}|1")
        return
    ftag = sys.argv[5]
    full = {}
    for n in NEW:
        f = q(fo, ftag, n)
        if f:
            full[n] = f
    top4 = max(med.get("ref", 0), med.get("refs", 0))
    ra = med.get("L46", 0) / top4 if top4 else None
    rule_a = bool(ra and ra >= 0.99)
    rb = {n: {"vs_L32": round(med[n] / l32, 4) if l32 else None, "full": full.get(n)} for n in NEW if n in med}
    winners = [n for n, v in rb.items() if v["vs_L32"] and v["vs_L32"] >= 1.03 and v["full"] and v["full"]["kl"] <= 0.10 and v["full"]["worst"] <= 0.15]
    rref = sp.get("ref", {})
    insitu = os.path.exists(f"{fo}/insitu_ok")
    v5like = bool(rref) and rref["med_main_server_ms"] <= 1.05 * V5_MAIN_MS and rref["med_ms_cycle"] <= 1.03 * V5_MS_CYC
    direct = {k: round(med[a_] / med[b_], 4) for k, a_, b_ in (("L32/L32s", "L32", "L32s"), ("L46/L46s", "L46", "L46s"), ("ref/refs", "ref", "refs"))
              if med.get(a_) and med.get(b_)}
    out = {"lane_effect_same_boot": direct, "speed_med_tok_s": med, "top4_ref": top4, "L32_ref": l32, "rule_a_L46_over_top4": ra, "rule_a_go": rule_a,
           "rule_b": rb, "rule_b_winners": winners, "adopt": ("L46 (quality mode)" if rule_a else None) or (winners[0] if winners else None),
           "subset_c": c, "subset": qs, "keep_v6": insitu and v5like, "keep_v6_inputs": {"insitu_ok": insitu, "ref_main_server_ms": rref.get("med_main_server_ms"),
           "ref_ms_cycle": rref.get("med_ms_cycle"), "v5_main_ms": V5_MAIN_MS, "v5_ms_cycle": V5_MS_CYC}}
    json.dump(out, open(f"{fo}/lane_decision.json", "w"), indent=1)
    print("### Decision (lane_decide.py final)")
    print(f"- direct lane effect (lane on / off, same boot): {direct}")
    print(f"- rule (a): L46 lane / same-boot top-4 (max of ref, refs = {top4}) = {ra if ra is None else round(ra, 4)} -> {'GO' if rule_a else 'no'} (needs >= 0.99)")
    for n, v in rb.items():
        print(f"- rule (b): {n} vs same-boot L32 (max of L32, L32s = {l32}) = {v['vs_L32']}; full KL {v['full'] and round(v['full']['kl'], 4)}, worst {v['full'] and (v['full']['worst_domain'], round(v['full']['worst'], 3))}")
    print(f"- rule (b) winners: {winners or 'none'}; adopt: {out['adopt'] or 'nothing'}")
    print(f"- keep v6 in es: {out['keep_v6']} ({out['keep_v6_inputs']})")


if __name__ == "__main__":
    main()
