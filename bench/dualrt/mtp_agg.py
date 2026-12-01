# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-25 MTP probes: per point, draft-weighted per-position acceptance (unconditional + conditional), committed/cycle,
robust ms/cycle (requests < 100 ms/cycle) and tok/s from the client jsonl + waits json.   mtp_agg.py TAG point ..."""
import glob, json, sys
FO = "/data/heteroflash/repo/results/2026-11-25-mtp"
tag, pts = sys.argv[1], sys.argv[2:]
out = {}
for p in pts:
    rows = []
    for f in sorted(glob.glob(f"{FO}/{tag}_{p}_r*_client.jsonl")):
        rs = [json.loads(l) for l in open(f) if l.strip()]
        D = sum(r["drafts"] for r in rs); acc = [sum(r["per_pos_accept"][i] * r["drafts"] for r in rs) for i in range(3)]
        rob = [r for r in rs if r["ms_per_cycle"] < 100]
        cyc = sum(r["drafts"] for r in rob)
        ms = sum(r["ms_per_cycle"] * r["drafts"] for r in rob) / max(cyc, 1)
        com = sum(r["committed_per_step"] * r["drafts"] for r in rs) / max(D, 1)
        w = json.load(open(f.replace("_client.jsonl", "_waits.json")))
        rows.append({"drafts": D, "pos": [a / D for a in acc], "committed": com, "robust_ms": ms, "tok_s": w["tok_s"],
                     "ms_incl": w["ms_per_cycle_incl_prefill"], "committed_w": w["committed_per_cycle"]})
    if not rows:
        continue
    D = sum(r["drafts"] for r in rows)
    pos = [sum(r["pos"][i] * r["drafts"] for r in rows) / D for i in range(3)]
    med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2]
    out[p] = {"rounds": len(rows), "drafts": D, "pos": [round(v, 3) for v in pos],
              "cond": [round(pos[0], 3), round(pos[1] / max(pos[0], 1e-9), 3), round(pos[2] / max(pos[1], 1e-9), 3)],
              "accepted_plus1": round(1 + sum(pos), 3),
              "committed_per_round": [round(r["committed_w"], 3) for r in rows], "robust_ms_per_round": [round(r["robust_ms"], 1) for r in rows],
              "tok_s_per_round": [r["tok_s"] for r in rows], "median_committed": round(med("committed_w"), 3),
              "median_robust_ms": round(med("robust_ms"), 1), "median_tok_s": med("tok_s")}
    print(p, json.dumps(out[p]))
json.dump(out, open(f"{FO}/{tag}_agg.json", "w"), indent=1)
