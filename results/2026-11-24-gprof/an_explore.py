#!/usr/bin/env python3
"""Explore the gp1 nsys sqlite: launches (graph / eager), kernel names per graph launch, one cycle sequence."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
S = dict(db.execute("select id, value from StringIds"))
K = db.execute("select start, end, streamId, correlationId, shortName, demangledName, graphNodeId, gridX, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
R = {c: S[n] for c, n in db.execute("select correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
print("kernels", len(K), "streams", collections.Counter(k[2] for k in K).most_common(6))
tot = collections.Counter(); cnt = collections.Counter()
for k in K: tot[S[k[4]]] += k[1] - k[0]; cnt[S[k[4]]] += 1
span = (K[-1][1] - K[0][0]) / 1e6
print(f"span {span:.1f} ms, kernel sum {sum(tot.values())/1e6:.1f} ms")
for n, t in tot.most_common(60): print(f"{t/1e6:9.2f} ms {cnt[n]:7d}  {n[:110]}")
# launches
L = []; cur = None
for k in K:
    api = R.get(k[3], "?")
    if cur and cur["corr"] == k[3]: cur["k"].append(k)
    else: cur = {"corr": k[3], "api": api, "k": [k]}; L.append(cur)
print("launches", len(L), collections.Counter(l["api"] for l in L).most_common(10))
# graph launch signatures
sig = collections.Counter()
for l in L:
    if "Graph" in l["api"]:
        pk = sum(S[k[4]] == "pack_kernel" for k in l["k"]); sig[(len(l["k"]), pk)] += 1
print("graph launches (nkernels, npack):", sig.most_common(20))
