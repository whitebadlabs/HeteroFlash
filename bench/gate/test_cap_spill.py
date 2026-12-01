# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
# offline test: old (in-RAM) vs new (spill) capture code on fake rows; same saved arrays.
import os, re, sys, json, tempfile, numpy as np, torch
src = open(sys.argv[1]).read(); old = open(sys.argv[2]).read()
def grab(s):
    i = s.index("    _CAP = os.environ.get(\"HF_SPLIT_CAPTURE\", \"\")"); j = s.index("    def _apply_head_split(orig, self, lm_head, hidden_states, embedding_bias):")
    import textwrap; return textwrap.dedent(s[i:j])
res = {}
for name, s in (("old", old), ("new", src)):
    d = tempfile.mkdtemp(dir="/h/results/2026-11-28-gate"); os.environ["HF_SPLIT_CAPTURE"] = d; g = {"os": os, "json": json}
    exec(grab(s), g); rng = np.random.default_rng(0)
    for rid, n in (("0", 2048), ("1", 6000)):
        open(os.path.join(d, "capture.cur"), "w").write(rid); pos = 0
        while pos < n:
            t = min(4, n - pos); g["_cap_rows"](torch.tensor(rng.standard_normal((t, 50)), dtype=torch.float32)); pos += t
            g["_cap_rows"](torch.tensor(rng.standard_normal((1, 50)), dtype=torch.float32))
    open(os.path.join(d, "capture.cur"), "w").write("stop"); g["_cap_rows"](torch.zeros(1, 50))
    fs = sorted(f for f in os.listdir(d) if f.startswith("logits_")); res[name] = [np.load(os.path.join(d, f)) for f in fs] + [json.load(open(os.path.join(d, "capture_rows.json")))]
    for f in os.listdir(d): os.remove(os.path.join(d, f))
    os.rmdir(d)
print("files", len(res["old"]) - 1, len(res["new"]) - 1, [a.shape for a in res["new"][:-1]])
print("identical", all(np.array_equal(a, b) for a, b in zip(res["old"][:-1], res["new"][:-1])), res["old"][-1] == res["new"][-1])
