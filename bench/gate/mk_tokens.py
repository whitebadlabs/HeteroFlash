#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate phase 1 token sets (frozen; sha256 in data/gate/manifest_gate1.json).
S14 = chunks d*6+{0,3} of q_eval_balanced_v1 (2 per domain; contains S7 = 0,6,..,36).
tok faults (context edits only at positions < 1024, so the scored rows' targets are the reference's):
  tok1 = tokens 0-1 replaced by "[gMASK]<sop>" (template/BOS prefix drift)
  tok2 = tokens 960-1023 replaced by repeated "<|user|>\\n" role tags (template drift right before the scored half)
  tok3 = every 16th token in 0-1023 replaced by a seeded random id < 150000 (tokenizer corruption)
LB2 = 2 long docs x 16384 tokens (no reference: scored as direct KL vs the same-boot clean pass, rows 8192..16382):
  doc0 = data/longctx_corpus.txt (Wikipedia articles), doc1 = data/gate/cpython312_typing.py (one coherent source file)."""
import hashlib, json, random, sys
from tokenizers import Tokenizer
H = "/h"; tok = Tokenizer.from_file(f"{H}/data/glm_tokenizer/tokenizer.json")
v1 = json.load(open(f"{H}/data/q_eval_balanced_v1.tokens.json")); ch = v1["chunks"]
S14 = [d * 6 + o for d in range(7) for o in (0, 3)]
out = {}
def save(name, chunks, meta):
    p = f"{H}/data/gate/{name}.tokens.json"; b = json.dumps({"chunks": chunks}).encode(); open(p, "wb").write(b)
    out[name] = dict(meta, n_chunks=len(chunks), tokens_per_chunk=sorted(set(len(c) for c in chunks)), sha256=hashlib.sha256(b).hexdigest())
save("s14", [ch[i] for i in S14], {"chunk_ids": S14, "source": "q_eval_balanced_v1.tokens.json"})
sp = tok.encode("[gMASK]<sop>").ids; ut = tok.encode("<|user|>\n").ids
print("special", sp, ut, file=sys.stderr)
t1, t2, t3 = [], [], []
rng = random.Random(20261128)
for i in S14:
    c = list(ch[i]); a = list(c); a[0:len(sp)] = sp; t1.append(a[:2048])
    b = list(c); rep = (ut * 64)[:64]; b[960:1024] = rep; t2.append(b)
    d = list(c)
    for j in range(0, 1024, 16): d[j] = rng.randrange(150000)
    t3.append(d)
for n, t, m in (("s14_tok1", t1, "prefix [gMASK]<sop>"), ("s14_tok2", t2, "role tags at 960-1023"), ("s14_tok3", t3, "every 16th context token random")):
    assert all(len(x) == 2048 for x in t) and all(x[1024:] == ch[i][1024:] for x, i in zip(t, S14))
    save(n, t, {"chunk_ids": S14, "edit": m})
docs = [open(f"{H}/data/longctx_corpus.txt").read(), open(f"{H}/data/gate/cpython312_typing.py").read()]
lb = []
for dtext in docs:
    ids = tok.encode(dtext).ids; assert len(ids) >= 16384, len(ids); lb.append(ids[:16384])
save("lb2", lb, {"docs": ["data/longctx_corpus.txt", "data/gate/cpython312_typing.py"], "scored_rows": [8192, 16383]})
json.dump(out, open(f"{H}/data/gate/manifest_gate1.json", "w"), indent=1); print(json.dumps(out, indent=1))
