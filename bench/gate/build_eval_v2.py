#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-29 gate phase 1: eval set v2 = v1 (q_eval_balanced_v1, 41 scored chunks, unchanged) + ext (43 new 2K chunks: 6 per domain,
long_context 7 -> every domain >= 12) + long block (2 natural documents x 32768 tokens, llama-perplexity -c 32768 scores 16384..32766).
ext: same sources/formatters as src/build_balanced_eval.py, new seed 20261129; a sample is skipped if its normalised 120-char prefix
occurs in the v1 text or in a calibration prompt (m1_calib_v1.jsonl) or in q_imatrix_calib.txt. Text is padded with one extra block so
llama-perplexity never drops the last chunk (v1 lost its 42nd). Run in the image (needs tokenizers + internet):
  docker run --rm --user U -v H:/h local/hf-spark-native:1 python3 /h/bench/gate/build_eval_v2.py"""
import hashlib, json, random, sys
sys.path.insert(0, "/h/src")
from build_balanced_eval import SOURCES, fetch
from tokenizers import Tokenizer
H = "/h"; tok = Tokenizer.from_file(f"{H}/data/glm_tokenizer/tokenizer.json"); CTX = 2048
norm = lambda t: " ".join(t.split())
v1 = norm(open(f"{H}/data/q_eval_balanced_v1.txt").read()); imx = norm(open(f"{H}/data/q_imatrix_calib.txt").read())
calib = set()
for l in open(f"{H}/data/m1_calib_v1.jsonl"):
    for m in json.loads(l)["messages"]:
        c = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]); calib.add(norm(c)[:120])
def exact(text, n):
    ids = tok.encode(text).ids
    if len(ids) < n: raise SystemExit(f"only {len(ids)} < {n} tokens")
    cut = tok.decode(ids[:n]); k = len(tok.encode(cut).ids)
    while k > n: cut = cut[:-1]; k = len(tok.encode(cut).ids)
    while k < n: cut += "\n"; k = len(tok.encode(cut).ids)
    return cut
rng = random.Random(20261129); blocks = []; man = {"ctx": CTX, "base": "q_eval_balanced_v1 (41 chunks, ids 0-40)", "domains": []}; c0 = 0
SRC = []
for dom, ds, cfg, sp, fmt in SOURCES:   # MMLU-Pro validation has 70 rows (v1 used 62): ext takes the test split, answer without CoT
    if dom == "knowledge_qa":
        sp = "test"; fmt = lambda r: "User: " + r["question"] + "\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"])) + f"\n\nAssistant: The answer is ({r['answer']})."
    SRC.append((dom, ds, cfg, sp, fmt))
for dom, ds, cfg, sp, fmt in SRC:
    nch = 7 if dom == "long_context" else 6; target = CTX * nch
    rows = fetch(ds, cfg, sp, 800 if dom == "knowledge_qa" else 600, rng); texts, sk_v1, sk_cal, ntok = [], 0, 0, 0
    for r in rows:
        try: t = fmt(r)
        except Exception: t = None
        if not t: continue
        p = norm(t)[:120]
        if p in v1: sk_v1 += 1; continue
        if p in imx or any(q and len(q) >= 60 and q in norm(t) for q in calib): sk_cal += 1; continue
        texts.append(t); ntok += len(tok.encode(t).ids)
        if ntok > target * 1.15: break
    blocks.append(exact("\n\n".join(texts), target))
    man["domains"].append({"domain": dom, "source": f"{ds} [{cfg}/{sp}]", "samples": len(texts), "skipped_in_v1": sk_v1, "skipped_calib_overlap": sk_cal,
                           "tokens": target, "ext_chunks": [c0, c0 + nch - 1], "v2_chunk_ids": [41 + c0, 41 + c0 + nch - 1]}); c0 += nch
    print(json.dumps(man["domains"][-1]), flush=True)
pad = exact(open(f"{H}/data/longctx_corpus.txt").read()[-60000:], CTX)   # padding block (not scored: --chunks 43)
text = "".join(blocks) + pad; open(f"{H}/data/gate/q_eval_v2ext.txt", "w").write(text)
man.update(ext_chunks=c0, total_tokens_concat=len(tok.encode(text).ids), sha256_text=hashlib.sha256(text.encode()).hexdigest())
json.dump(man, open(f"{H}/data/gate/q_eval_v2ext.manifest.json", "w"), indent=1)
docs = [("data/longctx_corpus.txt (Wikipedia articles)", open(f"{H}/data/longctx_corpus.txt").read()), ("data/gate/cpython312_pydecimal.py (one source file)", open(f"{H}/data/gate/cpython312_pydecimal.py").read())]
lt = "".join(exact(d, 32768) for _, d in docs) + exact(open(f"{H}/data/q_imatrix_calib.txt").read()[:200000], 32768)[:0] + "\n" * 64
open(f"{H}/data/gate/q_eval_v2long.txt", "w").write(lt)
json.dump({"ctx": 32768, "docs": [n for n, _ in docs], "scored": "positions 16384..32766 of each doc (llama-perplexity second half)",
           "total_tokens_concat": len(tok.encode(lt).ids), "sha256_text": hashlib.sha256(lt.encode()).hexdigest()}, open(f"{H}/data/gate/q_eval_v2long.manifest.json", "w"), indent=1)
print(json.dumps({"ext_chunks": c0, "ext_tokens": man["total_tokens_concat"], "long_tokens": len(tok.encode(lt).ids)}))
