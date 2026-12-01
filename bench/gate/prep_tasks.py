#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""2026-11-28 gate phase 1 task-anchoring sets (frozen to data/gate/tasks/*.jsonl + sha256 in tasks_manifest.json). stdlib only.
gsm8k: openai/gsm8k main/test, 150 items (seeded sample). humaneval: openai/openai_humaneval test, all 164.
ifeval: google/IFEval train, items whose every instruction id is in CHECKABLE (checked by gate_tasks.py), first 100 by seeded order.
longkv: synthetic RULER-style multi-key retrieval: 15 haystacks ~8K tokens + 15 ~16K tokens of "key -> 7-digit value" lines, one query each."""
import hashlib, json, os, random, time, urllib.parse, urllib.request, uuid
API = "https://datasets-server.huggingface.co"; UA = {"User-Agent": "eval-prep/1"}
OUT = "/data/heteroflash/repo/data/gate/tasks"; os.makedirs(OUT, exist_ok=True)
CHECKABLE = {"punctuation:no_comma", "change_case:english_lowercase", "change_case:english_capital", "detectable_format:number_bullet_lists",
             "length_constraints:number_words", "keywords:existence", "keywords:forbidden_words", "startend:end_checker",
             "detectable_format:title", "startend:quotation", "detectable_content:postscript", "length_constraints:number_paragraphs",
             "keywords:letter_frequency", "detectable_format:number_highlighted_sections", "change_case:capital_word_frequency"}
def get(path, **q):
    url = f"{API}/{path}?{urllib.parse.urlencode(q)}"
    for a in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: return json.load(r)
        except Exception: time.sleep(2 + 3 * a)
    raise RuntimeError(url)
def rows(ds, cfg, sp, n):
    out = []
    while len(out) < n:
        b = get("rows", dataset=ds, config=cfg, split=sp, offset=len(out), length=100)["rows"]
        if not b: break
        out += [x["row"] for x in b]
    return out[:n]
man = {}
def save(name, items, meta):
    b = "".join(json.dumps(x) + "\n" for x in items).encode(); open(f"{OUT}/{name}.jsonl", "wb").write(b)
    man[name] = dict(meta, n=len(items), sha256=hashlib.sha256(b).hexdigest()); print(name, len(items), flush=True)
rng = random.Random(20261128)
g = rows("openai/gsm8k", "main", "test", 1319); idx = sorted(rng.sample(range(len(g)), 150))
save("gsm8k", [{"id": i, "question": g[i]["question"], "answer": g[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in idx], {"source": "openai/gsm8k main/test"})
h = rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
save("humaneval", [{"id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]} for r in h], {"source": "openai/openai_humaneval test"})
f = rows("google/IFEval", "default", "train", 541); ok = [r for r in f if set(r["instruction_id_list"]) <= CHECKABLE]
rng.shuffle(ok)
save("ifeval", [{"id": r["key"], "prompt": r["prompt"], "ids": r["instruction_id_list"], "kwargs": r["kwargs"]} for r in ok[:100]],
     {"source": "google/IFEval train", "eligible": len(ok), "checkable": sorted(CHECKABLE)})
items = []
for j, nlines in enumerate([330] * 15 + [660] * 15):   # ~24.5 tokens/line -> ~8K / ~16K tokens
    r = random.Random(1000 + j); keys = [str(uuid.UUID(int=r.getrandbits(128))) for _ in range(nlines)]; vals = [r.randrange(1000000, 9999999) for _ in keys]
    q = r.randrange(nlines)
    hay = "\n".join(f"The value for key {k} is {v}." for k, v in zip(keys, vals))
    items.append({"id": j, "ctx": "8k" if nlines == 330 else "16k", "prompt": f"Below is a list of keys and their values.\n\n{hay}\n\nWhat is the value for key {keys[q]}? Answer with the number only.", "answer": str(vals[q]), "depth": q / nlines})
save("longkv", items, {"source": "synthetic (seeded), RULER-style single-query multi-key"})
json.dump(man, open(f"{OUT}/tasks_manifest.json", "w"), indent=1); print(json.dumps(man, indent=1))
