#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# Token sample for routing traces: 8 chunks x 4096 (BOS + 4095): 4 from HeteroFlash prompts_v1 (multi-task), 4 from longctx corpus.
import json, numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/data/dsv4/ref/tokenizer.json")
C = 4096
p = [json.loads(l) for l in open("/data/ws/ecorr-more/prompts_v1.jsonl")]
import random; random.Random(0).shuffle(p)
a = []
for r in p: a += tok.encode(r["text"] + "\n\n").ids
b = tok.encode(open("/data/ws/prompts/longctx_corpus.txt").read()).ids
chunks = [[0] + a[i*(C-1):(i+1)*(C-1)] for i in range(4)] + [[0] + b[i*(C-1):(i+1)*(C-1)] for i in range(4)]
arr = np.array(chunks, dtype=np.int32); assert arr.shape == (8, C)
arr.tofile("/data/dsv4/logs/g4_tokens.i32"); print(arr.shape, "tasks:", sorted({r["task"] for r in p}))
