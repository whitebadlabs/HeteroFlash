#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
"""Paired KL-vs-Q8 difference of two passes from their per-token arrays (compare_q8.py HF_PERTOKEN npz, same chunks/order):
  kl_diff.py A_pertoken.npz B_pertoken.npz [TOKENS_PER_CHUNK=1023]   -> mean KL A, B, B - A, SE over chunk blocks, dNLL B - A"""
import json, sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 1023
ka, kb = a["kld"].astype(np.float64), b["kld"].astype(np.float64); assert ka.shape == kb.shape
na, nb = a["dnll"].astype(np.float64), b["dnll"].astype(np.float64)
d = kb - ka; m = len(d) // n
blk = d[: m * n].reshape(m, n).mean(1); dn = (nb - na)[: m * n].reshape(m, n).mean(1)
print(json.dumps({"kl_a": round(ka.mean(), 5), "kl_b": round(kb.mean(), 5), "diff": round(d.mean(), 5),
                  "se_chunks": round(blk.std(ddof=1) / np.sqrt(m), 5), "chunks": m, "chunks_b_better": int((blk < 0).sum()),
                  "dnll_diff": round(dn.mean(), 5), "dnll_se": round(dn.std(ddof=1) / np.sqrt(m), 5)}))
