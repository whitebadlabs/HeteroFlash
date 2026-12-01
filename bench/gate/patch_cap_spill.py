# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: Apache-2.0
import sys
p = sys.argv[1]; s = open(p).read()
i = s.index('    _cap = {"id": None, "rows": [], "n": 0, "log": []}'); j = s.index("    def _apply_head_split(orig, self, lm_head, hidden_states, embedding_bias):")
new = '''    _cap = {"id": None, "n": 0, "log": [], "fh": None, "nr": 0, "calls": 0, "multi": 0, "V": 0}
    # 2026-11-29 hook_fault: multi-row logits rows are spilled to CAP/_spill.bin as they arrive (a 32K request would otherwise hold
    # ~10 GB of fp16 rows in RAM, ~20 GB at the concat); the saved rows and their values are unchanged.

    def _cap_flush():
        import numpy as np
        if _cap["id"] is None or _cap["calls"] == 0:
            return
        sp = os.path.join(_CAP, "_spill.bin")
        if _cap["fh"] is not None:
            _cap["fh"].close(); _cap["fh"] = None
        nr, V = _cap["nr"], _cap["V"]
        _cap["log"].append((_cap["id"], int(nr), _cap["calls"], _cap["multi"]))
        if nr >= 2047:
            _cap["n"] += 1
            lo, hi = (1024, 2047) if nr < 4096 else (nr // 2, nr - 1)
            mm = np.memmap(sp, dtype=np.float16, mode="r", shape=(nr, V))
            out = np.lib.format.open_memmap(os.path.join(_CAP, f"logits_{os.getpid()}_{_cap['n']:05d}.npy"), mode="w+", dtype=np.float16, shape=(hi - lo, V))
            for r0 in range(lo, hi, 1024):
                out[r0 - lo: min(hi, r0 + 1024) - lo] = mm[r0: min(hi, r0 + 1024)]
            out.flush(); del out, mm
        with open(os.path.join(_CAP, "capture_rows.json"), "w") as f:
            json.dump(_cap["log"], f)
        try:
            os.remove(sp)
        except OSError:
            pass
        _cap.update(nr=0, calls=0, multi=0, V=0)

    def _cap_rows(out):
        import torch
        try:
            cur = open(os.path.join(_CAP, "capture.cur")).read().strip()
        except OSError:
            return
        if cur != _cap["id"]:
            _cap_flush(); _cap["id"] = cur
        if cur == "stop":
            return
        r = torch.log_softmax(out.float(), dim=-1).to(torch.float16).cpu()
        _cap["calls"] += 1
        # chunked prefill emits, per step, the prompt-logprob rows (T > 1) and one sampling row (T = 1, a throw-away for partial
        # prefills): keep the multi-row calls only, in order = prompt positions.
        if r.shape[0] > 1:
            if _cap["fh"] is None:
                _cap["fh"] = open(os.path.join(_CAP, "_spill.bin"), "wb")
            _cap["fh"].write(r.contiguous().numpy().tobytes()); _cap["nr"] += int(r.shape[0]); _cap["multi"] += 1; _cap["V"] = int(r.shape[1])

'''
s = s[:i] + new + s[j:]; open(p, "w").write(s); print("patched", p)
