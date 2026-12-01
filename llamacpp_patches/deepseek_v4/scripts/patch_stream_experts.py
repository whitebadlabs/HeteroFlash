#!/usr/bin/env python3
# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
# dsv4 Phase B: patch llama.cpp-conv/conversion/deepseek.py so DSV4_STREAM_EXPERTS=1 defers the MXFP4 expert repack to write
# time and streams it expert by expert (identical bytes; no --use-temp-file; small RAM).
import sys
p = sys.argv[1]
s = open(p).read()
if "_DeferredExperts" in s:
    print("already patched"); sys.exit(0)
old = """        for eid in range(n_experts):
            weight_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.weight"
            scale_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.scale"
            if weight_name not in self.model_tensors or scale_name not in self.model_tensors:
                raise KeyError(f"Missing routed expert tensors for {weight_name}")

            weight = LazyTorchTensor.to_eager(self.model_tensors[weight_name]())
            scale = LazyTorchTensor.to_eager(self.model_tensors[scale_name]())
            packed = self.repack_mxfp4_blocks(weight, scale)
            if data is None:
                data = np.empty((n_experts, *packed.shape), dtype=packed.dtype)
            data[eid] = packed
            consumed.extend((weight_name, scale_name))
"""
new = """        if os.environ.get("DSV4_STREAM_EXPERTS") == "1":
            # dsv4 Phase B local patch: defer the repack to write time, one expert at a time (same bytes).
            gens = []
            for eid in range(n_experts):
                weight_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.weight"
                scale_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.scale"
                if weight_name not in self.model_tensors or scale_name not in self.model_tensors:
                    raise KeyError(f"Missing routed expert tensors for {weight_name}")
                gens.append((self.model_tensors[weight_name], self.model_tensors[scale_name]))
                consumed.extend((weight_name, scale_name))
            first = self.repack_mxfp4_blocks(LazyTorchTensor.to_eager(gens[0][0]()), LazyTorchTensor.to_eager(gens[0][1]()))
            data = _DeferredExperts(gens, first.shape, first.dtype, self.repack_mxfp4_blocks)
            del first
        else:
            for eid in range(n_experts):
                weight_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.weight"
                scale_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.scale"
                if weight_name not in self.model_tensors or scale_name not in self.model_tensors:
                    raise KeyError(f"Missing routed expert tensors for {weight_name}")

                weight = LazyTorchTensor.to_eager(self.model_tensors[weight_name]())
                scale = LazyTorchTensor.to_eager(self.model_tensors[scale_name]())
                packed = self.repack_mxfp4_blocks(weight, scale)
                if data is None:
                    data = np.empty((n_experts, *packed.shape), dtype=packed.dtype)
                data[eid] = packed
                consumed.extend((weight_name, scale_name))
"""
assert s.count(old) == 1, "anchor not found"
s = s.replace(old, new)
cls = '''class _DeferredExperts:
    """Quacks like the np.ndarray GGUFWriter needs (shape/dtype/nbytes/tofile); repacks one expert at a time on write."""

    def __init__(self, gens, shape0, dtype, repack):
        self._gens, self._shape0, self._repack = gens, tuple(shape0), repack
        self.shape = (len(gens), *self._shape0)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize

    def tofile(self, f):
        assert self._gens is not None, "can only write once"
        for w, sc in self._gens:
            packed = self._repack(LazyTorchTensor.to_eager(w()), LazyTorchTensor.to_eager(sc()))
            assert tuple(packed.shape) == self._shape0 and packed.dtype == self.dtype
            packed.tofile(f)
        self._gens = None


'''
i = s.index("class DeepseekV4Model(TextModel):")
j = s.rindex("@ModelBase.register", 0, i)
s = s[:j] + cls + s[j:]
if "\nimport os\n" not in s and not s.startswith("import os\n"):
    k = s.index("\nimport ")
    s = s[:k] + "\nimport os" + s[k:]
open(p, "w").write(s)
print("patched")
