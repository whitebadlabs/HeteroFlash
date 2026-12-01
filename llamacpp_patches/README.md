# llama.cpp research patches

Two env-gated patch sets for [llama.cpp](https://github.com/ggml-org/llama.cpp), each pinned to the upstream commit it
was measured on. With no `HF_*` variable set, the patched code paths are off.

| directory | base commit | used for |
|---|---|---|
| `consumer_pc/` | `9fcc40d` | Qwen3-30B-A3B and gpt-oss-120b on an 8 GB GPU + 12 GB RAM cap + NVMe (technical report, consumer-PC table) |
| `deepseek_v4/` | `b80ec40` (runtime), `15fcfc7` (converter) | DeepSeek-V4-Pro (1.6T) on two 96 GB GPUs + 256 GB RAM + NVMe (technical report, section 6.13) |

License: llama.cpp is MIT-licensed (Copyright (c) 2023-2026 The ggml authors), and the `.diff` files contain upstream
context lines under that license. Our additions in this directory (`hf_budget.inc`, the diff hunks, `route_dump.cpp`
and the scripts) are released under the MIT License (`LICENSE`) so they can be contributed upstream; the rest of the
repository is Apache-2.0.

Apply:

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout <base commit>
    git apply <path>/patches/0001-*.diff && cp <path>/patches/hf_budget.inc src/
    cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

For `deepseek_v4/`, apply `window1-expert-budget-only.diff` until the full `0001` patch is published (see its README).

Scripts assume `/data/models`, `/data/pc` (consumer PC) and `/data/dsv4` (DeepSeek) as working directories; edit them.
