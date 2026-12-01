# DeepSeek-V4-Pro tiering patches for llama.cpp (base b80ec40)

DeepSeek-V4-Pro-0813 (1.6T parameters; 852 GB as GGUF with the released FP4 routed experts repacked bit-exactly) on two
96 GB GPUs, 256 GB of RAM and NVMe. Details and numbers: technical report, section 6.13.

| patch | content |
|---|---|
| `patches/window1-expert-budget-only.diff` + `patches/hf_budget.inc` | expert budget (`llama-graph.cpp`: top-K without renormalising, union); the window 1 build |
| `patches/0002-converter-stream-experts-15fcfc7.diff` | converter: `DSV4_STREAM_EXPERTS=1` streams the MXFP4 expert repack expert by expert at write time (designed to write identical bytes with little RAM) |

**Coming (not yet in this repository):** the final build `0001-deepseek-v4-tiering-b80ec40.diff` ("window 3"; touches
`llama-context.cpp`, `llama-graph.cpp`, `llama-moe-cache.cpp`, `models/deepseek4.cpp`) and the window 2 build
`window2-moe-cache-only.diff`. They add miss-only top-K and the MoE-cache changes (O_DIRECT reads of uploaded experts, RAM tier
seeded from calibration counts, overlap) on top of the expert budget. They will be published here together with the matching
llama.cpp pull request. The window 2 and window 3 measurements in `results/2026-11-30-dsv4-pro/` were made with them.

Environment switches of the final build include `HF_K`, `HF_MISS_K`, `HF_MC_DIO`, `HF_MC_PAR`, `HF_MC_STAGE_MIB`,
`HF_MC_RAM_GIB`, `HF_MC_RAM_SEED`, `HF_MC_RAM_SEED_SKIP`, `HF_MC_RAM_ADMIT`, `HF_MC_OVERLAP`, `HF_MC_STAT` and
`HF_CP_DIO`; the measured best setting is `results/2026-11-30-dsv4-pro/out/w3best.env`. Of these, only `HF_K` is in the
published window 1 patch (with `hf_budget.inc`).

Scripts: `download_v4pro.sh` / `verify_v4pro.py` (pinned official revision, hash check), `convert_v4.sh` /
`verify_gguf.py` (GGUF build and expert check), `route_dump.cpp` + `trace_analyze.py` (router traces), `srv_point.sh` /
`bench_dsv4.py` (decode and TTFT), `kl_point.sh` (KL against stock llama.cpp on the same file and layout),
`prof_point.sh` / `prof_decode.py` (profiles), `odirect_bench.py` / `hash_odirect.py` (NVMe read paths), `chain*.sh`
(the measurement windows), `g4_*`, `mk_trunc.py`, `convert_trunc.sh`, `route_trunc6.sh` (early checks on a truncated
6-layer model). The window 2 and 3 chains need the coming patches.
