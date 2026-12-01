# DeepSeek-V4-Pro on two 96 GB GPUs + 256 GB RAM + NVMe (2026-11-29 to 2026-12-01)

Model: deepseek-ai/DeepSeek-V4-Pro-0813 at revision 72e1d32 (MIT), converted to GGUF with the released FP4 routed
experts repacked bit-exactly as MXFP4 and the FP8 non-expert weights written as Q8_0 (852 GB). Runtime: llama.cpp
b80ec40 with `code/llamacpp_patches/deepseek_v4/`. Write-up: technical report, section 6.13; README results table.

Headline rows (c=1, see the README for definitions):
- stock llama.cpp: 1.10 tok/s;
- tiering, every expert computed (lossless vs stock on the same file and layout): 5.1-5.3 tok/s (6.0 on one long answer);
- + top-3 only on NVMe misses: 8.8 tok/s at KL 0.023 (top-1 agreement 96.5%).

| path | content |
|---|---|
| `out/srv-*.json` | server benchmark points (decode tok/s, 2K/8K TTFT, full answer texts); suffix = setting |
| `out/w3best.env` | environment of the best final-build setting |
| `out/prof-*.json`, `*.dmon` | profile summaries and GPU monitor samples (the raw `perf` data files are not included) |
| `out/trace_analysis.json`, `out/calib.bin.counts.csv` | router-trace analysis and per-expert pick counts on calibration text (seed of the RAM tier) |
| `logs/phaseb/notes_phaseb.md`, `notes_window2.md`, `notes_window3.md` | lab notes of the three measurement windows |
| `logs/phaseb/kl-*.log`, `srv-*.log`, `bench-*.log`, `prof-*.log`, `perf-*.txt` | raw logs per point |
| `logs/g2_odirect.json`, `logs/g4_*.json`, `logs/dl_verify.json` | early checks: O_DIRECT read rates, truncated-model gate, download verification |

Not included (size): `out/kl-*.kld` reference logits (1.0-2.1 GB each), `out/calib.bin` (672 MB), `out/routes_calib.bin`
(48 MB, see the Hugging Face routing-trace dataset), `perf` data files.
`prof-mcd8r150-BUGGY.json` is kept on purpose: it is the run with a measurement bug that the notes describe.
