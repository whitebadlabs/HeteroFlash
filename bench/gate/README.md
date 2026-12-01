# Release gate (correctness checks for a serving configuration)

A configuration is released only if it passes the gate against the current incumbent and the quality bar.
`eval_gate.py` is the reference implementation of the rules (numpy only); the other files build the frozen
evaluation set, run the calibration (known-good variants and injected faults) and score the runs.

| file | role |
|---|---|
| `eval_gate.py` | gate rules (bootstrap SEs over chunks, paired change test vs the incumbent, tail and generation-path checks, release rule) |
| `layout_glm53flash.json` | chunk-to-domain layout of the GLM-5.3-Flash eval set (41 chunks x 1,023 scored rows) |
| `build_eval_v2.py` | eval set v2 = v1 (41 chunks) + 43 new 2K chunks + 2 long documents of 32,768 tokens, leakage-checked against calibration text |
| `prep_tasks.py`, `gate_tasks.py` | generation tasks (GSM8K, HumanEval, IFEval, synthetic long-context key-value retrieval) and their scoring |
| `mk_tokens.py`, `gen_client.py` | token files for teacher-forced capture; generation client |
| `mk_hook_fault.py` | builds `bench/dualrt/hook_fault` from `hook_lane` (fault classes: scale, drop, router, pos, mask, kv, num) |
| `patch_cap_spill.py`, `test_cap_spill.py` | capture-buffer fix and its test |
| `gate_calib.py`, `score_gate.py`, `he_diag.py` | calibration analysis, scoring, HumanEval diagnostics |
| `run_gate_*.sh` | phase-1 chains |

Results: `results/2026-11-28-gate/` (`report.md`). The evaluation text is not in the repository. `build_eval_v2.py`,
`mk_tokens.py` and `src/build_balanced_eval.py` rebuild it from the public source datasets (manifests under
`results/2026-11-08-balanced-eval/`). The long documents are `data/longctx_corpus.txt` (Wikipedia) and two CPython 3.12
standard-library source files (`data/gate/cpython312_*.py`, PSF license), which you need to place there yourself.
