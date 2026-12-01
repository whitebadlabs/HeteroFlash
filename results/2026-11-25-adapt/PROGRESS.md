# 2026-11-25 adapt: adaptive MTP draft length (A) and smaller KV reserve / larger GPU expert pool (B)
Goal: single-stream decode from ~40 toward 50 tok/s at unchanged quality. Go rule (fixed before measuring): keep a change if its
median robust tok/s is >= 2% over the same-day reference. Same-day references: m3a MTP-3 40.29, m2 MTP-2 41.03
(results/2026-11-25-mtp4). Config everywhere: gpuopt final (GO kvb,nvg, opt 1,1,3,0, RW kvb=2,eh=4,nvq=2,nvo=4, top-4 + union
+ x64 mean, A 0.5 B -1, gates "1 0 0"); warm-up + 5 interleaved rounds of the go2g prompts (essay, chat, hermes); robust =
requests with own ms/cycle < 100 (robust_ms.py rule). Memory guard memguard.sh on every boot.
Scripts (bench/dualrt): boot_adapt.sh (= boot_mtp4.sh + KVB, SPEC_X), run_adapt_speed.sh (points "name|opt|gates|pre"),
adapt_point.sh (pre-switch: drt_tier.req or drt_adapt.req, then gpuopt_point.sh), run_adapt_chainB.sh, run_adapt_chainA.sh
(tmux -L had; chain.log), adapt_agg.py (= mtp4_agg.py), adapt_sum.py (hook counters + offline ring analysis), hook_adapt/.

## A. Mechanism (source review of the image's vLLM; files md5-identical to cache/gpuopt/src/vllm)
- Upstream dynamic speculative decoding in our fork: (1) scheduler-side `num_speculative_tokens_per_batch_size` (batch-size
  table) and `adaptive_speculative_tokens_window` (window-averaged acceptance controller) - slow controllers, not per cycle;
  (2) runner-side `enable_adaptive_verification` (DSpark/PR-style): the scheduler still schedules k placeholders, the runner trims
  the verify window on device, the scheduler rolls back unverified placeholders, exact 1-request FULL graphs for T = 1..k+1
  (`dense_varlen_decode_shapes`; B12X MLA-sparse and KDA declare `supports_varlen_decode_cudagraph`). Its budget policy is a
  profiled cost model fed by ONE-CYCLE-STALE confidences (`_stale_confidences`), it always drafts all k, and it refuses
  `use_local_argmax_reduction` (needs draft logits for its acceptance estimator).
- Used: (2) as the CUDA-graph-safe trimming vehicle, with the policy replaced by a monkeypatch (hook_adapt, a copy of hook_mtp4:
  same kernels at T <= 4, plus the T-histogram; extension hf_drt_adapt):
  - drafter: fused multi-step draft decode disabled -> the draft loop is per step from Python (one FULL graph per step);
    after draft step 2 one scalar GPU->CPU sync reads q1*q2 (q = draft top-1 softmax prob = sigmoid of the estimator's log-odds
    feature) and, below the threshold, stops (draft 3 not computed) -> FRESH signal, saves the draft step and the verify token;
  - verify: get_num_tokens returns the decided k (2 or 3) -> exact T=3 / T=4 FULL graphs; no padded slots (the hook's union
    counts only real window tokens, checked by the T-histogram); upstream cost profiling skipped;
  - exactness: verification unchanged (rejection sampler, greedy); a 2-draft window commits min(accepted, 2) + 1 tokens, the
    same tokens the 3-draft window would have committed up to that point. Only the target's window size changes (as between
    MTP-2 and MTP-3 boots).
  - modes switchable at run time (drt_adapt.req): fixed 3, fixed 2, pre THR, post THR (draft 3 always, verify 3 iff
    q1*q2*q3 >= THR), presync 3 (always 3 + the sync, measures its cost). Per-cycle ring (q1 q2 q3 num_sampled num_rejected mode k)
    for offline threshold / oracle analysis.
