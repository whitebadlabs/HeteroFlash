# 2026-11-25 mtp: is the GLM-5.3-Flash MTP draft path buggy, and does draft-layer precision cost acceptance?
Hook: bench/dualrt/hook_mtp (copy of hook_gpuopt, extension hf_drt_mtp). Boot: boot_mtp.sh; runner run_mtp_speed.sh (copy of
run_go_speed.sh, results here); aggregation mtp_agg.py (draft-weighted per-position acceptance from the client jsonl).
Scratch: /data/heteroflash/cache/mtp (l45_bf16.safetensors = the 25 non-expert layer-45 tensors of the official BF16
checkpoint, 370 MB; cmp_l45.py; patch_mtp.py; image source copy src/).

## 1. Code review (image local/hf-spark-native:1)
- vLLM: fork local-inference-lab/vllm ref dev/karmic-kraken, commit 8244d1c44 (build 2026-10-15), wheel 0.1.dev21830. The commit is
  not in any local clone, so PR inclusion is judged by code fingerprints:
  - #47448 (recycle the post-final-norm hidden, one norm): PRESENT in models/glm5next/nvidia/mtp.py. The layer fuses residual add +
    shared_head.norm and returns (h, h); compute_logits/get_top_tokens apply the head only. The target passes self.norm(h) (post-norm)
    as the step-0 hidden, so every draft step feeds hnorm a post-norm hidden (the convention #45895 fixed for GLM-5.2).
  - #45895 (MTP layer always builds a full indexer; skip pattern only for the backbone): equivalent present. Glm5NextDecoderLayer is
    built with is_mtp_layer=True and its own Glm5NextPooledIndexer; set_skip_topk toggles at run time.
  - #44420 / #47238 (index_share_for_mtp_iteration, compacted top-k reuse): PRESENT in the V2 runner path that serving uses
    (VLLM_USE_V2_MODEL_RUNNER=1): v1/worker/gpu/spec_decode/mtp/speculator.py sets skip_topk False on step 0, compacts the top-k rows
    to each request's last token (compact_topk_indices), reuses them on steps 1+ (skip True) and restores afterwards, plus QSA
    interval snapshot/restore. autoregressive/speculator.py unpacks the (logits_hidden, recycle_hidden) tuple.
  - Draft step 0 runs MLA attention on every verified token (fills the MTP KV/index caches) and compacts to the request tail before
    the MoE (output_indices), so the draft MoE runs at T = 1.
- Checkpoint (full_iq2xxs_nvfp4attn_sd) layer 45 vs the official BF16 copy (cmp_l45.py): eh_proj, enorm, hnorm, all layer norms,
  shared_head.norm, router gate + bias, kv_b_proj and all indexer tensors are BIT-EXACT. q_a, kv_a, q_b, o_proj and the shared expert
  are NVFP4 W4A16 (relative Frobenius weight error 0.093-0.095 each: correct NVFP4, no conversion error); routed experts IQ2_XXS.
  The MTP block has no mHC parameters in either checkpoint (plain residual block) and the model code treats it that way. lm_head is
  shared (no separate MTP head); the hook's draft argmax uses the target's MXFP8 lm_head bytes (FR-Spec off), so draft head = target head.
- Verdict of the code review: no bug in the MTP model/caller path; all upstream fixes are in (as fork equivalents).

## 2. Acceptance before (existing serve logs, vLLM SpecDecoding metrics, draft-weighted)
| boot | drafts | per-position (unconditional) | conditional | mean accepted + 1 |
|---|---|---|---|---|
| 2026-11-23 trs | 34,617 | 0.831 / 0.620 / 0.443 | 0.831 / 0.747 / 0.714 | 2.89 |
| 2026-11-24 go2a | 22,704 | 0.817 / 0.598 / 0.417 | 0.817 / 0.732 / 0.698 | 2.83 |
| 2026-11-24 go2g | 22,342 | 0.824 / 0.612 / 0.430 | 0.824 / 0.743 / 0.702 | 2.87 |
Published references: healthy MI355X k=5 run, per-position 0.778 falling to 0.111; GLM-5.2 after #45895 mean acceptance length ~4
of k=5 (~60% per draft); GLM-5.2 AMD recipe 3.62 of 5. Ours: 0.82 at position 1 (above 0.778) and 62% of k=3 drafts accepted. No sign
of the 0%-acceptance (#59724) or head-noise (#55605) failure modes. Outputs are NOT paired between points: the text diverges after
~25-1500 chars even between rounds of one point (the window union makes the target depend on the drafts), so draft changes are
compared over many requests, not token by token.

## 3. Precision probes (same boot, run-time switches, CUDA graphs, warm-up + 3 interleaved rounds)
Boot mtpp2 (run_probe2.sh): GO=kvb,nvg, base opt "1 1 3 0" = the final gpuopt config (tier + kvb MXFP8 + nvg; HF_SPLIT_RW
kvb=2,eh=4,nvq=2,nvo=4; top-4 + union + x64 mean, A 0.5, gates "1 0 0"). Slots 4-6 switch only the draft layer:
opt[4] MTP routed experts (0 IQ2_XXS / 1 Q4_K masked / 2 Q4_K select), opt[5] MTP dense projections (0 NVFP4 / 1 BF16 from the
official checkpoint), opt[6] MTP kv_b absorb (0 BF16 / 1 MXFP8 as before). Acceptance is weighted by drafts from the client jsonl
(mtpp2_agg.json); ms/cycle "robust" drops requests >= 100 ms/cycle. SPEED CAVEAT: in this probe boot every point, ref included, runs
the BF16 F.linear copies and the layer-45 MoE wrapper (both paths computed, output selected), so ms/cycle and tok/s here are
probe-overhead numbers and only acceptance is meaningful. The standing reference speed stays go2g fin: 40.3 tok/s, 72.0 ms/cycle,
2.90 committed/cycle (results/2026-11-24-gpuopt). "bf ms = ref ms" is equal by construction, not evidence that BF16 is free.
| point | opt | per-position (uncond.) | conditional | accepted + 1 | committed/cycle r1/r2/r3 (median) | robust ms/cycle (median) | tok/s (median) |
|---|---|---|---|---|---|---|---|
| ref (draft path as now) | 1 1 3 0 0 0 1 | 0.832 / 0.627 / 0.435 | 0.832 / 0.754 / 0.693 | 2.894 | 2.912 / 2.921 / 2.881 (2.912) | 76.4 | 37.82 |
| q4ks: Q4_K MTP experts | 1 1 3 0 2 0 1 | 0.827 / 0.597 / 0.415 | 0.827 / 0.722 / 0.695 | 2.839 | 2.844 / 2.858 / 2.844 (2.844) | 78.6 | 36.12 |
| bf: BF16 MTP dense projections | 1 1 3 0 0 1 1 | 0.836 / 0.633 / 0.443 | 0.836 / 0.757 / 0.700 | 2.912 | 2.936 / 2.925 / 2.905 (2.925) | 76.7 | 38.15 |
| q4k (masked b12x) / all | 1 1 3 0 1 x x | 0 / 0 / 0 | - | 1.00 | 1.003 | 77.4 | 12.9 (broken, see below) |
Notes:
- Q4_K path check: the hook q4k kernel + glist/gw construction match a gguf-py dequantized fp32 reference to 7e-7 (test_q45.py, layers
  45 and 44, T 1/2/4); blk.45 Q4_K experts are the right experts (rel. error 0.072 vs the official BF16 expert, ~1.4 vs neighbours;
  cmp_q4.py). The masked variant opt[4]=1 (b12x MoE fed one dummy expert id at weight 0 so it costs ~nothing, plus the Q4_K sum) gives
  ZERO acceptance; the cause was not identified (the b12x output for that input is evidently not ~0, but this was not inspected).
  opt[4]=1 is BROKEN - do not use. The select variant opt[4]=2 (b12x still runs, its output discarded) gives normal acceptance.
  The Q4_K output was not compared with the b12x output inside the server (only kernel + weights offline); position-1 acceptance
  holding (0.827 vs 0.832) makes a gross error unlikely, but in-server equivalence is unverified.
  First probe boot mtpp (stopped after round 1) had the same masked bug in both Q4_K points; its ref/bf rounds agree with mtpp2.
- BF16 dense: the projections differ from NVFP4 by 7-10% (relative, on live activations) yet acceptance moves +0.018 accepted tokens
  per cycle (+0.6%) here, and the sign flips between boots (mtpp round 1-2: bf 2.893 vs ref 2.909; mtpp2: bf 2.912 vs ref 2.894),
  so it is noise.
- Q4_K experts: no gain measured (position 1 flat at 0.827 vs 0.832; accepted+1 2.839 vs 2.894). The 2-bit IQ2 draft experts are not what
  limits acceptance.
- Noise: outputs diverge between points (no token pairing); round spread of committed/cycle within a point is ~0.04.

## 4. KDA o_proj on rgemv (item 4)
hook_mtp logs first use per projection kind: "nvg rgemv path active: nvq (T 4, N 24576, K 4096)" and "nvo (T 4, N 4096, K 8192)";
zero "fallback at decode size" lines over the whole mtpp2 boot (mtpp2_serve.log). Both KDA projections run on rgemv in the gpuopt
config; there is no missing ~1 ms to recover. (The L2-prefetch pre-reduce hook that the replaced RowParallelLinear.forward skips is
disabled on GB10 anyway: VLLM_GLM53_L2_PREFETCH defaults on only for SM 12.0.)

## Verdicts
| item | finding | verdict |
|---|---|---|
| MTP bug (norm loop / indexer / hidden reuse) | all upstream fixes present as fork equivalents; checkpoint tensors bit-exact; acceptance at or above published healthy numbers | NO BUG |
| MTP routed experts IQ2 -> Q4_K (4.1 GB GPU) | no gain measured (accepted+1 2.894 -> 2.839; pos 1 0.832 -> 0.827); in-server equivalence unverified; cheap masked variant broken | NO-GO |
| MTP dense NVFP4 -> BF16 (250 MB) | accepted+1 2.894 -> 2.912 (+0.6%, within noise); a real BF16 path would add GEMV time | NO-GO |
| MTP kv_b BF16 vs MXFP8, and the combined upper bound (Q4_K + BF16 + kv_b BF16) | NOT MEASURED: both only ran inside "all", which used the broken masked mode | open; one boot with points "1 1 3 0 2 1 0" and "1 1 3 0 0 0 0" would settle it |
| KDA o_proj rgemv | live | nothing to fix |
No new hook is adopted; the reference stays the gpuopt final config (go2g fin: 40.3 tok/s, 2.90 committed/cycle, 72.0 ms/cycle).
Where the draft side could still give tok/s: acceptance here is limited by the MTP head itself (conditional 0.83 / 0.75 / 0.69 for
a k=3 recycled single layer), not by the quantization of the dense projections or the routed experts. The remaining draft lever is depth: with conditional ~0.69 at position 3, a 4th
draft (MTP_N=4) would add roughly 0.435 * 0.68 = ~0.30 committed tokens per cycle (+10%) at the cost of one more draft step and a
T=5 verify window (larger expert union, CPU exchange); worth a two-boot A/B (MTP_N is a boot setting). k=3 caps at 4 tokens per
cycle; 50 tok/s at ~72-76 ms/cycle would need 3.6-3.8 committed, which no draft-precision change reaches.

Housekeeping: cache/mtp/exp5_bf16.safetensors (3 expert tensors, used by cmp_q4.py; one is layer 44 as a control) was deleted after
the check. At the end of this task the Spark had a container wb-delete75-build (node:22) that is not from this task; left alone.
