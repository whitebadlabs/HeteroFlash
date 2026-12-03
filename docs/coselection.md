# Expert co-selection: where it pays

Trace-driven CPU simulations, 2026-12-02. Technical report: section "Temporal co-selection for offloaded expert
caches" in [paper/heteroflash.pdf](../paper/heteroflash.pdf).

## Bottom line

- **One setting gives a real, attributable gain: co-selection-aware eviction for an offloaded GPU expert cache at
  batch 1.** It is lossless: only the choice of which expert to evict changes.
- **The working signal is temporal.** The experts one token uses predict which experts the next few tokens need.
  Same-token pairs add nothing as an eviction signal.
- **Expert-parallel (EP) pairing is conditional.** It helps only when a batch's task mix matches calibration.
- **Prefetch, SSD layout and prefill-fitted placement built on co-selection are no-go.**
- All numbers are from a simulation over routing traces. The timing model is uncalibrated, and a GPU A/B is pending.

## Background

[Patterns behind Chaos](https://arxiv.org/abs/2510.05497) (ISCA 2026) showed that expert routing has structure: experts
have partners. Our earlier study ([studies/expert-correlation](../studies/expert-correlation)) found that grouping
partners on one GPU unbalances load. This study asks where co-selection does pay.

## The eviction rule

[SGLang Paged Experts](https://www.lmsys.org/blog/2026-12-02-paged-experts/) keeps K of each layer's experts in GPU
slots and all of them in host RAM. It replaces slots by LRU and pre-copies the next layer's experts predicted by
router replay.

The rule replaces LRU's choice of victim. When a slot must be freed, each cached expert `e` gets a linear score over:

- log age;
- log calibration frequency;
- temporal co-selection: the sum, over the experts `a` the current token uses in this layer, of
  `log lift(a now -> e within the next H tokens)`.

The expert with the lowest score is evicted. The weights come from a logistic fit for "e is used in this layer within
H tokens" on calibration data.

## Setup

- **Traces:** routing ids only (no hidden states), six models. Each trace is split by prompt into calibration and
  holdout. Everything fitted uses calibration only.

  | model | experts | top-k | MoE layers | holdout decode tokens |
  |---|---|---|---|---|
  | GLM-5.3-Flash | 288 | 8 | 42 | 16.0K |
  | Qwen3.6-35B-A3B | 256 | 8 | 40 | 55.9K |
  | Qwen3-30B-A3B | 128 | 8 | 48 | 63.1K |
  | gpt-oss-120b | 128 | 4 | 36 | 68.9K |
  | DeepSeek-V2-Lite | 64 | 6 | 26 | 48.9K |
  | DeepSeek-V4-Pro | 384 | 6 | 61 | 8.2K |

- **Hyperparameters:** chosen on a dev split inside calibration. Horizon H = 4 moved fewer bytes than H = 16 for 5 of
  6 models (GLM a tie), so H = 4 is used for all holdout numbers.
- **Simulator:**
  - a per-layer GPU cache of K slots, persistent across requests, warm-started with the hottest calibration experts;
  - one PCIe 5 x16 link (50 GB/s, 8 us per copy) used in issue order: this layer's demand copies, then the next
    layer's pre-copy, with no priority or cancel;
  - experts at 4.25 bits per weight.
- **Router replay:** routing-id traces cannot replay the router, so the pre-copy is modelled. Each true next-layer
  expert is kept with probability 0.75, and the rest are replaced by the best co-selection guesses. The modelled used
  fraction (0.70-0.74) matches the 0.745 we measured live in SGLang (GLM-4.5-Air, K = 48).
- **Bar, set before the holdout run:** at least 15% less stall or bytes than LRU with the same pre-copy, at a realistic K.

## Results

Holdout, K = 25% of each layer's experts, against LRU with the same modelled router-replay pre-copy:

| model | bytes moved | stall | verdict |
|---|---|---|---|
| Qwen3-30B-A3B | -13.0% | -20.6% | pass |
| gpt-oss-120b | -16.4% | -20.7% | pass |
| Qwen3.6-35B-A3B | -13.1% | -21.9% | pass |
| DeepSeek-V2-Lite | -5.3% | -6.8% | fail |
| GLM-5.3-Flash | -1.8% | -2.4% | fail |
| DeepSeek-V4-Pro | -11.6% | -19.5% | fail: not attributable (see below) |

- At K = 37.5% the three passing models reach -23 to -27% stall and -15 to -19% bytes.
- Stall falls more than bytes, because better eviction also protects pre-copied experts.
- DeepSeek-V4-Pro: recency and frequency alone give the same cut (-10.8% / -19.6%), so the gain is frequency, not
  co-selection. The row is also hypothetical (the model does not fit in RAM) and has only 8.2K holdout tokens.
- Without pre-copy the rule gives about the same cuts, so the conclusion does not depend on the pre-copy model.

**Controls (is it really co-selection?)**

- A **shuffled** partner table is worse than LRU.
- A **local-frequency** control (an exponential average of recent uses, the LRU-K / ARC signal), holdout, K = 25%,
  MB moved per token:

  | model | LRU | + local frequency | + local frequency + co-selection |
  |---|---|---|---|
  | Qwen3-30B-A3B | 294.2 | 271.0 | 249.1 |
  | gpt-oss-120b | 553.1 | 505.3 | 472.8 |
  | Qwen3.6-35B-A3B | 163.0 | 156.4 | 143.6 |
  | DeepSeek-V2-Lite | 482.0 | 470.7 | 446.4 |
  | GLM-5.3-Flash | 1660.9 | 1624.3 | 1607.3 |

  Co-selection removes 5-8% more bytes on four models and only 1% on GLM. The control's decay was fixed at 0.9 and
  not tuned, so this margin may be overstated.
- **Feature ablation** (Qwen3-30B): dropping the same-token partner feature changes nothing; dropping the temporal
  feature loses almost all of the gain.
- An offline **Belady** bound shows about 45% headroom; the rule captures about a third of it on the passing models.

## Caveats

- **Speed is uncalibrated.** The timing model gives +6 to +13% tok/s over the better of LRU and LRU with pre-copy when
  the link is the bottleneck, and near zero when compute is 4x larger. It predicts that pre-copy hurts, but measured
  pre-copy helps (SGLang, GLM-4.5-Air, K = 48: +1.9%). Bytes and misses do not depend on the timing model.
- **Next step:** a GPU A/B on Qwen3-30B and gpt-oss-120b at K of about 25-37.5%.
- The rule needs a per-model calibration table. An online-learned table would remove that need; it is untested.
- GLM-5.3-Flash has the weakest temporal signal of the six models.

## Expert-parallel pairing (conditional)

Same traces, 8 and 16 simulated GPUs, vLLM's DefaultEplbPolicy as the base. "Paired" puts co-selected experts on one
GPU; a greedy per-batch planner then copies the hottest experts to the least-loaded GPUs.

- **Mixed-task batches** (same task mix as calibration), 8 GPUs, copy budget 2% of the experts: sends -17 to -30% vs
  DefaultEplbPolicy at p95 batch imbalance 1.04-1.09, on five models. That is 13-25% fewer sends than vLLM's static
  redundancy at the same budget (3 of 5 models clear 15%).
- **It fails** once half of a batch comes from one task (p95 1.18-1.78), and in single-task batches at a small budget
  (p95 1.36-2.66). This matches the earlier negative result, which measured single-task batches.
- **Planner churn:** the greedy planner re-copies 85-97% of its slots every batch. For large experts that traffic is
  about as large as the dispatch it saves (GLM: about 138 MB of copies vs a 153 -> 130 MB dispatch cut per
  layer-batch). It needs a planner with hysteresis before it is a real gain.
- The greedy planner was revised once after the first holdout run. Every arm uses the same planner.
- Sends are a proxy for all-to-all time.

## No-go

- **Co-selection prefetch:** cross-layer prefetch (-16 to -37% tok/s, only 20-45% of prefetched experts used),
  partner-on-miss (+10-21% bytes with replay), and NVMe-to-RAM staging 2-4 layers ahead (every cell worse).
- **SSD co-layout** (partners stored together, one larger read): the drive is bandwidth-bound for reads of 1-4 MB and
  up, our experts are 1.7-35 MB, and partners are used only 10-37% of the time.
- **Prefill-fitted EP placement:** fewer sends saved than the calibration fit, and worse balance (p95 1.36-1.87).
- **Same-token pairs as an eviction signal:** weight about zero.
