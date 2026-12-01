# 2026-11-26 expert budget: per-layer K (a) vs per-(layer, expert) K (b) at equal executed picks
Goal: lower HeteroFlash KL at the same speed by spending the expert budget where it
matters. Reference = gpuopt final config (top-4 + union + x64 mean, A 0.5 B -1, NRES 112, MTP-3, tier + kvb MXFP8 + nvg).

## Design (hook bench/dualrt/hook_budget = copy of hook_late, extension hf_drt_budget)
- Deviation: copied from hook_late (not hook_gpuopt). Its LD 0 reference matched gpuopt speed (71.8 vs 72.0 ms/cycle, 11-25) and
  late_sel already reads the per-layer K, so the late-pick combinations run on the same boot with no extra code.
- (a) per-layer K needs no kernel change: drt_drop.req "json {layer: K, ...} 0 0 1 1 0 0 0" (all 42 layers listed).
- (b) tier_kernel takes a per-(layer, expert) core-rank table kx (device buffer [42, 288] int32, CUDA-graph safe; -1 = layer K):
  a pick is core iff rank < kx[L][e]. This covers the keep-set (kx 5/6/8 > K) and the inverse rule (kx 3 < K) in one table. Union, mean
  and late rules are unchanged. Request drt_kx.req "none" | "csv PATH" (layer,expert,k). Only decode windows (T <= 16); prefill uses layer K.
- Counters: tier stats now 12 fields (+ tokens, executed picks, core picks, union picks), so budgets are measured as EXECUTED
  picks per token (core + union), mean over layers 3-44, not nominal K. U / GPU / CPU experts per layer-window are reported too.
- Offline: budget_model.py tables = routing sim from xcap_imx5 (10,240 tokens/layer, T=4 windows). With the union rule an
  expert's executed picks in a window depend only on its own min rank, so cost is separable per (layer, expert) (sim vs live U at K4:
  11.86 vs 11.47 per layer-window). budget_model.py alloc = allocation (below).
- Unit test test_budget.py: kx empty / -1 / = K bitwise equal to hook_late's tier (random + captured windows, opt 0/1); random kx vs a
  Python reference (ids_x, ids_m, the 4 new counters); CUDA graph replay picks up a changed kx buffer.

## Allocation (fixed before results)
- Calibration sweep on the subset boot bq1 (7 chunks, agree, NRES 0, opt 0 1 3 0): ref (K 4) and, per band, the band at K 3 and K 5
  with the rest at 4 (signed subset-KL change vs Q8 and executed-pick change, both measured). Bands: B1 3 | B2 4-8 | B3 9-16 | B4 17-24 |
  B5 25-33 | B6 34-41 | B7 42-44 (dq8 map: 3 very sensitive, 9-24 sensitive, 25-41 tolerant, 42-43 sensitive). dq8 alone is not
  used: Spearman(dq8, weak-pick energy) = 0.14 (analysis2), layer 3 being the clearest conflict.
- (a) per band K in {3,4,5,6} (K6 = measured K5 + model 5->6), exhaustive over 4^7 combinations, minimum summed measured dKL at
  executed picks <= target. (am) same per layer from the value model (Lagrangian).
- (b) per (layer, expert) kx in {3,4,5,6,8}, Lagrangian on the value model at the same target. Value of executing a pick instead of the
  mean stand-in: u[L,e,r] = alpha_band x g, g = per-pick (err_tabx - err_q4) from analysis2/expert_map.csv (rank 4 and ranks 5-7,
  shrunk to the layer mean with N0 20) / layer mean MoE energy per token; rank 3 = beta_band x g(rank 4). alpha from the band's measured
  K4->K5 change, beta from its K4->K3 change. Deviation: the brief said err_skip - err_tabx; picks dropped here get the x64 mean, so the
  saving of keeping one exact is err_tabx - err_q4 (err_skip - err_tabx is near zero or negative and would rank noise).
- Budgets (live executed picks per token): 40 = ref; 35 = midway between ref and uniform K3 (estimated from the band sums); 325 = 3/4 of the way.
- Late combination: a35 / am35 / b35 also run with late depth 2 (ranks K_L, K_L+1 one layer late, like L32) -> "<name>L2".

## Decision rules (fixed before results)
- Speed boot bs1 (same hook, warm-up + 5 interleaved rounds, stall filter as robust_ms.py, medians): ref; at each budget the
  lower-subset-KL of a/am, and b; the lowest-KL L2 variant.
- Full 41-chunk boot bqf (ref + up to 2 candidates; c = 0.0853 / subset ref): quality candidate = speed >= 0.98 x ref and
  c x subset dKL <= -0.006 (lowest KL); speed candidate = speed >= 1.04 x ref and subset KL <= ref + 0.002 (fastest).
- GO: keep if, at speed within -2% of the same-boot reference, full KL drops by >= 0.008 with no domain over 0.15;
  or if at full KL <= the reference's it is >= 4% faster.

## Files
hook_budget/, test_budget.py, budget_model.py, budget_cal.py, budget_decide.py, budget_agg.py, budget_point.sh, boot_budget.sh,
run_budget_quality.sh, run_budget_speed.sh, run_budget_chain.sh (tmux -L hbu; log chain.log, ends BUDGET_ALL_DONE). Sim tables and map copies:
/data/heteroflash/cache/budget/ (sim_tables.npz, expert_map.csv, layer_summary.json). kx tables: results/2026-11-17-dualrt/budget_kx/.

## Chain results 10:10:16Z (appended by run_budget_chain.sh)
### Unit test
{"equiv_random": [36000, 0], "equiv_captured": [2100, 0], "kx_vs_ref": [3000, 0], "graph_ok": true, "all_ok": true}
### Subset quality bq1 (7 chunks, agree; exec picks/token = executed (core + union) picks per token, mean over layers 3-44)
| pass | overall KL | vs ref | worst domain | writing_chat | knowledge_qa | math | code | multilingual | instruction_following | long_context | exec picks/token (mean of layers) | U experts/layer-window | GPU / CPU experts per layer-window | mean picks/token (all layers) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 0.0667 | +0.0000 | instruction_following 0.098 | 0.056 | 0.091 | 0.065 | 0.056 | 0.041 | 0.098 | 0.061 | 4.804 | 11.47 | 0.00 / 11.47 | 134.2 |
| B1_k3 | 0.0651 | -0.0016 | instruction_following 0.094 | 0.056 | 0.086 | 0.068 | 0.051 | 0.041 | 0.094 | 0.061 | 4.779 | 11.39 | 0.00 / 11.39 | 135.3 |
| B1_k5 | 0.0653 | -0.0014 | instruction_following 0.090 | 0.059 | 0.090 | 0.069 | 0.052 | 0.038 | 0.090 | 0.058 | 4.827 | 11.56 | 0.00 / 11.56 | 133.3 |
| B2_k3 | 0.0666 | -0.0002 | instruction_following 0.094 | 0.060 | 0.088 | 0.068 | 0.056 | 0.040 | 0.094 | 0.061 | 4.685 | 11.05 | 0.00 / 11.05 | 139.2 |
| B2_k5 | 0.0640 | -0.0028 | instruction_following 0.087 | 0.057 | 0.086 | 0.064 | 0.052 | 0.041 | 0.087 | 0.060 | 4.918 | 11.89 | 0.00 / 11.89 | 129.4 |
| B3_k3 | 0.0734 | +0.0067 | instruction_following 0.109 | 0.065 | 0.096 | 0.074 | 0.056 | 0.045 | 0.109 | 0.069 | 4.622 | 10.91 | 0.00 / 10.91 | 141.9 |
| B3_k5 | 0.0605 | -0.0062 | instruction_following 0.083 | 0.053 | 0.081 | 0.063 | 0.052 | 0.036 | 0.083 | 0.056 | 4.972 | 12.04 | 0.00 / 12.04 | 127.2 |
| B4_k3 | 0.0810 | +0.0143 | long_context 0.114 | 0.068 | 0.099 | 0.075 | 0.054 | 0.046 | 0.111 | 0.114 | 4.622 | 10.97 | 0.00 / 10.97 | 141.9 |
| B4_k5 | 0.0601 | -0.0066 | instruction_following 0.082 | 0.053 | 0.081 | 0.061 | 0.048 | 0.040 | 0.082 | 0.055 | 4.968 | 11.97 | 0.00 / 11.97 | 127.3 |
| B5_k3 | 0.0724 | +0.0057 | instruction_following 0.102 | 0.066 | 0.098 | 0.075 | 0.058 | 0.044 | 0.102 | 0.065 | 4.599 | 10.96 | 0.00 / 10.96 | 142.8 |
| B5_k5 | 0.0628 | -0.0039 | instruction_following 0.093 | 0.053 | 0.085 | 0.062 | 0.050 | 0.038 | 0.093 | 0.059 | 4.990 | 11.99 | 0.00 / 11.99 | 126.4 |
| B6_k3 | 0.0693 | +0.0026 | instruction_following 0.099 | 0.062 | 0.094 | 0.068 | 0.055 | 0.041 | 0.099 | 0.065 | 4.623 | 11.00 | 0.00 / 11.00 | 141.8 |
| B6_k5 | 0.0653 | -0.0014 | instruction_following 0.097 | 0.056 | 0.087 | 0.064 | 0.055 | 0.040 | 0.097 | 0.059 | 4.970 | 11.96 | 0.00 / 11.96 | 127.2 |
| B7_k3 | 0.0697 | +0.0030 | instruction_following 0.104 | 0.060 | 0.092 | 0.068 | 0.057 | 0.039 | 0.104 | 0.067 | 4.734 | 11.29 | 0.00 / 11.29 | 137.2 |
| B7_k5 | 0.0651 | -0.0017 | instruction_following 0.094 | 0.055 | 0.090 | 0.063 | 0.056 | 0.040 | 0.094 | 0.058 | 4.869 | 11.67 | 0.00 / 11.67 | 131.5 |
| a40 | 0.0637 | -0.0030 | knowledge_qa 0.092 | 0.062 | 0.092 | 0.066 | 0.059 | 0.033 | 0.074 | 0.061 | 4.761 | 11.51 | 0.00 / 11.51 | 136.0 |
| am40 | 0.0628 | -0.0039 | knowledge_qa 0.091 | 0.061 | 0.091 | 0.063 | 0.055 | 0.038 | 0.074 | 0.059 | 4.800 | 11.58 | 0.00 / 11.58 | 134.4 |
| b40 | 0.0616 | -0.0051 | knowledge_qa 0.083 | 0.059 | 0.083 | 0.062 | 0.057 | 0.041 | 0.071 | 0.059 | 4.771 | 11.63 | 0.00 / 11.63 | 135.6 |
| a35 | 0.0814 | +0.0146 | long_context 0.109 | 0.074 | 0.106 | 0.075 | 0.058 | 0.046 | 0.101 | 0.109 | 4.274 | 9.97 | 0.00 / 9.97 | 156.5 |
| a35L2 | 0.0653 | -0.0014 | knowledge_qa 0.097 | 0.055 | 0.097 | 0.058 | 0.059 | 0.033 | 0.060 | 0.095 | 4.274 | 9.99 | 0.00 / 9.99 | 156.5 |
| am35 | 0.0761 | +0.0093 | knowledge_qa 0.108 | 0.072 | 0.108 | 0.075 | 0.060 | 0.048 | 0.099 | 0.069 | 4.309 | 10.09 | 0.00 / 10.09 | 155.0 |
| am35L2 | 0.0580 | -0.0087 | knowledge_qa 0.089 | 0.055 | 0.089 | 0.058 | 0.058 | 0.029 | 0.064 | 0.053 | 4.308 | 10.11 | 0.00 / 10.11 | 155.1 |
| b35 | 0.0747 | +0.0079 | knowledge_qa 0.104 | 0.070 | 0.104 | 0.072 | 0.060 | 0.046 | 0.097 | 0.073 | 4.308 | 10.15 | 0.00 / 10.15 | 155.1 |
| b35L2 | 0.0673 | +0.0006 | long_context 0.101 | 0.058 | 0.091 | 0.060 | 0.052 | 0.040 | 0.069 | 0.101 | 4.306 | 10.17 | 0.00 / 10.17 | 155.1 |
| a325 | 0.0857 | +0.0189 | instruction_following 0.122 | 0.082 | 0.106 | 0.084 | 0.070 | 0.049 | 0.122 | 0.087 | 4.023 | 9.22 | 0.00 / 9.22 | 167.0 |
| am325 | 0.0896 | +0.0229 | long_context 0.125 | 0.081 | 0.113 | 0.084 | 0.066 | 0.043 | 0.115 | 0.125 | 4.065 | 9.35 | 0.00 / 9.35 | 165.3 |
| b325 | 0.0824 | +0.0157 | instruction_following 0.109 | 0.081 | 0.107 | 0.079 | 0.068 | 0.050 | 0.109 | 0.083 | 4.072 | 9.41 | 0.00 / 9.41 | 165.0 |
### Allocation (alloc_bq1/alloc.json summary)
targets (live exec picks/token): {'40': 4.804, '35': 4.323, '325': 4.083} | sim->live 1.0
- B1 layers 3-3: dKL K3 -0.0016 (exec -0.025), K5 -0.0014 (exec +0.024), alpha 2.7457, beta 0.50
- B2 layers 4-8: dKL K3 -0.0002 (exec -0.118), K5 -0.0028 (exec +0.114), alpha 0.0367, beta 0.50
- B3 layers 9-16: dKL K3 +0.0067 (exec -0.182), K5 -0.0062 (exec +0.169), alpha 0.0372, beta 0.95
- B4 layers 17-24: dKL K3 +0.0143 (exec -0.181), K5 -0.0066 (exec +0.165), alpha 0.0227, beta 2.13
- B5 layers 25-33: dKL K3 +0.0057 (exec -0.204), K5 -0.0039 (exec +0.186), alpha 0.0200, beta 1.32
- B6 layers 34-41: dKL K3 +0.0026 (exec -0.181), K5 -0.0014 (exec +0.167), alpha 0.0090, beta 1.69
- B7 layers 42-44: dKL K3 +0.0030 (exec -0.070), K5 -0.0017 (exec +0.065), alpha 0.0258, beta 1.63
- a40: pred KL 0.0564, pred exec 4.759, U 11.86 {'B1': 3, 'B2': 3, 'B3': 5, 'B4': 6, 'B5': 3, 'B6': 3, 'B7': 4} 
- a35: pred KL 0.0732, pred exec 4.276, U 10.32 {'B1': 3, 'B2': 3, 'B3': 4, 'B4': 4, 'B5': 3, 'B6': 3, 'B7': 4} 
- a325: pred KL 0.0828, pred exec 4.024, U 9.56 {'B1': 3, 'B2': 3, 'B3': 3, 'B4': 4, 'B5': 3, 'B6': 3, 'B7': 3} 
- a_model40: pred KL 0.0577, pred exec 4.800, U 11.94  
- a_model35: pred KL 0.0736, pred exec 4.311, U 10.45  
- a_model325: pred KL 0.0849, pred exec 4.068, U 9.69  
- b40: pred KL 0.0548, pred exec 4.804, U 12.10  {'3': 6430, '4': 1226, '5': 3081, '6': 78, '8': 1281}
- b35: pred KL 0.0713, pred exec 4.323, U 10.54  {'3': 8375, '4': 1599, '5': 1862, '6': 12, '8': 248}
- b325: pred KL 0.0825, pred exec 4.083, U 9.78  {'3': 9613, '4': 2071, '5': 364, '6': 5, '8': 43}
### Speed bs1
| point | rounds | tok/s med (per round) | vs ref | committed/cycle | ms/cycle | exec picks/token | experts/layer-window U (GPU / CPU) | MoE blocked ms/win | late blocked | main server ms | server ms/win | dropped req |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 5 | 39.93 (38.8 / 39.3 / 40.1 / 40.2 / 39.9) | +0.0% | 2.904 | 73.0 | 4.69 | 11.88 (4.80 / 7.08) | 10.89 | 0.00 | 0.628 | 26.4 | 0/0/0/0/0 |
| am40 | 5 | 39.42 (40.1 / 39.3 / 39.2 / 39.6 / 39.4) | -1.3% | 2.870 | 73.0 | 4.71 | 11.93 (4.86 / 7.06) | 10.26 | 0.00 | 0.626 | 26.3 | 0/0/0/0/0 |
| b40 | 5 | 38.20 (37.6 / 35.6 / 38.2 / 38.2 / 38.5) | -4.3% | 2.793 | 73.4 | 4.71 | 12.13 (4.98 / 7.15) | 10.08 | 0.00 | 0.629 | 26.5 | 0/4/0/0/0 |
| am35 | 5 | 41.22 (40.8 / 41.6 / 41.2 / 41.2 / 41.0) | +3.2% | 2.896 | 70.3 | 4.21 | 10.43 (4.15 / 6.29) | 10.63 | 0.00 | 0.566 | 23.8 | 0/0/0/0/0 |
| b35 | 5 | 41.61 (38.6 / 40.7 / 41.8 / 41.6 / 41.6) | +4.2% | 2.937 | 70.9 | 4.23 | 10.61 (4.23 / 6.38) | 10.54 | 0.00 | 0.573 | 24.1 | 4/2/0/0/0 |
| a325 | 5 | 42.29 (41.5 / 42.4 / 42.3 / 42.7 / 42.2) | +5.9% | 2.912 | 68.8 | 3.91 | 9.53 (3.70 / 5.83) | 11.10 | 0.00 | 0.530 | 22.3 | 0/0/0/0/0 |
| b325 | 5 | 40.12 (41.6 / 39.3 / 39.6 / 40.1 / 40.4) | +0.5% | 2.797 | 69.6 | 4.00 | 9.73 (3.83 / 5.90) | 11.30 | 0.00 | 0.540 | 22.7 | 0/2/2/0/0 |
| am35L2 | 5 | 37.52 (36.6 / 37.6 / 38.1 / 37.5 / 37.5) | -6.0% | 2.926 | 78.0 | 4.21 | 10.46 (4.13 / 6.32) | 18.04 | 0.03 | 0.567 | 42.7 | 0/0/0/0/0 |
### Full-eval selection
{
 "c": 1.27815519075414,
 "rows": {
  "ref": {
   "speed": 1.0,
   "kl": 0.06673680990934372,
   "dkl_full_est": 0.0
  },
  "am40": {
   "speed": 0.9872276483846733,
   "kl": 0.06284309178590775,
   "dkl_full_est": -0.004976776030803159
  },
  "b40": {
   "speed": 0.9566741798146757,
   "kl": 0.06161954998970032,
   "dkl_full_est": -0.006540652328730328
  },
  "am35": {
   "speed": 1.0323065364387678,
   "kl": 0.07606752961874008,
   "dkl_full_est": 0.011926107830036921
  },
  "b35": {
   "speed": 1.0420736288504884,
   "kl": 0.07466989010572433,
   "dkl_full_est": 0.010139707631672755
  },
  "a325": {
   "speed": 1.0591034310042575,
   "kl": 0.08565718680620193,
   "dkl_full_est": 0.024183177941744034
  },
  "b325": {
   "speed": 1.0047583270723766,
   "kl": 0.08243077248334885,
   "dkl_full_est": 0.020059319727465857
  },
  "am35L2": {
   "speed": 0.9396443776609067,
   "kl": 0.058020610362291336,
   "dkl_full_est": -0.011140655694713888
  }
 },
 "type1": [],
 "type2": [],
 "pick": []
}### Full quality bqf
(not run)
### Verdict
