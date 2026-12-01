# Copyright 2026 Whitebad Labs
# SPDX-License-Identifier: MIT (patch for llama.cpp, MIT-licensed like upstream)
import sys
p=sys.argv[1]; s=open(p).read()
def rep(old,new,cnt=1):
    global s
    assert s.count(old)==cnt, (old, s.count(old))
    s=s.replace(old,new)
# 1 include
rep('ggml_tensor * llm_graph_context::build_moe_ffn(\n         ggml_tensor * cur,\n         ggml_tensor * gate_inp,\n         ggml_tensor * gate_inp_b,',
    '#include "hf_budget.inc"\n\nggml_tensor * llm_graph_context::build_moe_ffn(\n         ggml_tensor * cur,\n         ggml_tensor * gate_inp,\n         ggml_tensor * gate_inp_b,')
# 2 budget block
rep('''    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);
''','''    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // HeteroFlash expert budget (research patch, see hf_budget.inc)
    ggml_tensor * hf_wdrop = nullptr;
    int64_t n_used_eff = n_expert_used;
    {
        const hf_budget_cfg & hc = hf_budget_get();
        if (hc.K > 0 && hc.K < n_expert_used && il >= 0 && !cparams.moe_random_routing) {
            ggml_tensor * args[2] = { selected_experts, weights };
            if (hc.mean && hf_mean_get(il, n_expert, n_embd)) {
                hf_wdrop = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_expert, n_tokens, 1, 1, args, 2, hf_budget_op, 1, &hf_what_wdrop);
            }
            if (hc.slice) {
                selected_experts = ggml_view_2d(ctx0, selected_experts, hc.K, n_tokens, selected_experts->nb[1], 0);
                weights = ggml_cont(ctx0, ggml_view_3d(ctx0, weights, 1, hc.K, n_tokens, weights->nb[1], weights->nb[2], 0));
                n_used_eff = hc.K;
            } else {
                ggml_tensor * mask = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, n_expert_used, n_tokens, 1, args, 2, hf_budget_op, 1, &hf_what_mask);
                selected_experts = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_expert_used, n_tokens, 1, 1, args, 2, hf_budget_op, 1, &hf_what_ids);
                weights = ggml_mul(ctx0, weights, mask);
            }
            if (hc.renorm) {
                ggml_tensor * w2 = ggml_reshape_2d(ctx0, weights, n_used_eff, n_tokens);
                w2 = ggml_div(ctx0, w2, ggml_clamp(ctx0, ggml_sum_rows(ctx0, w2), 6.103515625e-5, INFINITY));
                weights = ggml_reshape_3d(ctx0, w2, 1, n_used_eff, n_tokens);
            }
            ggml_build_forward_expand(gf, weights);
        }
    }
''')
rep('ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);',
    'ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_used_eff, n_tokens, 1);')
# 3 calib hook
rep('''    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }
''','''    if (hf_budget_get().calib && il >= 0) {
        hf_calib_state & s = hf_calib();
        {
            std::lock_guard<std::mutex> lock(s.mtx);
            if (s.n_expert == 0) { s.n_expert = n_expert; s.n_embd = n_embd; s.n_used = n_expert_used; std::atexit(hf_calib_write); }
        }
        ggml_tensor * args[3] = { selected_experts, experts, weights };
        ggml_tensor * d = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, args, 3, hf_calib_op, 1, (void *) (intptr_t) il);
        ggml_build_forward_expand(gf, d);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }
''')
rep('const uint32_t n_expert_used_il = hparams.n_expert_used(il);',
    'const uint32_t n_expert_used_il = std::min<int64_t>(hparams.n_expert_used(il), n_used_eff);')
rep('''    cb(moe_out, "ffn_moe_out", il);

    return moe_out;''','''    if (hf_wdrop) {
        moe_out = ggml_add(ctx0, moe_out, ggml_mul_mat(ctx0, hf_mean_get(il, n_expert, n_embd), hf_wdrop));
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;''')
rep('''    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);
''', '''    if (hf_prefetch_on() && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
        ggml_tensor * args[4] = { selected_experts, gate_up_exps ? gate_up_exps : up_exps, gate_exps ? gate_exps : down_exps, down_exps };
        ggml_tensor * d = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, hf_prefetch_op, GGML_N_TASKS_MAX, nullptr);
        ggml_build_forward_expand(gf, d);
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);
''')
open(p,'w').write(s); print("patched")
