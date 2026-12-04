// Deterministic Reference & Entropy Core (DREC) 8-frame HT-S (DMCHTS) Proxy implementation.

#include "drec_dmc_hts_proxy.h"

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include "common_cpp.h"
#include "cuda_check.h"
#include "def_elementwise.h"
#include "memory_pool.h"

DrecDMCHTSProxy::DrecDMCHTSProxy() : DrecDMCVideoBase(6) {}

DrecDMCHTSProxy::~DrecDMCHTSProxy()
{
    shutdown_worker();
    clear_cuda_graph();
}

at::Tensor DrecDMCHTSProxy::run_spatial_prior(const at::Tensor& x)
{
    auto out = m_sp[0].forward(x);
    out = m_sp[1].forward(out);
    out = m_sp[2].forward(out);
    return drec_conv1x1_cuda(
        out, m_sp_conv3.w_hi, m_sp_conv3.w_lo, m_sp_conv3.bias_i64,
        m_sp_conv3.shift_out, m_sp_conv3.shift_q13, m_sp_conv3.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_sp_conv3_out);
}

at::Tensor DrecDMCHTSProxy::run_decoder(const at::Tensor& y_hat, const at::Tensor& quant_i16)
{
    m_dec_up.forward(y_hat);
    auto out = m_dec_conv[0].forward(m_cat_decoder_i16);
    for (int i = 1; i < 6; ++i) out = m_dec_conv[i].forward(out);
    const int b_q_shift = m_b_dec_pre_q + m_b_q_decoder - m_b_feature_p;
    return m_dec_conv[6].forward(out, quant_i16, b_q_shift);
}

at::Tensor DrecDMCHTSProxy::run_recon_head_reset(const at::Tensor& x)
{
    auto common = m_rhr_conv1.forward(x);
    auto out = m_rhr_conv2[0].forward(common);
    out = m_rhr_conv2[1].forward(out);
    out = m_rhr_conv2[2].forward(out);
    return drec_conv1x1_cuda(
        out, m_rhr_head.w_hi, m_rhr_head.w_lo, m_rhr_head.bias_i64,
        m_rhr_head.shift_out, m_rhr_head.shift_q13, m_rhr_head.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_rhr_head_out);
}

std::vector<at::Tensor> DrecDMCHTSProxy::run_recon_head_display(const at::Tensor& x_i16)
{
    drec_int16_to_fp16_cuda(x_i16, m_b_feature_p, m_feature_p_fp16);
    auto [frames, _unused] = m_recon_head_display.forward(m_feature_p_fp16);
    return frames;
}

void DrecDMCHTSProxy::add_ref_feature_from_frame(const at::Tensor& frame, bool apply_adaptor)
{
    pre_allocate_tensors(frame);
    m_feature_i = drec_fp16_unshuffle_8_to_i16_cuda(frame, m_b_feature_i, m_feature_i);
    if (apply_adaptor) {
        m_memory = run_feature_adaptor_i(m_feature_i);
        m_ctx = run_feature_extractor(m_memory);
    }
    m_memory_has_value = apply_adaptor;
}

void DrecDMCHTSProxy::analyze_latents(int qp)
{
    drec_int16_to_fp16_cuda(m_ctx, m_b_ctx, m_ctx_fp16);
    auto y = m_encoder.forward(m_cat_encoder_fp16, m_q_encoder[qp]);
    auto y_pad = pad_for_y(y, m_y_pad);
    auto z = m_hyper_encoder.forward(y_pad);
    std::tie(m_z_hat_fp16, m_z_hat_io) = round_z_cuda(z, m_z_hat_fp16, m_z_hat_io);
    m_z_hat_i16 = drec_int8_to_i16_shifted_cuda(m_z_hat_io, m_b_z, m_z_hat_i16);

    m_temporal_input = drec_multiply_broadcast_i16_cuda(
        m_memory, m_q_feature_i16[qp], m_b_memory + m_b_q_feature - m_b_temporal_input, m_temporal_input);
    m_temporal_params = run_temporal_prior(m_temporal_input);
    m_hyper_params_pad4 = run_hyper_decoder(m_z_hat_i16);
    if (m_hyper_params_pad4.data_ptr() != m_hyper_params.data_ptr()) {
        m_hyper_params = drec_slice_i16_cuda(
            m_hyper_params_pad4, static_cast<int>(m_temporal_params.size(2)),
            static_cast<int>(m_temporal_params.size(3)), m_hyper_params);
    }
    m_common_params = run_prior_fusion(m_cat_prior_fusion);

    auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    y = drec_divide_by_qdec_i16_inplace_cuda(y, q_dec, m_b_q_dec_common);

    m_reduced_params = drec_conv1x1_cuda(
        m_common_params, m_y_spatial_prior_reduction.w_hi, m_y_spatial_prior_reduction.w_lo,
        m_y_spatial_prior_reduction.bias_i64, m_y_spatial_prior_reduction.shift_out,
        m_y_spatial_prior_reduction.shift_q13, m_y_spatial_prior_reduction.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_reduced_params);

    std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
        y, scales, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre, m_skip_thres_i16,
        false, false, at::nullopt, 0, m_y_q, m_y_hat);

    m_means = run_spatial_prior(m_y_spatial_prior_adaptor_1.forward(m_cat_spatial_prior_adaptor));
    std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
        y, scales, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_pre, m_skip_thres_i16,
        true, false, at::nullopt, 0, m_y_q, m_y_hat);

    m_means = run_spatial_prior(m_y_spatial_prior_adaptor_2.forward(m_cat_spatial_prior_adaptor));
    std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
        y, scales, m_means, m_mask_2, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_pre, m_skip_thres_i16,
        true, false, at::nullopt, 0, m_y_q, m_y_hat);

    m_means = run_spatial_prior(m_y_spatial_prior_adaptor_3.forward(m_cat_spatial_prior_adaptor));
    std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
        y, scales, m_means, m_mask_3, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final, m_skip_thres_i16,
        true, true, q_dec, m_b_q_dec_common, m_y_q, m_y_hat);

    std::tie(m_y_symbol_prev, m_skip_cond) = drec_build_index_enc_cuda(
        m_y_q, scales, m_b_scales, m_skip_thres_i16, m_y_symbol_prev, m_skip_cond);
    std::tie(m_y_symbol, m_y_size, m_y_num) = conditional_index_part1_cuda(
        m_y_symbol_prev, m_skip_cond, m_y_symbol, m_y_size, m_y_num);
}

void DrecDMCHTSProxy::pht_analyze(const at::Tensor& x, int qp, int padding_b, int padding_r)
{
    m_pht_exact_groups = 0;
    m_pht_cached_means_group = -1;
    m_enc_unshuffle_out = pad_and_unshuffle_8_cuda(x, padding_b, padding_r, m_enc_unshuffle_out);
    run([&](int level) { analyze_latents(level); }, m_gexec_enc_0, qp);
}

void DrecDMCHTSProxy::decode_prior()
{
    m_z_hat_i16 = drec_int8_to_i16_shifted_cuda(m_z_hat_io, m_b_z, m_z_hat_i16);
    m_hyper_params_pad4 = run_hyper_decoder(m_z_hat_i16);
    if (m_hyper_params_pad4.data_ptr() != m_hyper_params.data_ptr()) {
        m_hyper_params = drec_slice_i16_cuda(
            m_hyper_params_pad4, static_cast<int>(m_temporal_params.size(2)),
            static_cast<int>(m_temporal_params.size(3)), m_hyper_params);
    }
    m_common_params = run_prior_fusion(m_cat_prior_fusion);
    auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    std::tie(m_y_indexes_prev, m_skip_cond) = drec_build_index_dec_cuda(
        scales, m_b_scales, m_skip_thres_i16, m_y_indexes_prev, m_skip_cond);
    std::tie(m_y_indexes, m_y_size, m_y_num) = conditional_index_part1_cuda(
        m_y_indexes_prev, m_skip_cond, m_y_indexes, m_y_size, m_y_num);
}

void DrecDMCHTSProxy::pht_prepare()
{
    run([&](bool memory) {
        apply_feature_adaptor(memory);
        m_ctx = run_feature_extractor(m_memory);
    }, m_gexec_pht_context, m_memory_has_value);
}

void DrecDMCHTSProxy::pht_prepare_prior(int qp)
{
    run([&](int q, bool memory_has_value) {
        apply_feature_adaptor(memory_has_value);
        m_temporal_input = drec_multiply_broadcast_i16_cuda(
            m_memory, m_q_feature_i16[q], m_b_memory + m_b_q_feature - m_b_temporal_input, m_temporal_input);
        m_temporal_params = run_temporal_prior(m_temporal_input);
    }, m_gexec_dec_0, qp, m_memory_has_value);
}

void DrecDMCHTSProxy::pht_extract_context()
{
    run([&]() { m_ctx = run_feature_extractor(m_memory); }, m_gexec_dec_2);
}

void DrecDMCHTSProxy::pht_prior(const at::Tensor& hyper, int qp)
{
    m_pht_exact_groups = 0;
    m_pht_cached_means_group = -1;
    m_z_height = static_cast<int>(m_z_hat_io.size(2));
    m_z_width = static_cast<int>(m_z_hat_io.size(3));
    m_z_hat_io.copy_(hyper, true);
    m_temporal_input = drec_multiply_broadcast_i16_cuda(
        m_memory, m_q_feature_i16[qp], m_b_memory + m_b_q_feature - m_b_temporal_input, m_temporal_input);
    m_temporal_params = run_temporal_prior(m_temporal_input);
    run([&]() { decode_prior(); }, m_gexec_dec_1);
}

void DrecDMCHTSProxy::pht_prior_only(const at::Tensor& hyper, int /*qp*/)
{
    m_pht_exact_groups = 0;
    m_pht_cached_means_group = -1;
    m_z_height = static_cast<int>(m_z_hat_io.size(2));
    m_z_width = static_cast<int>(m_z_hat_io.size(3));
    m_z_hat_io.copy_(hyper, true);
    run([&]() { decode_prior(); }, m_gexec_dec_1);
}

std::vector<at::Tensor> DrecDMCHTSProxy::pht_masks() const
{
    return { m_mask_0, m_mask_1, m_mask_2, m_mask_3 };
}

void DrecDMCHTSProxy::pht_group_apply(const at::Tensor& y, int group, bool use_cached_means, bool save_means)
{
    const auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    if (group == 0) {
        m_y_hat = drec_restore_y_cuda(
            y, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
            false, false, at::nullopt, 0, m_y_hat);
        m_reduced_params = drec_conv1x1_cuda(
            m_common_params, m_y_spatial_prior_reduction.w_hi, m_y_spatial_prior_reduction.w_lo,
            m_y_spatial_prior_reduction.bias_i64, m_y_spatial_prior_reduction.shift_out,
            m_y_spatial_prior_reduction.shift_q13, m_y_spatial_prior_reduction.b_out,
            DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_reduced_params);
        return;
    }
    const at::Tensor& active_means = use_cached_means ? m_pht_means_cache : m_means;
    if (!use_cached_means) {
        if (group == 1) {
            m_means = run_spatial_prior(m_y_spatial_prior_adaptor_1.forward(m_cat_spatial_prior_adaptor));
        } else if (group == 2) {
            m_means = run_spatial_prior(m_y_spatial_prior_adaptor_2.forward(m_cat_spatial_prior_adaptor));
        } else {
            m_means = run_spatial_prior(m_y_spatial_prior_adaptor_3.forward(m_cat_spatial_prior_adaptor));
        }
        if (save_means) {
            if (!m_pht_means_cache.defined()) m_pht_means_cache = at::empty_like(m_means);
            m_pht_means_cache.copy_(m_means);
            m_pht_cached_means_group = group;
        }
    }
    if (group == 1) {
        m_y_hat = drec_restore_y_cuda(
            y, active_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_pre,
            true, false, at::nullopt, 0, m_y_hat);
    } else if (group == 2) {
        m_y_hat = drec_restore_y_cuda(
            y, active_means, m_mask_2, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_pre,
            true, false, at::nullopt, 0, m_y_hat);
    } else {
        m_y_hat = drec_restore_y_cuda(
            y, active_means, m_mask_3, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final,
            true, true, q_dec, m_b_q_dec_common, m_y_hat);
    }
}

void DrecDMCHTSProxy::pht_group(const at::Tensor& y, int group)
{
    pht_group_apply(y, group, false, false);
}

std::vector<at::Tensor> DrecDMCHTSProxy::pht_decode_and_finish(int qp, bool display, bool reset, int slot)
{
    if (m_has_prefix_mod) {
        ensure_prefix_masks_common({ m_mask_0, m_mask_1, m_mask_2, m_mask_3 }, g_ch_y, g_ch_d);
        if (slot < 15) {
            drec_prefix_mod_add_bias_i16_cuda(m_y_hat, m_pht_unreceived_16[slot], m_pht_prefix_bias_i16[qp][slot]);
        }
        m_pht_q_dec_active_i16.copy_(m_pht_prefix_scale_i16[qp][slot], true);
        run([&]() { m_feature_p = run_decoder(m_y_hat, m_pht_q_dec_active_i16); }, m_gexec_pht_decoder_mod);
    } else {
        run([&](int q) { m_feature_p = run_decoder(m_y_hat, m_q_decoder_i16[q]); }, m_gexec_pht_decoder, qp);
    }
    if (reset) {
        run([&]() { m_feature_i = run_recon_head_reset(m_feature_p); }, m_gexec_pht_reset);
    }
    if (display) return pht_display();
    return {};
}

std::vector<at::Tensor> DrecDMCHTSProxy::pht_render(int groups, int qp, bool display, bool reset,
                                                    int stage, int total_layers)
{
    const int slot = m_has_prefix_mod ? std::clamp((stage * 16) / total_layers - 1, 0, 15) : 15;
    at::Tensor accumulated;
    if (groups < 4 || (m_has_prefix_mod && slot < 15)) {
        accumulated = m_y_hat.clone();
    }
    if (groups < 4) {
        m_y_q_r.zero_();
        for (int group = groups; group < 4; ++group) {
            pht_group(m_y_q_r, group);
        }
    }
    auto out = pht_decode_and_finish(qp, display, reset, slot);
    if (accumulated.defined()) m_y_hat.copy_(accumulated);
    return out;
}

std::vector<at::Tensor> DrecDMCHTSProxy::pht_render_incremental(const at::Tensor& y, int /*groups*/, int qp,
                                                                bool display, bool reset,
                                                                int stage, int total_layers)
{
    const int slot = m_has_prefix_mod ? std::clamp((stage * 16) / total_layers - 1, 0, 15) : 15;
    const int full_groups = (stage * 4) / total_layers;
    if (full_groups > m_pht_exact_groups) {
        if (m_pht_exact_groups > 0 && m_pht_y_hat_exact.defined()) {
            m_y_hat.copy_(m_pht_y_hat_exact);
        }
        for (int g = m_pht_exact_groups; g < full_groups; ++g) {
            const bool use_cache = (g == m_pht_cached_means_group);
            pht_group_apply(y, g, use_cache, false);
            if (use_cache) m_pht_cached_means_group = -1;
        }
        m_pht_exact_groups = full_groups;
        if (full_groups < 4) {
            if (!m_pht_y_hat_exact.defined()) m_pht_y_hat_exact = at::empty_like(m_y_hat);
            m_pht_y_hat_exact.copy_(m_y_hat);
        }
    } else if (m_pht_exact_groups > 0 && m_pht_exact_groups < 4) {
        m_y_hat.copy_(m_pht_y_hat_exact);
    }
    for (int g = m_pht_exact_groups; g < 4; ++g) {
        const bool is_frontier = (g == m_pht_exact_groups && g > 0);
        const bool use_cache = is_frontier && (m_pht_cached_means_group == g);
        const bool save_cache = is_frontier && !use_cache;
        pht_group_apply(y, g, use_cache, save_cache);
    }
    return pht_decode_and_finish(qp, display, reset, slot);
}

std::vector<at::Tensor> DrecDMCHTSProxy::pht_display()
{
    run([&]() { m_x_hat = run_recon_head_display(m_feature_p); }, m_gexec_pht_display);
    return m_x_hat;
}

py::tuple DrecDMCHTSProxy::compress(const at::Tensor& x, int qp, bool reset_feature_memory,
                                    int padding_b, int padding_r)
{
    m_result_ready = false;
    m_worker_error = nullptr;
    m_qp = qp;
    auto stream = at::cuda::getCurrentCUDAStream();

    pht_analyze(x, qp, padding_b, padding_r);

    CUDA_CHECK(cudaEventRecord(m_event_y, stream));
    start_worker(DMCWorkType::Encode);

    auto lambda_enc_1 = [&](int q, bool reset_mem) {
        m_feature_p = run_decoder(m_y_hat, m_q_decoder_i16[q]);
        add_ref_feature_and_apply_adaptor(m_feature_p, reset_mem);
    };
    run(lambda_enc_1, m_gexec_enc_1, m_qp, reset_feature_memory);

    wait_worker();
    return py::make_tuple(m_entropy_encoder.get_encoded_stream(), m_entropy_coder_parallel);
}

std::vector<at::Tensor> DrecDMCHTSProxy::decompress(
    const py::array_t<uint8_t>& bit_stream, int qp, int height, int width,
    int entropy_coder_parallel, bool reset_feature_memory)
{
    m_result_ready = false;
    m_worker_error = nullptr;
    m_entropy_coder_parallel = entropy_coder_parallel;
    py::buffer_info bit_stream_buf = bit_stream.request();
    m_bit_stream = static_cast<uint8_t*>(bit_stream_buf.ptr);
    m_bit_stream_size = static_cast<int>(bit_stream.size());
    m_z_height = (height + 63) / 64;
    m_z_width = (width + 63) / 64;
    m_qp = qp;

    auto stream = at::cuda::getCurrentCUDAStream();

    start_worker(DMCWorkType::DecodeZ);
    auto lambda_dec_0 = [&](int q, bool memory_has_value) {
        apply_feature_adaptor(memory_has_value);
        m_temporal_input = drec_multiply_broadcast_i16_cuda(
            m_memory, m_q_feature_i16[q], m_b_memory + m_b_q_feature - m_b_temporal_input, m_temporal_input);
        m_temporal_params = run_temporal_prior(m_temporal_input);
    };
    run(lambda_dec_0, m_gexec_dec_0, m_qp, m_memory_has_value);

    wait_worker();
    CUDA_CHECK(cudaStreamWaitEvent(stream, m_event_z_ready));

    run([&]() { decode_prior(); }, m_gexec_dec_1);

    CUDA_CHECK(cudaEventRecord(m_event_y, stream));
    start_worker(DMCWorkType::DecodeY);

    run([&]() { m_ctx = run_feature_extractor(m_memory); }, m_gexec_dec_2);

    wait_worker();
    CUDA_CHECK(cudaStreamWaitEvent(stream, m_event_y_ready));

    auto lambda_dec_3 = [&](int q, bool do_reset) {
        m_y_q_r = conditional_recover_with_type_conversion_cuda(
            m_y_decoded, m_skip_cond, m_y_num, at::kHalf, m_y_q_r);
        for (int group = 0; group < 4; ++group) {
            pht_group(m_y_q_r, group);
        }
        m_feature_p = run_decoder(m_y_hat, m_q_decoder_i16[q]);
        if (do_reset) {
            m_feature_i = run_recon_head_reset(m_feature_p);
        }
        m_x_hat = run_recon_head_display(m_feature_p);
    };
    run(lambda_dec_3, m_gexec_dec_3, m_qp, reset_feature_memory);
    m_memory_has_value = !reset_feature_memory;
    return m_x_hat;
}

void DrecDMCHTSProxy::set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                                     const std::map<std::string, at::Tensor>& drec_tensors,
                                     const std::map<std::string, int>& drec_ints,
                                     float /*skip_threshold*/)
{
    destroy_cuda_graph_exec(m_gexec_pht_decoder_mod);
    load_common_drec_params(state_dict, drec_tensors, drec_ints);

    m_encoder.set_param(get_submodule_state_dict(state_dict, "encoder."));
    m_hyper_encoder.set_param(get_submodule_state_dict(state_dict, "hyper_encoder."));
    m_recon_head_display.set_param(get_submodule_state_dict(state_dict, "recon_head."));

    m_y_spatial_prior_reduction.set_param(drec_tensors, drec_ints, "y_spatial_prior_reduction.");
    m_y_spatial_prior_adaptor_1.set_param(drec_tensors, drec_ints, "y_spatial_prior_adaptor_1.");
    m_y_spatial_prior_adaptor_2.set_param(drec_tensors, drec_ints, "y_spatial_prior_adaptor_2.");
    m_y_spatial_prior_adaptor_3.set_param(drec_tensors, drec_ints, "y_spatial_prior_adaptor_3.");

    for (int i = 0; i < 3; ++i) {
        m_sp[i].set_param(drec_tensors, drec_ints, "y_spatial_prior.conv." + std::to_string(i) + ".");
    }
    m_sp_conv3.set_param(drec_tensors, drec_ints, "y_spatial_prior.conv.3.");

    for (int i = 0; i < 7; ++i) {
        m_dec_conv[i].set_param(drec_tensors, drec_ints, "decoder.conv1." + std::to_string(i) + ".");
    }

    m_rhr_conv1.set_param(drec_tensors, drec_ints, "recon_head.conv1.3.0.");
    for (int i = 0; i < 3; ++i) {
        m_rhr_conv2[i].set_param(drec_tensors, drec_ints, "recon_head.conv2.7." + std::to_string(i) + ".");
    }
    m_rhr_head.set_param(drec_tensors, drec_ints, "recon_head.conv2.7.3.");

    m_b_memory = drec_ints.at("b_memory");
    m_b_temporal_input = drec_ints.at("b_temporal_input");
}

void DrecDMCHTSProxy::clear_cuda_graph()
{
    for (int i = 0; i < g_qp_num; ++i) {
        destroy_cuda_graph_exec(m_gexec_enc_0[i]);
        destroy_cuda_graph_exec(m_gexec_pht_decoder[i]);
        for (int j = 0; j < 2; ++j) {
            destroy_cuda_graph_exec(m_gexec_enc_1[i][j]);
            destroy_cuda_graph_exec(m_gexec_dec_0[i][j]);
            destroy_cuda_graph_exec(m_gexec_dec_3[i][j]);
        }
    }
    destroy_cuda_graph_exec(m_gexec_dec_1);
    destroy_cuda_graph_exec(m_gexec_dec_2);
    destroy_cuda_graph_exec(m_gexec_pht_decoder_mod);
    destroy_cuda_graph_exec(m_gexec_pht_display);
    destroy_cuda_graph_exec(m_gexec_pht_reset);
    for (auto& ctx : m_gexec_pht_context) destroy_cuda_graph_exec(ctx);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> DrecDMCHTSProxy::get_mask_4x(const at::Tensor& y)
{
    const int C = static_cast<int>(y.size(1));
    const int H = static_cast<int>(y.size(2));
    const int W = static_cast<int>(y.size(3));
    auto m = at::ones({ 1, C / 4, H, W }, y.options().dtype(at::kBool));
    auto m0 = get_one_mask(torch::tensor({ { 1, 0 }, { 0, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto m1 = get_one_mask(torch::tensor({ { 0, 1 }, { 0, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto m2 = get_one_mask(torch::tensor({ { 0, 0 }, { 1, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto m3 = get_one_mask(torch::tensor({ { 0, 0 }, { 0, 1 } }, y.options().dtype(at::kBool)), H, W);
    auto mask_0 = at::cat({ m * m0, m * m1, m * m2, m * m3 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_1 = at::cat({ m * m3, m * m2, m * m1, m * m0 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_2 = at::cat({ m * m2, m * m3, m * m0, m * m1 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_3 = at::cat({ m * m1, m * m0, m * m3, m * m2 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    return { mask_0, mask_1, mask_2, mask_3 };
}

void DrecDMCHTSProxy::pre_allocate_tensors(const at::Tensor& frame)
{
    int H = (static_cast<int>(frame.size(2)) + 15) / 16 * 16;
    int W = (static_cast<int>(frame.size(3)) + 15) / 16 * 16;
    const int H8 = H / 8;
    const int W8 = W / 8;
    if (m_H8 == H8 && m_W8 == W8) return;

    m_H8 = H8;
    m_W8 = W8;
    m_prefix_masks_ready = false;
    m_pht_exact_groups = 0;
    m_pht_cached_means_group = -1;
    m_pht_y_hat_exact = at::Tensor();
    m_pht_means_cache = at::Tensor();
    clear_cuda_graph();
    g_tensor_pool.clear(0, 0);
    g_tensor_pool.clear(H8, W8);

    auto opt_dev = at::TensorOptions().device(frame.device());
    auto opt_fp16 = opt_dev.dtype(at::kHalf).memory_format(at::MemoryFormat::ChannelsLast);
    auto opt_i16 = opt_dev.dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);

    const int H16 = H8 / 2;
    const int W16 = W8 / 2;
    auto [padR, padB] = get_padding_size(H16, W16, 4);
    const int H16_pad4 = H16 + padB;
    const int W16_pad4 = W16 + padR;

    pre_allocate_common_buffers(H8, W8, g_ch_y, g_ch_d, g_ch_m, opt_dev);

    auto y_tmpl = at::empty({ 1, g_ch_y, H16, W16 }, opt_i16);
    std::tie(m_mask_0, m_mask_1, m_mask_2, m_mask_3) = get_mask_4x(y_tmpl);

    m_cat_encoder_fp16 = at::empty({ 1, g_ch_src_d + g_ch_d, H8, W8 }, opt_fp16);
    std::tie(m_enc_unshuffle_out, m_ctx_fp16) = split_tensors_2(m_cat_encoder_fp16, g_ch_src_d, g_ch_d);

    m_cat_spatial_prior_adaptor = at::empty({ 1, g_ch_y * 2, H16, W16 }, opt_i16);
    std::tie(m_y_hat, m_reduced_params) = split_tensors_2(m_cat_spatial_prior_adaptor, g_ch_y, g_ch_y);

    m_temporal_input = at::empty({ 1, g_ch_m, H8, W8 }, opt_i16);
    m_common_params = at::empty({ 1, g_ch_y * 3, H16, W16 }, opt_i16);

    // Pre-allocate FP16 encoder & unaliased FP16 display recon head
    m_y = m_encoder.pre_allocate_tensors(m_cat_encoder_fp16);
    m_y_pad = (padR == 0 && padB == 0) ? m_y : at::empty({ 1, g_ch_y, H16_pad4, W16_pad4 }, opt_fp16);
    m_hyper_encoder.pre_allocate_tensors(m_y_pad);
    m_recon_head_display.pre_allocate_tensors(m_feature_p_fp16, m_display_head_out_fp16);

    // Pre-allocate shared DREC INT16 submodules
    pre_allocate_common_submodules(m_temporal_input);

    // Pre-allocate HT-S-specific DREC INT16 submodules
    auto adaptor_out = m_y_spatial_prior_adaptor_1.pre_allocate_tensors(m_cat_spatial_prior_adaptor, true);
    m_y_spatial_prior_adaptor_2.pre_allocate_tensors(m_cat_spatial_prior_adaptor, true, adaptor_out);
    m_y_spatial_prior_adaptor_3.pre_allocate_tensors(m_cat_spatial_prior_adaptor, true, adaptor_out);
    m_sp_conv3_out = m_means;
    auto sp_out = m_sp[0].pre_allocate_tensors(adaptor_out, true);
    sp_out = m_sp[1].pre_allocate_tensors(sp_out);
    sp_out = m_sp[2].pre_allocate_tensors(sp_out);
    for (int i = 0; i < 3; ++i) m_sp[i].release_tensors();

    m_dec_up.pre_allocate_tensors(m_y_hat, m_decoder_up_out);
    auto dec_out = m_dec_conv[0].pre_allocate_tensors(m_cat_decoder_i16, true);
    for (int i = 1; i < 6; ++i) dec_out = m_dec_conv[i].pre_allocate_tensors(dec_out);
    dec_out = m_dec_conv[6].pre_allocate_tensors(dec_out, false, m_feature_p);
    for (int i = 0; i < 7; ++i) m_dec_conv[i].release_tensors();
    g_tensor_pool.set_reusable(m_feature_p, false);

    m_rhr_head_out = m_feature_i;
    auto rhr_common = m_rhr_conv1.pre_allocate_tensors(m_feature_p, true);
    auto rhr_out = m_rhr_conv2[0].pre_allocate_tensors(rhr_common, true);
    rhr_out = m_rhr_conv2[1].pre_allocate_tensors(rhr_out);
    rhr_out = m_rhr_conv2[2].pre_allocate_tensors(rhr_out);
    m_rhr_conv1.release_tensors();
    g_tensor_pool.release(rhr_common);
    for (int i = 0; i < 3; ++i) m_rhr_conv2[i].release_tensors();

    g_tensor_pool.clear(0, 0);
}
