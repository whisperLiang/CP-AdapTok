// Shared base implementation for DREC LD and HT-S video proxies.

#include "drec_dmc_video_base.h"

#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include "common_cpp.h"
#include "cuda_check.h"
#include "def_elementwise.h"
#include "memory_pool.h"

DrecDMCVideoBase::DrecDMCVideoBase(int fam_count) : m_fam(fam_count)
{
    CUDA_CHECK(cudaMallocHost((void**)&m_size_ptr, sizeof(int)));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_y, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_z_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_y_ready, cudaEventDisableTiming));
    m_thread = std::thread(&DrecDMCVideoBase::worker, this);
}

DrecDMCVideoBase::~DrecDMCVideoBase()
{
    shutdown_worker();
    if (m_event_y) cudaEventDestroy(m_event_y);
    if (m_event_z_ready) cudaEventDestroy(m_event_z_ready);
    if (m_event_y_ready) cudaEventDestroy(m_event_y_ready);
    if (m_size_ptr) cudaFreeHost(m_size_ptr);
}

void DrecDMCVideoBase::shutdown_worker()
{
    {
        std::lock_guard<std::mutex> lk(m_mutex_pending);
        m_finish = true;
    }
    m_cv_pending.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
    }
}

void DrecDMCVideoBase::start_worker(DMCWorkType work)
{
    {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_pending = true;
        m_pending_work = work;
    }
    m_cv_pending.notify_one();
}

void DrecDMCVideoBase::wait_worker()
{
    std::unique_lock<std::mutex> lk(m_mutex_result);
    m_cv_result.wait(lk, [this] { return m_result_ready || m_finish; });
    if (m_worker_error) {
        auto err = m_worker_error;
        m_worker_error = nullptr;
        m_result_ready = false;
        std::rethrow_exception(err);
    }
    m_result_ready = false;
}

at::Tensor DrecDMCVideoBase::run_feature_adaptor_i(const at::Tensor& x)
{
    auto out = m_fai[0].forward(x);
    for (int i = 1; i < 4; ++i) out = m_fai[i].forward(out);
    return out;
}

at::Tensor DrecDMCVideoBase::run_feature_adaptor_m(const at::Tensor& x)
{
    auto out = m_fam[0].forward(x);
    for (size_t i = 1; i < m_fam.size(); ++i) out = m_fam[i].forward(out);
    return out;
}

at::Tensor DrecDMCVideoBase::run_feature_extractor(const at::Tensor& x)
{
    auto out = m_fext[0].forward(x);
    for (int i = 1; i < 5; ++i) out = m_fext[i].forward(out);
    return out;
}

at::Tensor DrecDMCVideoBase::run_temporal_prior(const at::Tensor& x)
{
    return m_tpe.forward(x);
}

at::Tensor DrecDMCVideoBase::run_hyper_decoder(const at::Tensor& x)
{
    auto out = m_hd_conv0.forward(x);
    out = m_hd_conv1.forward(out);
    return m_hd_conv2.forward(out);
}

at::Tensor DrecDMCVideoBase::run_prior_fusion(const at::Tensor& x)
{
    auto out = m_pf[0].forward(x);
    out = m_pf[1].forward(out);
    out = m_pf[2].forward(out);
    return drec_conv1x1_cuda(
        out, m_pf_conv3.w_hi, m_pf_conv3.w_lo, m_pf_conv3.bias_i64,
        m_pf_conv3.shift_out, m_pf_conv3.shift_q13, m_pf_conv3.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_pf_conv3_out);
}

void DrecDMCVideoBase::apply_feature_adaptor(bool memory_has_value)
{
    if (memory_has_value) {
        m_memory = run_feature_adaptor_m(m_cat_feature_adaptor_m);
    } else {
        m_memory = run_feature_adaptor_i(m_feature_i);
    }
}

void DrecDMCVideoBase::add_ref_feature_and_apply_adaptor(const at::Tensor& feature,
                                                         bool reset_feature_memory)
{
    if (reset_feature_memory) {
        m_feature_i = run_recon_head_reset(feature);
        m_memory = run_feature_adaptor_i(m_feature_i);
    } else {
        m_memory = run_feature_adaptor_m(m_cat_feature_adaptor_m);
    }
    m_ctx = run_feature_extractor(m_memory);
}

void DrecDMCVideoBase::ensure_prefix_masks_common(const std::vector<at::Tensor>& masks,
                                                  int ch_y, int ch_d)
{
    if (!m_has_prefix_mod || m_prefix_masks_ready || masks.empty() || !masks[0].defined()) return;
    const int num_masks = static_cast<int>(masks.size());
    const int partitions = 16 / num_masks;
    const int band_width = 64 / partitions;
    auto ch = at::arange(ch_y, masks[0].options().dtype(at::kLong)).view({ 1, ch_y, 1, 1 });
    auto band = at::div(at::remainder(ch, 64), band_width, "trunc");
    auto received = at::zeros_like(masks[0]);
    for (int g = 0; g < num_masks; ++g) {
        for (int b = 0; b < partitions; ++b) {
            received = received | (masks[g] & band.eq(b));
            m_pht_unreceived_16[partitions * g + b] =
                received.logical_not().contiguous(at::MemoryFormat::ChannelsLast);
        }
    }
    if (!m_pht_q_dec_active_i16.defined()) {
        m_pht_q_dec_active_i16 = at::empty({ ch_d }, m_q_decoder_i16[0].options());
    }
    m_prefix_masks_ready = true;
}

std::vector<at::Tensor> DrecDMCVideoBase::audit_reference(bool intra) const
{
    if (intra) return { m_feature_i.clone() };
    return { m_memory.clone(), m_feature_p.clone() };
}

std::vector<at::Tensor> DrecDMCVideoBase::audit_context() const
{
    return { m_memory.clone(), m_ctx.clone() };
}

std::vector<at::Tensor> DrecDMCVideoBase::pht_symbols(bool encoding) const
{
    if (encoding) return { m_z_hat_io, m_y_q, m_y_symbol_prev, m_skip_cond };
    return { m_z_hat_io, m_y_q_r, m_y_indexes_prev, m_skip_cond };
}

std::vector<at::Tensor> DrecDMCVideoBase::pht_conditions(int qp) const
{
    return { m_q_encoder[qp], m_q_decoder_i16[qp], m_q_feature_i16[qp], m_common_params,
             m_means, m_y_hat, m_z_hat_i16 };
}

void DrecDMCVideoBase::pht_load_reference(const std::vector<at::Tensor>& reference, bool intra)
{
    if (intra) {
        m_feature_i.copy_(reference.at(0));
    } else {
        m_memory.copy_(reference.at(0));
        m_feature_p.copy_(reference.at(1));
    }
    m_memory_has_value = !intra;
}

void DrecDMCVideoBase::load_common_drec_params(const std::map<std::string, at::Tensor>& state_dict,
                                               const std::map<std::string, at::Tensor>& drec_tensors,
                                               const std::map<std::string, int>& drec_ints)
{
    m_device = state_dict.at("q_encoder").device();
    auto q_encoder = state_dict.at("q_encoder");
    auto q_decoder_i16 = drec_tensors.at("q_decoder_i16");
    auto q_feature_i16 = drec_tensors.at("q_feature_i16");
    for (int i = 0; i < g_qp_num; ++i) {
        m_q_encoder[i] = q_encoder.index({ at::indexing::Slice(i, i + 1), at::indexing::Slice(),
                                           at::indexing::None, at::indexing::None });
        m_q_decoder_i16[i] = q_decoder_i16[i].contiguous();
        m_q_feature_i16[i] = q_feature_i16[i].contiguous();
    }

    m_has_prefix_mod = drec_tensors.count("pht_prefix_bias_i16") > 0
                    && drec_tensors.count("pht_prefix_scale_i16") > 0;
    m_prefix_masks_ready = false;
    if (m_has_prefix_mod) {
        auto bias = drec_tensors.at("pht_prefix_bias_i16");
        auto scale = drec_tensors.at("pht_prefix_scale_i16");
        for (int i = 0; i < g_qp_num; ++i) {
            for (int s = 0; s < 16; ++s) {
                m_pht_prefix_bias_i16[i][s] = bias[i][s].contiguous();
                m_pht_prefix_scale_i16[i][s] = scale[i][s].contiguous();
            }
        }
    }

    for (int i = 0; i < 4; ++i) {
        m_fai[i].set_param(drec_tensors, drec_ints, "feature_adaptor_i.conv." + std::to_string(i) + ".");
    }
    for (size_t i = 0; i < m_fam.size(); ++i) {
        m_fam[i].set_param(drec_tensors, drec_ints, "feature_adaptor_m.conv." + std::to_string(i) + ".");
    }
    for (int i = 0; i < 5; ++i) {
        m_fext[i].set_param(drec_tensors, drec_ints, "feature_extractor.conv." + std::to_string(i) + ".");
    }
    m_tpe.set_param(drec_tensors, drec_ints, "temporal_prior_encoder.conv.", false);
    m_hd_conv0.set_param(drec_tensors, drec_ints, "hyper_decoder.conv.0.", false);
    m_hd_conv1.set_param(drec_tensors, drec_ints, "hyper_decoder.conv.1.", false);
    m_hd_conv2.set_param(drec_tensors, drec_ints, "hyper_decoder.conv.2.");

    for (int i = 0; i < 3; ++i) {
        m_pf[i].set_param(drec_tensors, drec_ints, "y_prior_fusion.conv." + std::to_string(i) + ".");
    }
    m_pf_conv3.set_param(drec_tensors, drec_ints, "y_prior_fusion.conv.3.");
    m_dec_up.set_param(drec_tensors, drec_ints, "decoder.up.");

    m_b_feature_i = drec_ints.at("b_feature_i");
    m_b_z = drec_ints.at("b_z");
    m_b_ctx = drec_ints.at("b_ctx");
    m_b_feature_p = drec_ints.at("b_feature_p");
    m_b_q_dec_common = drec_ints.at("b_q_dec_common");
    m_b_scales = drec_ints.at("b_scales");
    m_b_means_common = drec_ints.at("b_means_common");
    m_b_means_spatial = drec_ints.at("b_means_spatial");
    m_b_yhat_pre = drec_ints.at("b_yhat_pre");
    m_b_yhat_final = drec_ints.at("b_yhat_final");
    m_b_q_feature = drec_ints.at("b_q_feature");
    m_b_q_decoder = drec_ints.at("b_q_decoder");
    m_b_dec_pre_q = drec_ints.at("b_dec_pre_q");
    m_skip_thres_i16 = drec_ints.at("skip_thres_i16");

    auto z_cdf = tensor_to_vector_1d<int>(state_dict.at("bit_estimator_z.quantized_cdf"));
    auto z_len = tensor_to_vector_1d<int>(state_dict.at("bit_estimator_z.cdf_length"));
    auto y_cdf = tensor_to_vector_1d<int>(state_dict.at("gaussian_encoder.quantized_cdf"));
    auto y_len = tensor_to_vector_1d<int>(state_dict.at("gaussian_encoder.cdf_length"));
    m_entropy_encoder.set_cdf(z_cdf, z_len, 0);
    m_entropy_encoder.set_cdf(y_cdf, y_len, 1);
    m_entropy_decoder.set_cdf(z_cdf, z_len, 0);
    m_entropy_decoder.set_cdf(y_cdf, y_len, 1);
}

void DrecDMCVideoBase::pre_allocate_common_buffers(int H8, int W8, int ch_y, int ch_d, int ch_m,
                                                   const at::TensorOptions& opt_dev)
{
    auto opt_fp16 = opt_dev.dtype(at::kHalf).memory_format(at::MemoryFormat::ChannelsLast);
    auto opt_i16 = opt_dev.dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);

    const int H16 = H8 / 2;
    const int W16 = W8 / 2;
    auto [padR, padB] = get_padding_size(H16, W16, 4);
    const int H16_pad4 = H16 + padB;
    const int W16_pad4 = W16 + padR;
    const int H64 = H16_pad4 / 4;
    const int W64 = W16_pad4 / 4;

    const int64_t y_numel = static_cast<int64_t>(ch_y) * H16 * W16;
    m_y_decoded = at::empty({ y_numel }, opt_dev.dtype(at::kChar));
    m_y_to_decode = std::make_shared<std::vector<uint8_t>>(y_numel);
    m_y_to_encode = std::make_shared<std::vector<int16_t>>(y_numel);

    m_cat_decoder_i16 = at::empty({ 1, ch_d + ch_m, H8, W8 }, opt_i16);
    std::tie(m_decoder_up_out, m_ctx) = split_tensors_2(m_cat_decoder_i16, ch_d, ch_m);

    m_cat_feature_adaptor_m = at::empty({ 1, ch_m + ch_d, H8, W8 }, opt_i16);
    std::tie(m_memory, m_feature_p) = split_tensors_2(m_cat_feature_adaptor_m, ch_m, ch_d);

    m_cat_prior_fusion = at::empty({ 1, ch_y * 3, H16, W16 }, opt_i16);
    std::tie(m_hyper_params, m_temporal_params) = split_tensors_2(m_cat_prior_fusion, ch_y, ch_y * 2);
    m_hyper_params_pad4 = (padR == 0 && padB == 0)
        ? m_hyper_params
        : at::empty({ 1, ch_y, H16_pad4, W16_pad4 }, opt_i16);

    m_feature_i = at::empty({ 1, g_ch_src_d_intra, H8, W8 }, opt_i16);
    m_feature_p_fp16 = at::empty({ 1, ch_d, H8, W8 }, opt_fp16);
    m_display_head_out_fp16 = at::empty({ 1, g_ch_src_d_intra, H8, W8 }, opt_fp16);

    m_z_hat_fp16 = at::empty({ 1, g_ch_z, H64, W64 }, opt_fp16);
    m_z_hat_i16 = at::empty({ 1, g_ch_z, H64, W64 }, opt_i16);
    m_z_hat_io = at::empty({ 1, g_ch_z, H64, W64 }, opt_i16.dtype(at::kChar));

    m_means = at::empty({ 1, ch_y, H16, W16 }, opt_i16);
    m_y_q = at::empty({ 1, ch_y, H16, W16 }, opt_fp16);
    m_y_q_r = at::empty({ 1, ch_y, H16, W16 }, opt_fp16);

    m_y_symbol = at::empty({ y_numel }, opt_dev.dtype(at::kShort));
    m_y_symbol_prev = at::empty_like(m_y_symbol);
    m_y_indexes = at::empty({ y_numel }, opt_dev.dtype(at::kByte));
    m_y_indexes_prev = at::empty_like(m_y_indexes);
    m_skip_cond = at::empty({ y_numel }, opt_dev.dtype(at::kBool));
    const int block_num = static_cast<int>(
        (y_numel + COND_KERNEL_THREAD_NUM1 * COND_KERNEL_PER_THREAD_NUM - 1)
        / (COND_KERNEL_THREAD_NUM1 * COND_KERNEL_PER_THREAD_NUM));
    m_y_size = at::empty({ 1 }, opt_dev.dtype(at::kInt));
    m_y_num = at::empty({ block_num, COND_KERNEL_THREAD_NUM1 }, opt_dev.dtype(at::kInt));
}

void DrecDMCVideoBase::pre_allocate_common_submodules(const at::Tensor& tpe_in)
{
    m_tpe.pre_allocate_tensors(const_cast<at::Tensor&>(tpe_in), m_temporal_params);
    m_tpe.release_tensors();
    g_tensor_pool.set_reusable(m_temporal_params, false);

    auto hd_out = m_hd_conv0.pre_allocate_tensors(m_z_hat_i16);
    hd_out = m_hd_conv1.pre_allocate_tensors(hd_out);
    hd_out = m_hd_conv2.pre_allocate_tensors(hd_out, false, m_hyper_params_pad4);
    m_hd_conv0.release_tensors();
    m_hd_conv1.release_tensors();
    m_hd_conv2.release_tensors();
    g_tensor_pool.set_reusable(hd_out, false);

    m_pf_conv3_out = m_common_params;
    auto pf_out = m_pf[0].pre_allocate_tensors(m_cat_prior_fusion, true);
    pf_out = m_pf[1].pre_allocate_tensors(pf_out);
    pf_out = m_pf[2].pre_allocate_tensors(pf_out);
    for (int i = 0; i < 3; ++i) m_pf[i].release_tensors();

    auto fai_out = m_fai[0].pre_allocate_tensors(m_feature_i, true);
    for (int i = 1; i < 3; ++i) fai_out = m_fai[i].pre_allocate_tensors(fai_out);
    fai_out = m_fai[3].pre_allocate_tensors(fai_out, false, m_memory);
    for (int i = 0; i < 4; ++i) m_fai[i].release_tensors();
    g_tensor_pool.set_reusable(m_memory, false);

    auto fam_out = m_fam[0].pre_allocate_tensors(m_cat_feature_adaptor_m, true);
    for (size_t i = 1; i + 1 < m_fam.size(); ++i) fam_out = m_fam[i].pre_allocate_tensors(fam_out);
    fam_out = m_fam.back().pre_allocate_tensors(fam_out, false, m_memory);
    for (auto& blk : m_fam) blk.release_tensors();
    g_tensor_pool.set_reusable(m_memory, false);

    auto fext_out = m_fext[0].pre_allocate_tensors(m_memory, true);
    for (int i = 1; i < 4; ++i) fext_out = m_fext[i].pre_allocate_tensors(fext_out);
    fext_out = m_fext[4].pre_allocate_tensors(fext_out, false, m_ctx);
    for (int i = 0; i < 5; ++i) m_fext[i].release_tensors();
    g_tensor_pool.set_reusable(m_ctx, false);
}

void DrecDMCVideoBase::worker()
{
    at::cuda::CUDAStream high_priority_stream = at::cuda::getStreamFromPool(true);
    at::cuda::CUDAStreamGuard guard(high_priority_stream);

    while (!m_finish) {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_cv_pending.wait(lk, [this] { return m_pending || m_finish; });
        if (m_finish) break;
        m_pending = false;
        lk.unlock();

        try {
            if (m_pending_work == DMCWorkType::Encode) {
                m_entropy_encoder.reset();
                CUDA_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(), m_event_y));
                auto out = conditional_index_part2_cuda(m_y_symbol, m_y_size, m_size_ptr);
                CUDA_CHECK(cudaMemcpyAsync(m_y_to_encode->data(), out.data_ptr<int16_t>(),
                                           (*m_size_ptr) * sizeof(int16_t), cudaMemcpyDeviceToHost,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
                m_entropy_coder_parallel = compute_ec_parallel(*m_size_ptr);
                m_entropy_encoder.set_entropy_coder_parallel(m_entropy_coder_parallel);
                m_entropy_encoder.encode_y(m_y_to_encode, *m_size_ptr);
                auto t = tensor_to_vector_1d<int8_t, true>(m_z_hat_io);
                m_entropy_encoder.encode_z(t, m_qp * g_ch_z, g_ch_z);
                m_entropy_encoder.flush();
            } else if (m_pending_work == DMCWorkType::DecodeZ) {
                m_entropy_decoder.set_entropy_coder_parallel(m_entropy_coder_parallel);
                m_entropy_decoder.set_stream(m_bit_stream, m_bit_stream_size);
                const int z_num = g_ch_z * m_z_height * m_z_width;
                m_entropy_decoder.decode_z(z_num, m_qp * g_ch_z, g_ch_z);
                auto z_cpu = m_entropy_decoder.get_decoded_tensor_cpp();
                CUDA_CHECK(cudaMemcpyAsync(m_z_hat_io.data_ptr<int8_t>(), z_cpu->data(),
                                           z_num * sizeof(int8_t), cudaMemcpyHostToDevice,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaEventRecord(m_event_z_ready, at::cuda::getCurrentCUDAStream()));
            } else if (m_pending_work == DMCWorkType::DecodeY) {
                CUDA_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(), m_event_y));
                auto out = conditional_index_part2_cuda(m_y_indexes, m_y_size, m_size_ptr);
                const int y_num = *m_size_ptr;
                CUDA_CHECK(cudaMemcpyAsync(m_y_to_decode->data(), out.data_ptr<uint8_t>(),
                                           y_num * sizeof(uint8_t), cudaMemcpyDeviceToHost,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
                m_entropy_decoder.decode_y(m_y_to_decode, y_num);
                auto y_cpu = m_entropy_decoder.get_decoded_tensor_cpp();
                CUDA_CHECK(cudaMemcpyAsync(m_y_decoded.data_ptr<int8_t>(), y_cpu->data(),
                                           y_num * sizeof(int8_t), cudaMemcpyHostToDevice,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaEventRecord(m_event_y_ready, at::cuda::getCurrentCUDAStream()));
            }
        } catch (...) {
            m_worker_error = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lk_result(m_mutex_result);
            m_result_ready = true;
        }
        m_cv_result.notify_one();
    }
}
