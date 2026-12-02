// Shared base class for DREC video proxies (LD and HT-S).
// Deduplicates async rANS worker thread, common DREC INT16 subgraphs,
// reference/audit state, 16-slot prefix modulation, and common buffer allocation.
#pragma once

#include <condition_variable>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <torch/extension.h>

#include "dmc_common.h"
#include "drec_layers.h"

class DrecDMCVideoBase : public DMCCommon {
public:
    static constexpr int g_ch_src_d_intra = 3 * 8 * 8;
    static constexpr int g_ch_z = 128;

    explicit DrecDMCVideoBase(int fam_count);
    virtual ~DrecDMCVideoBase();

    std::vector<at::Tensor> audit_reference(bool intra) const;
    std::vector<at::Tensor> audit_context() const;

    std::vector<at::Tensor> pht_symbols(bool encoding) const;
    std::vector<at::Tensor> pht_conditions(int qp) const;
    void pht_load_reference(const std::vector<at::Tensor>& reference, bool intra);

protected:
    void shutdown_worker();
    void start_worker(DMCWorkType work);
    void wait_worker();

    at::Tensor run_feature_adaptor_i(const at::Tensor& x);
    at::Tensor run_feature_adaptor_m(const at::Tensor& x);
    at::Tensor run_feature_extractor(const at::Tensor& x);
    at::Tensor run_temporal_prior(const at::Tensor& x);
    at::Tensor run_hyper_decoder(const at::Tensor& x);
    at::Tensor run_prior_fusion(const at::Tensor& x);

    void apply_feature_adaptor(bool memory_has_value);
    void add_ref_feature_and_apply_adaptor(const at::Tensor& feature, bool reset_feature_memory);
    virtual at::Tensor run_recon_head_reset(const at::Tensor& x) = 0;

    void ensure_prefix_masks_common(const std::vector<at::Tensor>& masks, int ch_y, int ch_d);

    void load_common_drec_params(const std::map<std::string, at::Tensor>& state_dict,
                                 const std::map<std::string, at::Tensor>& drec_tensors,
                                 const std::map<std::string, int>& drec_ints);

    void pre_allocate_common_buffers(int H8, int W8, int ch_y, int ch_d, int ch_m,
                                     const at::TensorOptions& opt_dev);
    void pre_allocate_common_submodules(const at::Tensor& tpe_in);

private:
    void worker();

protected:
    // FP16 encoder-only & unaliased FP16 display buffers
    at::Tensor m_q_encoder[g_qp_num];
    at::Tensor m_feature_p_fp16;
    at::Tensor m_display_head_out_fp16;

    // Shared DREC INT16 params & subgraphs
    at::Tensor m_q_decoder_i16[g_qp_num];
    at::Tensor m_q_feature_i16[g_qp_num];

    DrecDepthConvBlockProxy m_fai[4];
    std::vector<DrecDepthConvBlockProxy> m_fam;
    DrecDepthConvBlockProxy m_fext[5];
    DrecResDownProxy m_tpe;

    DrecResUpProxy m_hd_conv0;
    DrecResUpProxy m_hd_conv1;
    DrecDepthConvBlockProxy m_hd_conv2;

    DrecDepthConvBlockProxy m_pf[3];
    DrecConv1x1Param m_pf_conv3;
    at::Tensor m_pf_conv3_out;

    DrecSubpelConv2xProxy m_dec_up;

    // Shared fixed-point bit specs
    int m_b_feature_i{ 13 };
    int m_b_z{ 8 };
    int m_b_ctx{ 10 };
    int m_b_feature_p{ 10 };
    int m_b_q_dec_common{ 8 };
    int m_b_scales{ 10 };
    int m_b_means_common{ 7 };
    int m_b_means_spatial{ 7 };
    int m_b_yhat_pre{ 6 };
    int m_b_yhat_final{ 7 };
    int m_b_q_feature{ 14 };
    int m_b_q_decoder{ 14 };
    int m_b_dec_pre_q{ 10 };
    int m_skip_thres_i16{ 0 };

    // Prefix modulation (deterministic INT16)
    bool m_has_prefix_mod{ false };
    bool m_prefix_masks_ready{ false };
    at::Tensor m_pht_prefix_bias_i16[g_qp_num][16];
    at::Tensor m_pht_prefix_scale_i16[g_qp_num][16];
    at::Tensor m_pht_unreceived_16[16];
    at::Tensor m_pht_q_dec_active_i16;

    // Async rANS worker thread state
    bool m_finish{ false };
    bool m_result_ready{ false };
    std::exception_ptr m_worker_error{ nullptr };
    std::thread m_thread;
    std::mutex m_mutex_result;
    std::mutex m_mutex_pending;
    std::condition_variable m_cv_pending;
    std::condition_variable m_cv_result;
    bool m_pending{ false };
    DMCWorkType m_pending_work{ DMCWorkType::Encode };

    uint8_t* m_bit_stream{ nullptr };
    int m_bit_stream_size{ 0 };
    int m_z_width{ 0 };
    int m_z_height{ 0 };

    cudaEvent_t m_event_y{ nullptr };
    cudaEvent_t m_event_z_ready{ nullptr };
    cudaEvent_t m_event_y_ready{ nullptr };
    int* m_size_ptr{ nullptr };

    int m_qp{ 0 };
    std::shared_ptr<std::vector<int16_t>> m_y_to_encode{ nullptr };
    std::shared_ptr<std::vector<uint8_t>> m_y_to_decode{ nullptr };
    at::Device m_device{ at::kCUDA };

    // Shared resolution & buffer state
    int m_H8{ 0 };
    int m_W8{ 0 };
    bool m_memory_has_value{ true };

    at::Tensor m_cat_encoder_fp16, m_enc_unshuffle_out, m_ctx_fp16;
    at::Tensor m_cat_decoder_i16, m_decoder_up_out, m_ctx;
    at::Tensor m_cat_feature_adaptor_m, m_memory, m_feature_p;
    at::Tensor m_cat_prior_fusion, m_hyper_params, m_temporal_params;
    at::Tensor m_feature_i;
    at::Tensor m_y, m_y_pad;
    at::Tensor m_hyper_params_pad4, m_common_params;
    at::Tensor m_z_hat_fp16, m_z_hat_i16, m_z_hat_io;
    at::Tensor m_y_hat, m_means;
    at::Tensor m_y_q, m_y_q_r;
    at::Tensor m_y_symbol, m_y_symbol_prev;
    at::Tensor m_y_indexes, m_y_indexes_prev;
    at::Tensor m_skip_cond, m_y_decoded, m_y_size, m_y_num;
};
