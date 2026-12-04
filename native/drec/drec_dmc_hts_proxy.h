// Deterministic Reference & Entropy Core (DREC) 8-frame HT-S (DMCHTS) Proxy.
// Unaliases FP16 display recon head from deterministic INT16 reference m_feature_i.
#pragma once

#include "dmc_hts_proxy.h"
#include "drec_dmc_video_base.h"

class DrecDMCHTSProxy : public DrecDMCVideoBase {
public:
    static constexpr int g_frame_delay = 8;
    static constexpr int g_ch_src_d = g_ch_src_d_intra * g_frame_delay;
    static constexpr int g_ch_y = 256;
    static constexpr int g_ch_d = 512;
    static constexpr int g_ch_m = 512;
    static constexpr int g_ch_recon = 256;

    DrecDMCHTSProxy();
    ~DrecDMCHTSProxy() override;

    void add_ref_feature_from_frame(const at::Tensor& frame, bool apply_adaptor);
    py::tuple compress(const at::Tensor& x, int qp, bool reset_feature_memory,
                       int padding_b, int padding_r);
    std::vector<at::Tensor> decompress(const py::array_t<uint8_t>& bit_stream, int qp,
                                       int height, int width, int entropy_coder_parallel,
                                       bool reset_feature_memory);
    void set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                        const std::map<std::string, at::Tensor>& drec_tensors,
                        const std::map<std::string, int>& drec_ints,
                        float skip_threshold);

    // PHT-Tok progressive interface
    void pht_analyze(const at::Tensor& x, int qp, int padding_b, int padding_r);
    void pht_prepare();
    void pht_prepare_prior(int qp);
    void pht_extract_context();
    void pht_prior(const at::Tensor& hyper, int qp);
    void pht_prior_only(const at::Tensor& hyper, int qp);
    std::vector<at::Tensor> pht_masks() const;
    void pht_group(const at::Tensor& y, int group);
    std::vector<at::Tensor> pht_render(int groups, int qp, bool display, bool reset,
                                       int stage = 4, int total_layers = 4);
    std::vector<at::Tensor> pht_render_incremental(const at::Tensor& y, int groups, int qp,
                                                   bool display, bool reset,
                                                   int stage = 4, int total_layers = 4);
    std::vector<at::Tensor> pht_display();

private:
    void analyze_latents(int qp);
    void decode_prior();
    void pht_group_apply(const at::Tensor& y, int group, bool use_cached_means, bool save_means);
    std::vector<at::Tensor> pht_decode_and_finish(int qp, bool display, bool reset, int slot);
    void clear_cuda_graph();
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> get_mask_4x(const at::Tensor& y);
    void pre_allocate_tensors(const at::Tensor& frame);

    at::Tensor run_spatial_prior(const at::Tensor& x);
    at::Tensor run_decoder(const at::Tensor& y_hat, const at::Tensor& quant_i16);
    at::Tensor run_recon_head_reset(const at::Tensor& x) override;
    std::vector<at::Tensor> run_recon_head_display(const at::Tensor& x_i16);

private:
    // FP16 encoder-only & unaliased FP16 display proxies
    DMCHTSEncoderProxy m_encoder;
    DMCHTSHyperEncoderProxy m_hyper_encoder;
    DMCHTSReconHeadProxy m_recon_head_display;

    // HT-S-specific DREC INT16 subgraphs
    DrecConv1x1Param m_y_spatial_prior_reduction;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_1;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_2;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_3;

    DrecDepthConvBlockProxy m_sp[3];
    DrecConv1x1Param m_sp_conv3;
    at::Tensor m_sp_conv3_out;

    DrecDepthConvBlockProxy m_dec_conv[7];

    DrecDepthConvBlockProxy m_rhr_conv1;
    DrecDepthConvBlockProxy m_rhr_conv2[3];
    DrecConv1x1Param m_rhr_head;
    at::Tensor m_rhr_head_out;

    int m_b_memory{ 10 };
    int m_b_temporal_input{ 10 };

    // HT-S-specific CUDA graphs and buffers
    cudaGraphExec_t m_gexec_enc_0[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_enc_1[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_0[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_1{ nullptr };
    cudaGraphExec_t m_gexec_dec_2{ nullptr };
    cudaGraphExec_t m_gexec_dec_3[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_context[2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder_mod{ nullptr };
    cudaGraphExec_t m_gexec_pht_display{ nullptr };
    cudaGraphExec_t m_gexec_pht_reset{ nullptr };

    at::Tensor m_mask_0, m_mask_1, m_mask_2, m_mask_3;
    at::Tensor m_cat_spatial_prior_adaptor, m_reduced_params;
    at::Tensor m_temporal_input;
    int m_pht_exact_groups{ 0 };
    int m_pht_cached_means_group{ -1 };
    at::Tensor m_pht_y_hat_exact;
    at::Tensor m_pht_means_cache;
    std::vector<at::Tensor> m_x_hat;
};
