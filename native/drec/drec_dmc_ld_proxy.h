// Deterministic Reference & Entropy Core (DREC) Low-Delay (DMCLD) Proxy.
// Unaliases FP16 display recon head from deterministic INT16 reference m_feature_i.
#pragma once

#include "dmc_ld_proxy.h"
#include "drec_dmc_video_base.h"

class DrecDMCLDProxy : public DrecDMCVideoBase {
public:
    static constexpr int g_ch_src_d = g_ch_src_d_intra;
    static constexpr int g_ch_y = 128;
    static constexpr int g_ch_d = 256;
    static constexpr int g_ch_m = 256;

    DrecDMCLDProxy();
    ~DrecDMCLDProxy() override;

    void add_ref_feature_from_frame(const at::Tensor& frame, bool apply_adaptor);
    py::tuple compress(const at::Tensor& x, int qp, bool reset_feature_memory,
                       int padding_b, int padding_r);
    at::Tensor decompress(const py::array_t<uint8_t>& bit_stream, int qp, int height,
                          int width, int entropy_coder_parallel, bool reset_feature_memory);
    void set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                        const std::map<std::string, at::Tensor>& drec_tensors,
                        const std::map<std::string, int>& drec_ints,
                        float skip_threshold);

    // PHT-Tok progressive interface
    void pht_prepare();
    void pht_prepare_prior(int qp);
    void pht_extract_context();
    void pht_analyze(const at::Tensor& x, int qp, int padding_b, int padding_r);
    void pht_prior(const at::Tensor& z, int qp);
    void pht_prior_only(const at::Tensor& z, int qp);
    std::vector<at::Tensor> pht_masks() const;
    void pht_render(const at::Tensor& residuals, int qp, bool reset,
                    int stage = 8, int total_layers = 8);
    at::Tensor pht_display();

private:
    void prepare_context(bool has_memory);
    void decode_prior(int qp);
    void restore_y_latents(const at::Tensor& residuals);
    void restore_y_latents_cached(const at::Tensor& residuals);
    void reconstruct_y(const at::Tensor& residuals, int qp);
    void clear_cuda_graph();
    std::tuple<at::Tensor, at::Tensor> get_mask_2x(const at::Tensor& y);
    void pre_allocate_tensors(const at::Tensor& frame);

    at::Tensor run_spatial_prior(const at::Tensor& x);
    at::Tensor run_decoder(const at::Tensor& y_hat, const at::Tensor& quant_i16);
    at::Tensor run_recon_head_reset(const at::Tensor& x) override;
    at::Tensor run_recon_head_display(const at::Tensor& x_i16);

private:
    // FP16 encoder-only & unaliased FP16 display proxies
    DMCLDEncoderProxy m_encoder;
    DMCLDHyperEncoderProxy m_hyper_encoder;
    DMCLDReconHeadProxy m_recon_head_display;

    // LD-specific DREC INT16 subgraphs
    DrecDepthConvBlockProxy m_sp[2];
    DrecConv1x1Param m_sp_conv2;
    at::Tensor m_sp_conv2_out;

    DrecDepthConvBlockProxy m_dec_conv[3];
    DrecConv1x1Param m_dec_conv2;
    at::Tensor m_dec_conv2_out;

    DrecDepthConvBlockProxy m_rhr[3];
    DrecConv1x1Param m_rhr_head;
    at::Tensor m_rhr_head_out;

    int m_b_tp_in{ 10 };
    int m_b_tp_out{ 10 };

    // LD-specific CUDA graphs and buffers
    cudaGraphExec_t m_gexec_enc_0[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_enc_1[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_0[2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_1[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_dec_2{ nullptr };
    cudaGraphExec_t m_gexec_dec_3[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_context[2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_synthesis[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_pht_restore{ nullptr };
    cudaGraphExec_t m_gexec_pht_restore_cached{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder_mod{ nullptr };
    cudaGraphExec_t m_gexec_pht_display{ nullptr };
    cudaGraphExec_t m_gexec_pht_refresh{ nullptr };

    bool m_pht_mask0_exact{ false };
    at::Tensor m_mask_0, m_mask_1;
    at::Tensor m_cat_spatial_prior;
    at::Tensor m_x_hat;
};
