// nemotron_asr_internal.h: the Nemotron speech engine's state, shared by nemotron_asr.cpp (the C API, the host reference, the
// session) and nemotron_gpu.cpp (the device encoder, PLAN.md item 22, L3). Not part of the C API (nemotron_asr.h).
#ifndef NEMOTRON_ASR_INTERNAL_H
#define NEMOTRON_ASR_INTERNAL_H

#include "gguf_mmap.h"

#include <condition_variable>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nemo {

// the checkpoint's shapes; open checks the GGUF's nemotron_asr.* keys against them
constexpr int HIDDEN = 1024, FFN = 4096, HEADS = 8, HEAD_DIM = 128, LAYERS = 24, CONV_K = 9;  // the left context: per model
constexpr int SUB_C = 256, SUB_F = 17, SUB_IN = SUB_C * SUB_F, SUB_LAYERS = 2;  // the subsampling's conv layers after conv_in
constexpr int DEC = 640, DEC_LAYERS = 2, MAX_SYM = 10, N_MELS = 128, N_FFT = 512, WIN = 400, HOP = 160;  // the vocabulary: per model
constexpr float LN_EPS = 1e-5f;
constexpr float LOG_GUARD = 5.9604644775390625e-08f;  // 2^-24, the processor's LOG_ZERO_GUARD_VALUE

// The weights of one encoder block (the checkpoint's names: encoder.layers.N.*), in the checkpoint's row-major order.
struct Layer {
    const float *ff1_ln_w, *ff1_ln_b, *ff1_w1, *ff1_w2;
    const float *att_ln_w, *att_ln_b, *q_w, *k_w, *v_w, *o_w, *relk_w, *bias_u, *bias_v;
    const float *conv_ln_w, *conv_ln_b, *pw1_w, *dw_w, *conv_norm_w, *conv_norm_b, *pw2_w;
    const float *ff2_ln_w, *ff2_ln_b, *ff2_w1, *ff2_w2;
    const float *out_ln_w, *out_ln_b;
};

}  // namespace nemo

struct nemotron_asr {
    gguf_model_t* g = nullptr;
    int lookaheads[4] = {13, 6, 1, 0};
    int n_lookaheads = 4;
    int default_lookahead = 13;
    float preemph = 0.97f;
    // the vocabulary: the model's pieces, the blank the last of them (English 1025 with 1024; the 40-locale 13088 with 13087)
    int vocab = 0;
    int blank = 0;
    // the attention's left context in encoder frames: the checkpoint's sliding_window - 1 (English 70, the successor 56)
    int left_ctx = 70;
    // the language prompt of the 40-locale successor (none in the English model: n_prompts 0). The prompt projector maps
    // [encoder frame (HIDDEN), one-hot prompt (n_prompts)] through pr1 (prompt_hidden, ReLU) and pr2 (HIDDEN) before
    // encoder_projector; the locales map to their prompt ids (sorted by locale in the GGUF)
    int n_prompts = 0;
    int default_prompt = -1;
    int prompt_hidden = 0;
    const float *pr1_w = nullptr, *pr1_b = nullptr, *pr2_w = nullptr, *pr2_b = nullptr;
    std::vector<std::pair<std::string, int>> locales;
    std::vector<float> filters;  // [128][257]: the Slaney mel filters of the processor
    std::vector<float> hann;     // [400]: the periodic=False Hann window, centred in the 512-point frame by the STFT
    // subsampling: conv_in [256][1][3][3], two depthwise [256][1][3][3] and pointwise [256][256][1][1] layers, linear
    const float *conv_in_w = nullptr, *conv_in_b = nullptr;
    const float *sub_dw_w[nemo::SUB_LAYERS] = {}, *sub_dw_b[nemo::SUB_LAYERS] = {};
    const float *sub_pw_w[nemo::SUB_LAYERS] = {}, *sub_pw_b[nemo::SUB_LAYERS] = {};
    const float *sub_lin_w = nullptr, *sub_lin_b = nullptr;
    std::vector<nemo::Layer> layers;
    const float *enc_proj_w = nullptr, *enc_proj_b = nullptr;  // encoder_projector [640][1024]
    // the prediction net and the joint
    const float *emb = nullptr;  // [vocab][640]
    const float *lstm_wih[nemo::DEC_LAYERS] = {}, *lstm_whh[nemo::DEC_LAYERS] = {}, *lstm_bih[nemo::DEC_LAYERS] = {},
                *lstm_bhh[nemo::DEC_LAYERS] = {};
    const float *dec_proj_w = nullptr, *dec_proj_b = nullptr;  // decoder_projector [640][640]
    const float *joint_w = nullptr, *joint_b = nullptr;        // joint.head [vocab][640]
    std::vector<std::string> tokens;                           // the model's pieces, by id (the blank has none)
    std::vector<char> special;                                 // 1 for a control or unknown piece (left out of the text)
    std::vector<float> inv_freq;                               // the relative positions: 10000^(-2i / 1024), i < 512
    void* dev = nullptr;  // the device encoder's state (nemotron_gpu.cpp); null on the host path
    // the background push (nemotron_session_begin): one at a time per model, with the thread that runs it
    std::mutex push_mu;
    std::condition_variable push_cv;
    bool push_busy = false;
};

// One stream's encoder caches, in sddev::alloc memory (device-visible when the device path is on).
struct nemotron_stream {
    int look = 13;
    int chunks = 0;    // chunks encoded so far: the first one has the convolutions' initial pad
    int kv_len = 0;    // cached attention frames per layer (at most the model's left_ctx)
    size_t kv_bytes = 0;          // the bytes of k_cache and of v_cache
    float* k_cache = nullptr;     // [LAYERS][left_ctx][HIDDEN]
    float* v_cache = nullptr;     // [LAYERS][left_ctx][HIDDEN]
    float* conv_cache = nullptr;  // [LAYERS][CONV_K - 1][HIDDEN]: the depthwise convolutions' last frames
    float* sub_cache[3] = {};     // the subsampling convolutions' last freq-padded input row: [1][N_MELS + 3], [C][65 + 3], [C][33 + 3]
};

// the error of the last call (nemotron_asr_last_error)
void nemotron_set_error(const std::string& s);

// The device encoder (nemotron_gpu.cpp): the weights of the GGUF mapping registered and the kernels loaded (false, with the
// error set, when that fails); the release of both. nemotron_gpu_encode_chunk is nemotron_encode_chunk on the device: the same
// chunk, the same caches (in s), the encoder's output in out [frames][HIDDEN] (host memory). Returns the frames, or -1.
bool nemotron_gpu_open(nemotron_asr* m);
void nemotron_gpu_close(nemotron_asr* m);
int nemotron_gpu_encode_chunk(nemotron_asr* m, nemotron_stream* s, const float* mel, int n_frames, float* out);
/* The offline pass on the device (nemotron_encode_offline's): s is a new stream with the default look-ahead. Returns the frames. */
int nemotron_gpu_encode_offline(nemotron_asr* m, nemotron_stream* s, const float* mel, int n_frames, float* out);

#endif  // NEMOTRON_ASR_INTERNAL_H
