// Nemotron speech streaming on the host (PLAN.md item 22, L1): see nemotron_asr.h. The reference is transformers'
// NemotronAsrStreamingForRNNT (modeling_nemotron_asr_streaming.py, generation_nemotron_asr_streaming.py): the front end
// (feature_extraction_nemotron_asr_streaming.py), the encoder's streaming caches (NemotronAsrStreamingEncoderCausalConv*,
// DynamicSlidingWindowLayer, the chunked_limited mask), the relative-position attention (Transformer-XL's rel_shift), the
// RNN-T decoder and joint, and ParakeetRNNTGenerationMixin's greedy search. Float32 throughout, as the checkpoint. The encoder
// runs on the device by default (nemotron_gpu.cpp, the same chunk in the kernels of nemotron_gpu.hip); NEMOTRON_DEVICE=cpu
// keeps this file's host encoder, which is the reference the device is checked against.
#include "nemotron_asr.h"

#include "gguf_mmap.h"
#include "mel.h"
#include "nemotron_asr_internal.h"
#include "sd_device.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace nemo;

namespace {

thread_local std::string g_error;

void set_error(const std::string& s) { g_error = s; }

}  // namespace

void nemotron_set_error(const std::string& s) { set_error(s); }

struct nemotron_decoder {
    float h[DEC_LAYERS][DEC], c[DEC_LAYERS][DEC];
    float dec_out[DEC];       // the decoder projector's output for the current prediction
    int symbols = 0;          // consecutive non-blank emissions at the current frame
    std::vector<int> tokens;
    std::vector<int> token_frames;  // the encoder frame (0-based, over the whole stream) each token was emitted in
    int frames_seen = 0;            // encoder frames decoded so far
    int prompt = -1;                // the language prompt of the encoder frames (the default for a model that has prompts)
};

namespace {

// ---- the arithmetic ----

// the dot product with sixteen partial sums (the compiler vectorises it without fast-math)
inline float dot(const float* a, const float* b, int n) {
    float acc[16] = {0};
    int i = 0;
    for (; i + 16 <= n; i += 16)
        for (int k = 0; k < 16; ++k) acc[k] += a[i + k] * b[i + k];
    float s = 0.f;
    for (int k = 0; k < 16; ++k) s += acc[k];
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Y[T][out] = X[T][in] W^T + b (W is [out][in], row-major)
void linear(const float* W, const float* b, int out, int in, const float* X, int T, float* Y) {
#pragma omp parallel for schedule(static) if ((long)T * out >= 4096)
    for (int o = 0; o < out; ++o) {
        const float* w = W + (size_t)o * in;
        const float bias = b ? b[o] : 0.f;
        for (int t = 0; t < T; ++t) Y[(size_t)t * out + o] = bias + dot(w, X + (size_t)t * in, in);
    }
}

// LayerNorm over each row of X[T][n] (weight and bias of n)
void layer_norm_rows(const float* w, const float* b, int n, const float* X, int T, float* Y) {
    for (int t = 0; t < T; ++t) {
        const float* x = X + (size_t)t * n;
        float* y = Y + (size_t)t * n;
        double mean = 0;
        for (int i = 0; i < n; ++i) mean += x[i];
        mean /= n;
        double var = 0;
        for (int i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
        var /= n;
        const float inv = 1.0f / std::sqrt((float)var + LN_EPS);
        for (int i = 0; i < n; ++i) y[i] = ((float)(x[i] - mean)) * inv * w[i] + b[i];
    }
}

inline float silu(float v) { return v / (1.0f + std::exp(-v)); }
inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// The feed-forward module: linear2(silu(linear1(x))), no biases (attention_bias is false in the checkpoint)
void feed_forward(const float* w1, const float* w2, const float* X, int T, std::vector<float>& out) {
    std::vector<float> h((size_t)T * FFN);
    linear(w1, nullptr, FFN, HIDDEN, X, T, h.data());
    for (float& v : h) v = silu(v);
    out.assign((size_t)T * HIDDEN, 0.f);
    linear(w2, nullptr, HIDDEN, FFN, h.data(), T, out.data());
}

// ---- the front end ----

// the Slaney mel filters with the STFT's 257 bins (mel.h's mel_filter_bank: transformers' mel_filter_bank, slaney)
// and the window: the periodic=False Hann of 400 samples, zero-padded to the 512-point frame's centre
void fill_front_end(nemotron_asr* m) {
    m->filters.assign((size_t)N_MELS * (N_FFT / 2 + 1), 0.f);
    mel_filter_bank(N_MELS, N_FFT, 16000, 0.0, 8000.0, m->filters.data());
    m->hann.assign(WIN, 0.f);
    for (int k = 0; k < WIN; ++k) m->hann[k] = (float)(0.5 - 0.5 * std::cos(2.0 * M_PI * k / (WIN - 1)));
}

// in-place radix-2 FFT of a power-of-two length
void fft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * M_PI / (double)len;
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < len / 2; ++k) {
                const std::complex<double> w(std::cos(ang * (double)k), std::sin(ang * (double)k));
                const std::complex<double> u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
    }
}

// the preemphasised signal at sample i: zero outside the clip (the processor masks the padding after the filter)
inline float preemphasised(const float* x, size_t n, float p, long i) {
    if (i < 0 || (size_t)i >= n) return 0.f;
    return i == 0 ? x[0] : x[i] - p * x[i - 1];
}

// One frame's log-mel from its 512-sample window: y(start + k) is the preemphasised signal (k < 512), the Hann window
// sits at 56..455 of the frame (torch.stft zero-pads the 400-sample window), and row gets N_MELS values.
template <class Y>
void window_log_mel(const nemotron_asr* m, long start, Y&& y, std::vector<std::complex<double>>& buf, float* row) {
    for (int k = 0; k < N_FFT; ++k) {
        const int wk = k - (N_FFT - WIN) / 2;
        const float w = (wk >= 0 && wk < WIN) ? m->hann[wk] : 0.f;
        buf[k] = w == 0.f ? 0.0 : (double)w * (double)y(start + k);
    }
    fft(buf);
    float power[N_FFT / 2 + 1];
    for (int k = 0; k <= N_FFT / 2; ++k) power[k] = (float)std::norm(buf[k]);
    for (int b = 0; b < N_MELS; ++b) {
        const float* filt = m->filters.data() + (size_t)b * (N_FFT / 2 + 1);
        float s = 0.f;
        for (int k = 0; k <= N_FFT / 2; ++k) s += filt[k] * power[k];
        row[b] = std::log(s + LOG_GUARD);
    }
}

}  // namespace

// ---- the model ----

namespace {

const float* tensor(const gguf_model_t* g, const std::string& name, size_t count) {
    size_t bytes = 0;
    const void* p = gguf_get_tensor_ptr(g, name.c_str(), &bytes);
    if (!p) { set_error("missing tensor " + name); return nullptr; }
    if (bytes != count * sizeof(float)) {
        set_error(name + ": " + std::to_string(bytes) + " bytes, expected " + std::to_string(count * sizeof(float)));
        return nullptr;
    }
    return static_cast<const float*>(p);
}

// the checkpoint's weights by name; false (set_error) when one is missing or has another size
bool load_weights(nemotron_asr* m) {
    const gguf_model_t* g = m->g;
    const float* p = nullptr;
#define NEED(dst, name, count) do { p = tensor(g, (name), (count)); if (!p) return false; dst = p; } while (0)
    NEED(m->conv_in_w, "encoder.subsampling.conv_in.weight", (size_t)SUB_C * 9);
    NEED(m->conv_in_b, "encoder.subsampling.conv_in.bias", SUB_C);
    for (int l = 0; l < SUB_LAYERS; ++l) {
        const std::string s = "encoder.subsampling.layers." + std::to_string(l);
        NEED(m->sub_dw_w[l], s + ".depthwise_conv.weight", (size_t)SUB_C * 9);
        NEED(m->sub_dw_b[l], s + ".depthwise_conv.bias", SUB_C);
        NEED(m->sub_pw_w[l], s + ".pointwise_conv.weight", (size_t)SUB_C * SUB_C);
        NEED(m->sub_pw_b[l], s + ".pointwise_conv.bias", SUB_C);
    }
    NEED(m->sub_lin_w, "encoder.subsampling.linear.weight", (size_t)HIDDEN * SUB_IN);
    NEED(m->sub_lin_b, "encoder.subsampling.linear.bias", HIDDEN);
    m->layers.resize(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        Layer& L = m->layers[l];
        const std::string b = "encoder.layers." + std::to_string(l) + ".";
        const size_t HH = (size_t)HIDDEN * HIDDEN, HF = (size_t)FFN * HIDDEN;
        NEED(L.ff1_ln_w, b + "norm_feed_forward1.weight", HIDDEN);
        NEED(L.ff1_ln_b, b + "norm_feed_forward1.bias", HIDDEN);
        NEED(L.ff1_w1, b + "feed_forward1.linear1.weight", HF);
        NEED(L.ff1_w2, b + "feed_forward1.linear2.weight", HF);
        NEED(L.att_ln_w, b + "norm_self_att.weight", HIDDEN);
        NEED(L.att_ln_b, b + "norm_self_att.bias", HIDDEN);
        NEED(L.q_w, b + "self_attn.q_proj.weight", HH);
        NEED(L.k_w, b + "self_attn.k_proj.weight", HH);
        NEED(L.v_w, b + "self_attn.v_proj.weight", HH);
        NEED(L.o_w, b + "self_attn.o_proj.weight", HH);
        NEED(L.relk_w, b + "self_attn.relative_k_proj.weight", HH);
        NEED(L.bias_u, b + "self_attn.bias_u", HIDDEN);
        NEED(L.bias_v, b + "self_attn.bias_v", HIDDEN);
        NEED(L.conv_ln_w, b + "norm_conv.weight", HIDDEN);
        NEED(L.conv_ln_b, b + "norm_conv.bias", HIDDEN);
        NEED(L.pw1_w, b + "conv.pointwise_conv1.weight", (size_t)2 * HIDDEN * HIDDEN);
        NEED(L.dw_w, b + "conv.depthwise_conv.weight", (size_t)HIDDEN * CONV_K);
        NEED(L.conv_norm_w, b + "conv.norm.weight", HIDDEN);
        NEED(L.conv_norm_b, b + "conv.norm.bias", HIDDEN);
        NEED(L.pw2_w, b + "conv.pointwise_conv2.weight", HH);
        NEED(L.ff2_ln_w, b + "norm_feed_forward2.weight", HIDDEN);
        NEED(L.ff2_ln_b, b + "norm_feed_forward2.bias", HIDDEN);
        NEED(L.ff2_w1, b + "feed_forward2.linear1.weight", HF);
        NEED(L.ff2_w2, b + "feed_forward2.linear2.weight", HF);
        NEED(L.out_ln_w, b + "norm_out.weight", HIDDEN);
        NEED(L.out_ln_b, b + "norm_out.bias", HIDDEN);
    }
    NEED(m->enc_proj_w, "encoder_projector.weight", (size_t)DEC * HIDDEN);
    NEED(m->enc_proj_b, "encoder_projector.bias", DEC);
    if (m->n_prompts > 0) {  // the 40-locale successor's prompt projector (linear_1 reads the frame, then the one-hot prompt)
        const size_t in = (size_t)HIDDEN + (size_t)m->n_prompts;
        NEED(m->pr1_w, "prompt_projector.linear_1.weight", (size_t)m->prompt_hidden * in);
        NEED(m->pr1_b, "prompt_projector.linear_1.bias", (size_t)m->prompt_hidden);
        NEED(m->pr2_w, "prompt_projector.linear_2.weight", (size_t)HIDDEN * m->prompt_hidden);
        NEED(m->pr2_b, "prompt_projector.linear_2.bias", HIDDEN);
    }
    NEED(m->emb, "decoder.embedding.weight", (size_t)m->vocab * DEC);
    for (int l = 0; l < DEC_LAYERS; ++l) {
        const std::string s = "decoder.lstm.";
        NEED(m->lstm_wih[l], s + "weight_ih_l" + std::to_string(l), (size_t)4 * DEC * DEC);
        NEED(m->lstm_whh[l], s + "weight_hh_l" + std::to_string(l), (size_t)4 * DEC * DEC);
        NEED(m->lstm_bih[l], s + "bias_ih_l" + std::to_string(l), (size_t)4 * DEC);
        NEED(m->lstm_bhh[l], s + "bias_hh_l" + std::to_string(l), (size_t)4 * DEC);
    }
    NEED(m->dec_proj_w, "decoder.decoder_projector.weight", (size_t)DEC * DEC);
    NEED(m->dec_proj_b, "decoder.decoder_projector.bias", DEC);
    NEED(m->joint_w, "joint.head.weight", (size_t)m->vocab * DEC);
    NEED(m->joint_b, "joint.head.bias", (size_t)m->vocab);
#undef NEED
    return true;
}

// the hyperparameters the code is written for: the GGUF must say the same (a checkpoint of another shape is refused)
bool check_hyperparameters(const gguf_model_t* g) {
    struct { const char* key; int64_t want; } want[] = {
        {"n_mels", N_MELS}, {"n_fft", N_FFT}, {"win_length", WIN}, {"hop_length", HOP}, {"sample_rate", 16000},
        {"n_audio_state", HIDDEN}, {"n_audio_layer", LAYERS}, {"n_audio_head", HEADS}, {"n_audio_ffn", FFN},
        {"conv_kernel", CONV_K}, {"subsampling_factor", 8},
        {"subsampling_channels", SUB_C}, {"subsampling_kernel", 3}, {"subsampling_stride", 2},
        {"decoder_hidden", DEC}, {"decoder_layers", DEC_LAYERS}, {"max_symbols", MAX_SYM}};
    for (const auto& w : want) {
        const std::string key = std::string("nemotron_asr.") + w.key;
        const int64_t have = gguf_arch_int(g, w.key, -1);
        if (have != w.want) {
            set_error(key + " is " + std::to_string(have) + ", the code is written for " + std::to_string(w.want));
            return false;
        }
    }
    return true;
}

// the vocabulary: the model's pieces, the blank the last of them (English 1025 with the blank 1024; the successor 13088, 13087)
bool read_vocab(nemotron_asr* m) {
    m->vocab = (int)gguf_arch_int(m->g, "n_vocab", -1);
    m->blank = (int)gguf_arch_int(m->g, "blank_id", -1);
    if (m->vocab <= 0 || m->blank != m->vocab - 1) {
        set_error("nemotron_asr.n_vocab and blank_id: the blank must be the last piece (" + std::to_string(m->vocab) + ", " +
                  std::to_string(m->blank) + ")");
        return false;
    }
    return true;
}

// the attention's left context: the checkpoint's sliding_window less the current frame (the reference: left_context =
// sliding_window - 1; English 71 gives 70, the successor 57 gives 56)
bool read_left_context(nemotron_asr* m) {
    m->left_ctx = (int)gguf_arch_int(m->g, "sliding_window", 0) - 1;
    if (m->left_ctx < 1 || m->left_ctx > 4096) {
        set_error("nemotron_asr.sliding_window: the left context (sliding_window - 1) is out of range: " +
                  std::to_string(m->left_ctx));
        return false;
    }
    return true;
}

// the language prompt (the successor's; none when n_prompts is 0): the default, the hidden width, and the locale table (two
// arrays of the same length: the locale and its prompt id)
bool read_prompts(nemotron_asr* m) {
    m->n_prompts = (int)gguf_arch_int(m->g, "n_prompts", 0);
    if (m->n_prompts == 0) return true;
    m->default_prompt = (int)gguf_arch_int(m->g, "default_prompt", -1);
    m->prompt_hidden = (int)gguf_arch_int(m->g, "prompt_hidden", -1);
    if (m->n_prompts < 0 || m->default_prompt < 0 || m->default_prompt >= m->n_prompts || m->prompt_hidden <= 0) {
        set_error("nemotron_asr: the language prompt's n_prompts, default_prompt or prompt_hidden is out of range");
        return false;
    }
    const char** locales = nullptr;
    size_t n = 0;
    int32_t type = 0;
    const void* ids = nullptr;
    size_t count = 0;
    const int32_t GGUF_UINT32 = 4;
    if (gguf_kv_get_string_array(m->g, "nemotron_asr.prompt_locales", &locales, &n) != 0 ||
        gguf_kv_get_array(m->g, "nemotron_asr.prompt_ids", &type, &ids, &count) != 0 || type != GGUF_UINT32 || count != n) {
        set_error("nemotron_asr.prompt_locales and prompt_ids: missing, or not the same length");
        return false;
    }
    const uint32_t* v = static_cast<const uint32_t*>(ids);
    for (size_t i = 0; i < n; ++i) {
        if (v[i] >= (uint32_t)m->n_prompts) {
            gguf_free_string_array(locales, n);
            set_error("nemotron_asr.prompt_ids: an id is not below n_prompts");
            return false;
        }
        m->locales.emplace_back(locales[i], (int)v[i]);
    }
    gguf_free_string_array(locales, n);
    return true;
}

}  // namespace

const char* nemotron_asr_last_error(void) { return g_error.c_str(); }

nemotron_asr_t* nemotron_asr_open(const char* gguf_path) {
    nemotron_asr* m = new nemotron_asr();
    m->g = gguf_mmap_open(gguf_path);
    if (!m->g) { set_error(std::string("cannot open ") + gguf_path); delete m; return nullptr; }
    const char* arch = gguf_arch(m->g);
    if (!arch || std::strcmp(arch, "nemotron_asr") != 0) {
        set_error(std::string(gguf_path) + " is not a nemotron_asr GGUF");
        gguf_mmap_close(m->g);
        delete m;
        return nullptr;
    }
    if (!check_hyperparameters(m->g)) { gguf_mmap_close(m->g); delete m; return nullptr; }
    m->preemph = gguf_arch_float(m->g, "preemphasis", 0.97f);
    m->default_lookahead = (int)gguf_arch_int(m->g, "default_lookahead", 13);
    {
        int32_t type = 0;
        const void* data = nullptr;
        size_t count = 0;
        const int32_t GGUF_UINT32 = 4;  // the element type of the GGUF array
        if (gguf_kv_get_array(m->g, "nemotron_asr.lookaheads", &type, &data, &count) != 0 || type != GGUF_UINT32 || count == 0 ||
            count > 4) {
            set_error("nemotron_asr.lookaheads: missing, not U32, or more than four values");
            gguf_mmap_close(m->g);
            delete m;
            return nullptr;
        }
        const uint32_t* v = static_cast<const uint32_t*>(data);
        m->n_lookaheads = (int)count;
        for (size_t i = 0; i < count; ++i) m->lookaheads[i] = (int)v[i];
    }
    if (!read_vocab(m) || !read_left_context(m) || !read_prompts(m)) {
        gguf_mmap_close(m->g);
        delete m;
        return nullptr;
    }
    {
        const char** pieces = nullptr;
        size_t n = 0;
        // the converter writes the tokenizer's whole table: the model's pieces (the blank is the first of the rest), then
        // <pad> and <blank>, which the joint never emits (the decoder stops at the blank), so the first blank are the model's
        if (gguf_kv_get_string_array(m->g, "tokenizer.ggml.tokens", &pieces, &n) != 0 || n < (size_t)m->blank) {
            set_error("tokenizer.ggml.tokens: missing or fewer pieces than the model's " + std::to_string(m->blank));
            gguf_mmap_close(m->g);
            delete m;
            return nullptr;
        }
        m->tokens.assign(pieces, pieces + m->blank);
        gguf_free_string_array(pieces, n);
    }
    {
        // the control and unknown pieces (the language tags, <unk>: token types 3 and 2) are left out of the text, as the
        // processor's decode with skip_special_tokens does
        int32_t type = 0;
        const void* data = nullptr;
        size_t count = 0;
        const int32_t GGUF_INT32 = 5;
        if (gguf_kv_get_array(m->g, "tokenizer.ggml.token_type", &type, &data, &count) != 0 || type != GGUF_INT32 ||
            count < (size_t)m->blank) {
            set_error("tokenizer.ggml.token_type: missing, not I32, or fewer than the model's pieces");
            gguf_mmap_close(m->g);
            delete m;
            return nullptr;
        }
        const int32_t* t = static_cast<const int32_t*>(data);
        m->special.resize(m->blank);
        for (int i = 0; i < m->blank; ++i) m->special[i] = (t[i] == 2 || t[i] == 3) ? 1 : 0;
    }
    fill_front_end(m);
    m->inv_freq.resize(HIDDEN / 2);
    for (int i = 0; i < HIDDEN / 2; ++i) m->inv_freq[i] = (float)std::pow(10000.0, -2.0 * i / HIDDEN);
    if (!load_weights(m)) { gguf_mmap_close(m->g); delete m; return nullptr; }
    // the device encoder when a device is present (nemotron_gpu.cpp); NEMOTRON_DEVICE=cpu keeps the host reference
    const char* device = std::getenv("NEMOTRON_DEVICE");
    if (!(device && std::strcmp(device, "cpu") == 0) && sddev::enabled() && !nemotron_gpu_open(m)) {
        gguf_mmap_close(m->g);
        delete m;
        return nullptr;
    }
    return m;
}

void nemotron_asr_close(nemotron_asr_t* m) {
    if (!m) return;
    {
        std::unique_lock<std::mutex> lock(m->push_mu);
        m->push_cv.wait(lock, [m] { return !m->push_busy; });  // a background push still reads the weights: it ends first
    }
    nemotron_gpu_close(m);  // before the mapping is released: the device reads the weights through it
    gguf_mmap_close(m->g);
    delete m;
}

int nemotron_asr_n_mels(const nemotron_asr_t*) { return N_MELS; }
int nemotron_asr_vocab(const nemotron_asr_t* m) { return m ? m->vocab : 0; }
int nemotron_asr_blank(const nemotron_asr_t* m) { return m ? m->blank : -1; }
int nemotron_asr_prompts(const nemotron_asr_t* m) { return m ? m->n_prompts : 0; }
int nemotron_asr_default_prompt(const nemotron_asr_t* m) { return m ? m->default_prompt : -1; }
int nemotron_asr_prompt_id(const nemotron_asr_t* m, const char* locale) {
    if (!m || !locale) return -1;
    for (const auto& p : m->locales) {
        if (p.first == locale) return p.second;
    }
    return -1;
}
const char* nemotron_asr_locale_at(const nemotron_asr_t* m, int i, int* id) {
    if (!m || i < 0 || i >= (int)m->locales.size()) return nullptr;
    if (id) *id = m->locales[i].second;
    return m->locales[i].first.c_str();
}
int nemotron_asr_default_lookahead(const nemotron_asr_t* m) { return m->default_lookahead; }

int nemotron_asr_check_lookahead(const nemotron_asr_t* m, int lookahead) {
    for (int i = 0; i < m->n_lookaheads; ++i)
        if (m->lookaheads[i] == lookahead) return 1;
    return 0;
}

// ---- the front end ----

int nemotron_log_mel(const nemotron_asr_t* m, const float* samples, size_t n, size_t first, size_t n_frames, float* out) {
    if (!m || (!samples && n > 0) || !out) { set_error("nemotron_log_mel: bad arguments"); return -1; }
    std::vector<std::complex<double>> buf(N_FFT);
    for (size_t f = 0; f < n_frames; ++f) {
        float* row = out + f * N_MELS;
        // the processor's mask of a centred pass (features_lengths = floor(n / hop)): the frames past the clip's last whole hop
        if (first + f >= n / (size_t)HOP) {
            std::fill(row, row + N_MELS, 0.f);
            continue;
        }
        const long start = (long)((first + f) * HOP) - N_FFT / 2;  // the centred frame's first sample
        window_log_mel(m, start, [&](long i) { return preemphasised(samples, n, m->preemph, i); }, buf, row);
    }
    return 0;
}

// ---- the encoder ----

namespace {

// The subsampling's convolution with the stride 2 and the 3 x 3 kernel on X[C][T][F]: Y[C'][To][Fo], To = (T - 3) / 2 + 1.
// depthwise: output channel c reads input channel c only (its weight is [c][0][3][3]); otherwise all input channels.
void conv3x3s2(const float* W, const float* b, int cout, int cin, bool depthwise, const float* X, int T, int F,
               std::vector<float>& Y, int& To, int& Fo) {
    To = (T - 3) / 2 + 1;
    Fo = (F - 3) / 2 + 1;
    Y.assign((size_t)cout * To * Fo, 0.f);
    for (int co = 0; co < cout; ++co)
        for (int t = 0; t < To; ++t)
            for (int f = 0; f < Fo; ++f) {
                float acc = b[co];
                if (depthwise) {
                    for (int kh = 0; kh < 3; ++kh)
                        for (int kw = 0; kw < 3; ++kw)
                            acc += W[(co * 3 + kh) * 3 + kw] * X[((size_t)co * T + 2 * t + kh) * F + 2 * f + kw];
                } else {
                    for (int ci = 0; ci < cin; ++ci)
                        for (int kh = 0; kh < 3; ++kh)
                            for (int kw = 0; kw < 3; ++kw)
                                acc += W[((co * cin + ci) * 3 + kh) * 3 + kw] *
                                       X[((size_t)ci * T + 2 * t + kh) * F + 2 * f + kw];
                }
                Y[((size_t)co * To + t) * Fo + f] = acc;
            }
}

// The 1 x 1 convolution (the pointwise layers) on X[C][T][F] -> Y[C'][T][F]
void pointwise(const float* W, const float* b, int cout, int cin, const float* X, int T, int F, std::vector<float>& Y) {
    Y.assign((size_t)cout * T * F, 0.f);
    for (int co = 0; co < cout; ++co)
        for (int t = 0; t < T; ++t)
            for (int f = 0; f < F; ++f) {
                float acc = b[co];
                for (int ci = 0; ci < cin; ++ci) acc += W[(size_t)co * cin + ci] * X[((size_t)ci * T + t) * F + f];
                Y[((size_t)co * T + t) * F + f] = acc;
            }
}

// X[C][T][F] padded along the frequency axis: 2 zeros before and 1 after (the kernel 3, stride 2 causal padding)
std::vector<float> pad_freq(const float* X, int C, int T, int F) {
    const int Fp = F + 3;
    std::vector<float> xp((size_t)C * T * Fp, 0.f);
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < T; ++t)
            std::memcpy(&xp[((size_t)c * T + t) * Fp + 2], X + ((size_t)c * T + t) * F, F * sizeof(float));
    return xp;
}

// the time axis: pre zero rows, then the cached row (streaming) and the T rows of xp, then suf zero rows
std::vector<float> pad_time(const std::vector<float>& xp, int C, int T, int Fp, int pre, const float* cache_row, int suf,
                            int& Tb) {
    Tb = pre + (cache_row ? 1 : 0) + T + suf;
    std::vector<float> buf((size_t)C * Tb * Fp, 0.f);
    for (int c = 0; c < C; ++c) {
        int r = pre;
        if (cache_row) {
            std::memcpy(&buf[((size_t)c * Tb + r) * Fp], cache_row + (size_t)c * Fp, Fp * sizeof(float));
            ++r;
        }
        std::memcpy(&buf[((size_t)c * Tb + r) * Fp], &xp[(size_t)c * T * Fp], (size_t)T * Fp * sizeof(float));
    }
    return buf;
}

// The subsampling (conv_in, two depthwise-separable stages; relu after each): mel[M][128] -> frames [T8][1024].
// stream: the chunk follows the streaming caches (the initial pad of the first chunk, the cached row); otherwise the
// offline causal padding of the whole clip (2 zeros before, 1 after, as transformers' non-streaming pass).
int subsample(const nemotron_asr* m, nemotron_stream* st, bool stream, const float* mel, int M, std::vector<float>& frames) {
    const bool first = st->chunks == 0;
    // conv_in: one channel of [M][128]
    std::vector<float> y, z;
    int To = 0, Fo = 0;
    {
        std::vector<float> xp = pad_freq(mel, 1, M, N_MELS);
        const int pre = stream ? (first ? 1 : 0) : 2;
        int Tb = 0;
        std::vector<float> buf = pad_time(xp, 1, M, N_MELS + 3, pre, stream ? st->sub_cache[0] : nullptr,
                                          stream ? 0 : 1, Tb);
        if (stream)  // the last row of this chunk
            std::memcpy(st->sub_cache[0], xp.data() + (xp.size() - (N_MELS + 3)), (N_MELS + 3) * sizeof(float));
        conv3x3s2(m->conv_in_w, m->conv_in_b, SUB_C, 1, false, buf.data(), Tb, N_MELS + 3, y, To, Fo);
        for (float& v : y) v = v > 0.f ? v : 0.f;
    }
    int C = SUB_C, T = To, F = Fo;
    for (int l = 0; l < SUB_LAYERS; ++l) {
        std::vector<float> xp = pad_freq(y.data(), C, T, F);
        const int Fp = F + 3;
        const int pre = stream ? (first ? 1 : 0) : 2;
        int Tb = 0;
        std::vector<float> buf =
            pad_time(xp, C, T, Fp, pre, stream ? st->sub_cache[l + 1] : nullptr, stream ? 0 : 1, Tb);
        if (stream) {
            for (int c = 0; c < C; ++c)
                std::memcpy(&st->sub_cache[l + 1][(size_t)c * Fp], &xp[((size_t)c * T + (T - 1)) * Fp], Fp * sizeof(float));
        }
        int To2 = 0, Fo2 = 0;
        conv3x3s2(m->sub_dw_w[l], m->sub_dw_b[l], C, 1, true, buf.data(), Tb, Fp, z, To2, Fo2);
        pointwise(m->sub_pw_w[l], m->sub_pw_b[l], C, C, z.data(), To2, Fo2, y);
        for (float& v : y) v = v > 0.f ? v : 0.f;
        T = To2;
        F = Fo2;
    }
    if (F != SUB_F || C != SUB_C) return -1;
    // [C][T][F] to frames [T][C * F] (transformers' transpose and reshape), then the linear to the encoder's width
    std::vector<float> flat((size_t)T * SUB_IN);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c)
            for (int f = 0; f < F; ++f) flat[(size_t)t * SUB_IN + c * F + f] = y[((size_t)c * T + t) * F + f];
    frames.assign((size_t)T * HIDDEN, 0.f);
    linear(m->sub_lin_w, m->sub_lin_b, HIDDEN, SUB_IN, flat.data(), T, frames.data());
    return T;
}

// The encoder's blocks over x[T][1024] for a chunk of T frames after P cached ones (the mask and the relative positions
// of a chunk: P + T keys, the query i at position P + i in the cache's frame; each query sees the keys of its own
// chunk and the left_ctx / (look + 1) chunks before it, the chunks being look + 1 frames long).
void encode_blocks(const nemotron_asr* m, nemotron_stream* st, int look, int T, std::vector<float>& x, float* out) {
    const int P = st->kv_len;
    const int S = P + T;
    const int Pp = 2 * S - 1;  // the relative positions: S - 1 down to -(S - 1)
    const int c = look + 1;    // the chunk length of the mask
    const int Lc = m->left_ctx / c;
    const float scaling = 1.0f / std::sqrt((float)HEAD_DIM);
    std::vector<float> pos((size_t)Pp * HIDDEN);
    for (int k = 0; k < Pp; ++k) {
        const double p = (double)(S - 1 - k);
        for (int i = 0; i < HIDDEN / 2; ++i) {
            const double ang = p * (double)m->inv_freq[i];
            pos[(size_t)k * HIDDEN + 2 * i] = (float)std::sin(ang);
            pos[(size_t)k * HIDDEN + 2 * i + 1] = (float)std::cos(ang);
        }
    }
    const int keep = S < m->left_ctx ? S : m->left_ctx;
    std::vector<float> ln((size_t)T * HIDDEN), tmp((size_t)T * HIDDEN), Q((size_t)T * HIDDEN), Kn((size_t)T * HIDDEN),
        Vn((size_t)T * HIDDEN), Kf((size_t)S * HIDDEN), Vf((size_t)S * HIDDEN), RK((size_t)Pp * HIDDEN),
        ctx((size_t)T * HIDDEN), BDR((size_t)T * Pp), G((size_t)T * HIDDEN), A((size_t)T * 2 * HIDDEN);
    std::vector<float> score(S), D((size_t)T * HIDDEN);
    std::vector<float> qu(HEAD_DIM), qv(HEAD_DIM);

    for (int l = 0; l < LAYERS; ++l) {
        const Layer& L = m->layers[l];
        // the first feed-forward (half step)
        layer_norm_rows(L.ff1_ln_w, L.ff1_ln_b, HIDDEN, x.data(), T, ln.data());
        feed_forward(L.ff1_w1, L.ff1_w2, ln.data(), T, tmp);
        for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * tmp[i];

        // the self-attention with the cache of the last keys and values
        layer_norm_rows(L.att_ln_w, L.att_ln_b, HIDDEN, x.data(), T, ln.data());
        linear(L.q_w, nullptr, HIDDEN, HIDDEN, ln.data(), T, Q.data());
        linear(L.k_w, nullptr, HIDDEN, HIDDEN, ln.data(), T, Kn.data());
        linear(L.v_w, nullptr, HIDDEN, HIDDEN, ln.data(), T, Vn.data());
        if (P) {
            std::memcpy(Kf.data(), &st->k_cache[(size_t)l * m->left_ctx * HIDDEN], (size_t)P * HIDDEN * sizeof(float));
            std::memcpy(Vf.data(), &st->v_cache[(size_t)l * m->left_ctx * HIDDEN], (size_t)P * HIDDEN * sizeof(float));
        }
        std::memcpy(&Kf[(size_t)P * HIDDEN], Kn.data(), (size_t)T * HIDDEN * sizeof(float));
        std::memcpy(&Vf[(size_t)P * HIDDEN], Vn.data(), (size_t)T * HIDDEN * sizeof(float));
        linear(L.relk_w, nullptr, HIDDEN, HIDDEN, pos.data(), Pp, RK.data());
        // the cache for the next chunk: the last m->left_ctx keys and values of this layer
        std::memcpy(&st->k_cache[(size_t)l * m->left_ctx * HIDDEN], &Kf[(size_t)(S - keep) * HIDDEN], (size_t)keep * HIDDEN * sizeof(float));
        std::memcpy(&st->v_cache[(size_t)l * m->left_ctx * HIDDEN], &Vf[(size_t)(S - keep) * HIDDEN], (size_t)keep * HIDDEN * sizeof(float));

        std::fill(ctx.begin(), ctx.end(), 0.f);
        for (int h = 0; h < HEADS; ++h) {
            const int ho = h * HEAD_DIM;
            // the positional term for every query: BDR[i][p] = (q_i + bias_v) . RK[p]
            for (int i = 0; i < T; ++i) {
                for (int d = 0; d < HEAD_DIM; ++d) qv[d] = Q[(size_t)i * HIDDEN + ho + d] + L.bias_v[ho + d];
                for (int p = 0; p < Pp; ++p) BDR[(size_t)i * Pp + p] = dot(qv.data(), &RK[(size_t)p * HIDDEN + ho], HEAD_DIM);
            }
            for (int i = 0; i < T; ++i) {
                for (int d = 0; d < HEAD_DIM; ++d) qu[d] = Q[(size_t)i * HIDDEN + ho + d] + L.bias_u[ho + d];
                for (int j = 0; j < S; ++j) {
                    const float ac = dot(qu.data(), &Kf[(size_t)j * HIDDEN + ho], HEAD_DIM);
                    // transformers' _rel_shift: row i of the (Q, P) matrix is read from the padded (Q, P + 1) one's flat
                    // order, so the element (i, j) comes from query i2 and position c2 - 1 of the flat index e
                    const long mi = (long)i * Pp + j;
                    const long r = mi / T, col = mi % T;
                    const long e = (r + 1) * T + col;
                    const long i2 = e / (Pp + 1), c2 = e % (Pp + 1);
                    const float bd = c2 == 0 ? 0.f : BDR[(size_t)i2 * Pp + (c2 - 1)];
                    // the chunked_limited mask: the query's chunk less the key's chunk, 0 .. Lc
                    const long qc = (long)(P + i) / c, kc = (long)j / c;
                    const long dc = qc - kc;
                    const bool allowed = dc >= 0 && dc <= Lc;
                    score[j] = allowed ? scaling * (ac + bd) : -INFINITY;
                }
                float mx = -INFINITY;
                for (int j = 0; j < S; ++j) mx = score[j] > mx ? score[j] : mx;
                float sum = 0.f;
                for (int j = 0; j < S; ++j) {
                    score[j] = std::exp(score[j] - mx);
                    sum += score[j];
                }
                for (int j = 0; j < S; ++j) score[j] /= sum;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    float acc = 0.f;
                    for (int j = 0; j < S; ++j) acc += score[j] * Vf[(size_t)j * HIDDEN + ho + d];
                    ctx[(size_t)i * HIDDEN + ho + d] = acc;
                }
            }
        }
        linear(L.o_w, nullptr, HIDDEN, HIDDEN, ctx.data(), T, tmp.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];

        // the convolution module: pointwise (GLU), causal depthwise with its cache, norm, silu, pointwise
        layer_norm_rows(L.conv_ln_w, L.conv_ln_b, HIDDEN, x.data(), T, ln.data());
        linear(L.pw1_w, nullptr, 2 * HIDDEN, HIDDEN, ln.data(), T, A.data());
        for (int t = 0; t < T; ++t)
            for (int ch = 0; ch < HIDDEN; ++ch)
                G[(size_t)t * HIDDEN + ch] = A[(size_t)t * 2 * HIDDEN + ch] * sigmoid(A[(size_t)t * 2 * HIDDEN + HIDDEN + ch]);
        // the padded rows: the layer's cache (the previous CONV_K - 1 frames), then this chunk's
        std::vector<float> padded((size_t)(CONV_K - 1 + T) * HIDDEN);
        float* cache = &st->conv_cache[(size_t)l * (CONV_K - 1) * HIDDEN];
        std::memcpy(padded.data(), cache, (size_t)(CONV_K - 1) * HIDDEN * sizeof(float));
        std::memcpy(&padded[(size_t)(CONV_K - 1) * HIDDEN], G.data(), (size_t)T * HIDDEN * sizeof(float));
        for (int t = 0; t < T; ++t)
            for (int ch = 0; ch < HIDDEN; ++ch) {
                float acc = 0.f;
                for (int k = 0; k < CONV_K; ++k) acc += L.dw_w[ch * CONV_K + k] * padded[(size_t)(t + k) * HIDDEN + ch];
                D[(size_t)t * HIDDEN + ch] = acc;
            }
        std::memcpy(cache, &padded[(size_t)T * HIDDEN], (size_t)(CONV_K - 1) * HIDDEN * sizeof(float));
        layer_norm_rows(L.conv_norm_w, L.conv_norm_b, HIDDEN, D.data(), T, tmp.data());
        for (float& v : tmp) v = silu(v);
        linear(L.pw2_w, nullptr, HIDDEN, HIDDEN, tmp.data(), T, ln.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += ln[i];

        // the second feed-forward (half step) and the block's output norm
        layer_norm_rows(L.ff2_ln_w, L.ff2_ln_b, HIDDEN, x.data(), T, ln.data());
        feed_forward(L.ff2_w1, L.ff2_w2, ln.data(), T, tmp);
        for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * tmp[i];
        layer_norm_rows(L.out_ln_w, L.out_ln_b, HIDDEN, x.data(), T, ln.data());
        x.swap(ln);
    }
    st->kv_len = keep;
    std::memcpy(out, x.data(), (size_t)T * HIDDEN * sizeof(float));
}

// the greedy RNN-T step: the prediction net on one token (the LSTM's two layers, the decoder projector)
void prediction_step(const nemotron_asr* m, nemotron_decoder* d, int token) {
    std::vector<float> x(DEC);
    std::memcpy(x.data(), m->emb + (size_t)token * DEC, DEC * sizeof(float));
    for (int l = 0; l < DEC_LAYERS; ++l) {
        std::vector<float> gates(4 * DEC);
        for (int g = 0; g < 4 * DEC; ++g)
            gates[g] = m->lstm_bih[l][g] + m->lstm_bhh[l][g] + dot(m->lstm_wih[l] + (size_t)g * DEC, x.data(), DEC) +
                       dot(m->lstm_whh[l] + (size_t)g * DEC, d->h[l], DEC);
        for (int k = 0; k < DEC; ++k) {
            const float i = sigmoid(gates[k]), f = sigmoid(gates[DEC + k]);
            const float gg = std::tanh(gates[2 * DEC + k]), o = sigmoid(gates[3 * DEC + k]);
            d->c[l][k] = f * d->c[l][k] + i * gg;
            d->h[l][k] = o * std::tanh(d->c[l][k]);
        }
        std::memcpy(x.data(), d->h[l], DEC * sizeof(float));
    }
    for (int k = 0; k < DEC; ++k) d->dec_out[k] = m->dec_proj_b[k] + dot(m->dec_proj_w + (size_t)k * DEC, d->h[DEC_LAYERS - 1], DEC);
}

}  // namespace

int nemotron_encode_offline(nemotron_asr_t* m, const float* mel, int n_frames, float* out) {
    if (!m || !mel || !out || n_frames < 1) { set_error("nemotron_encode_offline: bad arguments"); return -1; }
    nemotron_stream* st = nemotron_stream_new(m, m->default_lookahead);
    if (!st) return -1;
    if (m->dev) {  // the device pass (nemotron_gpu.cpp): the same blocks over the window, from no cache
        const int T = nemotron_gpu_encode_offline(m, st, mel, n_frames, out);
        nemotron_stream_free(st);
        return T;
    }
    std::vector<float> frames;
    const int T = subsample(m, st, false, mel, n_frames, frames);
    if (T < 1) { nemotron_stream_free(st); set_error("nemotron_encode_offline: the clip is too short"); return -1; }
    encode_blocks(m, st, m->default_lookahead, T, frames, out);
    nemotron_stream_free(st);
    return T;
}

// the stream's caches in sddev memory (zeroed; device-visible when the device path is on): their sizes in bytes
namespace {
constexpr size_t CONV_BYTES = (size_t)LAYERS * (CONV_K - 1) * HIDDEN * sizeof(float);
constexpr size_t SUB_BYTES[3] = {(N_MELS + 3) * sizeof(float),              // conv_in's input: 1 channel, 128 + 3 freq
                                 (size_t)SUB_C * (65 + 3) * sizeof(float),  // layer 0's input: 256 channels, 65 + 3 freq
                                 (size_t)SUB_C * (33 + 3) * sizeof(float)}; // layer 1's input: 256 channels, 33 + 3 freq
}  // namespace

nemotron_stream_t* nemotron_stream_new(nemotron_asr_t* m, int lookahead) {
    if (!m || !nemotron_asr_check_lookahead(m, lookahead)) {
        set_error("nemotron_stream_new: the lookahead is not one the checkpoint supports (0, 1, 6 or 13)");
        return nullptr;
    }
    nemotron_stream* st = new nemotron_stream();
    st->look = lookahead;
    st->kv_bytes = (size_t)LAYERS * m->left_ctx * HIDDEN * sizeof(float);
    try {
        st->k_cache = static_cast<float*>(sddev::alloc(st->kv_bytes));
        st->v_cache = static_cast<float*>(sddev::alloc(st->kv_bytes));
        st->conv_cache = static_cast<float*>(sddev::alloc(CONV_BYTES));
        for (int i = 0; i < 3; ++i) st->sub_cache[i] = static_cast<float*>(sddev::alloc(SUB_BYTES[i]));
    } catch (const std::exception& e) {
        set_error(std::string("nemotron_stream_new: ") + e.what());
        nemotron_stream_free(st);
        return nullptr;
    }
    return st;
}

void nemotron_stream_free(nemotron_stream_t* s) {
    if (!s) return;
    sddev::release(s->k_cache, s->kv_bytes);
    sddev::release(s->v_cache, s->kv_bytes);
    sddev::release(s->conv_cache, CONV_BYTES);
    for (int i = 0; i < 3; ++i) sddev::release(s->sub_cache[i], SUB_BYTES[i]);
    delete s;
}

int nemotron_encode_chunk(nemotron_asr_t* m, nemotron_stream_t* s, const float* mel, int n_frames, float* out) {
    if (!m || !s || !mel || !out || n_frames < 1) { set_error("nemotron_encode_chunk: bad arguments"); return -1; }
    if (m->dev) {  // the device encoder (nemotron_gpu.cpp)
        const int T = nemotron_gpu_encode_chunk(m, s, mel, n_frames, out);
        if (T > 0) s->chunks += 1;
        return T;
    }
    std::vector<float> frames;
    const int T = subsample(m, s, true, mel, n_frames, frames);
    if (T < 1) { set_error("nemotron_encode_chunk: the chunk is too short"); return -1; }
    encode_blocks(m, s, s->look, T, frames, out);
    s->chunks += 1;
    return T;
}

// ---- the decoder ----

nemotron_decoder_t* nemotron_decoder_new(nemotron_asr_t* m) {
    if (!m) return nullptr;
    nemotron_decoder* d = new nemotron_decoder();
    std::memset(d->h, 0, sizeof d->h);
    std::memset(d->c, 0, sizeof d->c);
    d->prompt = m->n_prompts > 0 ? m->default_prompt : -1;  // auto, until nemotron_decoder_set_prompt
    prediction_step(m, d, m->blank);  // the blank is the transducer's first input
    return d;
}

void nemotron_decoder_free(nemotron_decoder_t* d) { delete d; }

nemotron_decoder_t* nemotron_decoder_clone(const nemotron_decoder_t* d) { return d ? new nemotron_decoder(*d) : nullptr; }

int nemotron_token_starts_word(const nemotron_asr_t* m, int id) {
    if (!m || id < 0 || id >= (int)m->tokens.size()) { set_error("nemotron_token_starts_word: bad arguments"); return -1; }
    return m->tokens[id].compare(0, 3, "\xe2\x96\x81") == 0 ? 1 : 0;
}

// The decoder's input for one encoder frame f [HIDDEN] into enc [DEC]: the language prompt's MLP first when the model has one
// (linear_1 over [f, one-hot prompt]: the one-hot is one column of its weights; ReLU; linear_2), then encoder_projector.
void project_frame(const nemotron_asr* m, const nemotron_decoder* d, const float* f, float* enc) {
    const float* x = f;
    std::vector<float> fused;
    if (m->n_prompts > 0 && d->prompt >= 0) {
        const int P = m->prompt_hidden, in = HIDDEN + m->n_prompts;
        std::vector<float> h(P);
        for (int j = 0; j < P; ++j) {
            const float* w = m->pr1_w + (size_t)j * in;
            const float v = m->pr1_b[j] + dot(w, f, HIDDEN) + w[HIDDEN + d->prompt];
            h[j] = v > 0.f ? v : 0.f;
        }
        fused.resize(HIDDEN);
        for (int k = 0; k < HIDDEN; ++k) fused[k] = m->pr2_b[k] + dot(m->pr2_w + (size_t)k * P, h.data(), P);
        x = fused.data();
    }
    for (int k = 0; k < DEC; ++k) enc[k] = m->enc_proj_b[k] + dot(m->enc_proj_w + (size_t)k * HIDDEN, x, HIDDEN);
}

int nemotron_decoder_set_prompt(const nemotron_asr_t* m, nemotron_decoder_t* d, int id) {
    if (!m || !d || m->n_prompts == 0 || id < 0 || id >= m->n_prompts) {
        set_error("nemotron_decoder_set_prompt: the model has no language prompt, or the id is out of range");
        return -1;
    }
    d->prompt = id;
    return 0;
}

int nemotron_project_frames(nemotron_asr_t* m, nemotron_decoder_t* d, const float* frames, int n_frames, float* out) {
    if (!m || !d || (!frames && n_frames > 0) || (!out && n_frames > 0)) {
        set_error("nemotron_project_frames: bad arguments");
        return -1;
    }
    for (int t = 0; t < n_frames; ++t) project_frame(m, d, frames + (size_t)t * HIDDEN, out + (size_t)t * DEC);
    return n_frames;
}

int nemotron_decode_frames(nemotron_asr_t* m, nemotron_decoder_t* d, const float* frames, int n_frames) {
    if (!m || !d || (!frames && n_frames > 0)) { set_error("nemotron_decode_frames: bad arguments"); return -1; }
    int emitted = 0;
    std::vector<float> enc(DEC), joint(DEC), logits(m->vocab);
    for (int t = 0; t < n_frames; ++t) {
        project_frame(m, d, frames + (size_t)t * HIDDEN, enc.data());
        d->symbols = 0;
        for (;;) {
            for (int k = 0; k < DEC; ++k) {
                const float v = enc[k] + d->dec_out[k];
                joint[k] = v > 0.f ? v : 0.f;  // the joint's activation is relu
            }
            int best = 0;
            float bv = -INFINITY;
            for (int v = 0; v < m->vocab; ++v) {
                logits[v] = m->joint_b[v] + dot(m->joint_w + (size_t)v * DEC, joint.data(), DEC);
                if (logits[v] > bv) { bv = logits[v]; best = v; }
            }
            if (best == m->blank) break;  // a blank: the next frame
            d->tokens.push_back(best);
            d->token_frames.push_back(d->frames_seen + t);
            ++emitted;
            prediction_step(m, d, best);
            if (++d->symbols >= MAX_SYM) break;  // the guard: after MAX_SYM symbols the frame is done
        }
        d->symbols = 0;
    }
    d->frames_seen += n_frames;
    return emitted;
}

int nemotron_decoder_n_tokens(const nemotron_decoder_t* d) { return d ? (int)d->tokens.size() : 0; }
const int* nemotron_decoder_tokens(const nemotron_decoder_t* d) { return d ? d->tokens.data() : nullptr; }

const int* nemotron_decoder_token_frames(const nemotron_decoder_t* d) { return d ? d->token_frames.data() : nullptr; }

int nemotron_tokens_text(const nemotron_asr_t* m, const int* ids, int n, char* text, size_t text_len) {
    if (!m || (!ids && n > 0) || !text || text_len == 0) { set_error("nemotron_tokens_text: bad arguments"); return -1; }
    std::string out;
    for (int k = 0; k < n; ++k) {
        const std::string& piece = m->tokens[ids[k]];
        if (m->special[ids[k]]) continue;  // skip_special_tokens: the language tags and <unk>, by their token type
        if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {  // a byte-fallback piece
            out.push_back((char)std::stoi(piece.substr(3, 2), nullptr, 16));
            continue;
        }
        for (size_t i = 0; i < piece.size();) {  // the Metaspace marker "▁" (U+2581) is a space
            if (piece.compare(i, 3, "\xe2\x96\x81") == 0) { out.push_back(' '); i += 3; }
            else out.push_back(piece[i++]);
        }
    }
    if (!out.empty() && out[0] == ' ') out.erase(0, 1);  // the leading space of the first piece (prepend_scheme always)
    if (out.size() + 1 > text_len) { set_error("nemotron_tokens_text: the text does not fit"); return -1; }
    std::memcpy(text, out.data(), out.size());
    text[out.size()] = '\0';
    return (int)out.size();
}

int nemotron_decoder_text(const nemotron_asr_t* m, const nemotron_decoder_t* d, char* text, size_t text_len) {
    if (!d) { set_error("nemotron_decoder_text: bad arguments"); return -1; }
    return nemotron_tokens_text(m, d->tokens.data(), (int)d->tokens.size(), text, text_len);
}

// ---- the session: a live stream (the front end, the encoder and the decoder) ----
//
// The chunks are the processor's streamed ones (tools/nemotron_oracle.py is their reference). The first chunk is the first
// 160 * 8R + 200 samples, with frames 0..8R; the preemphasis is zero past its end, and frames past floor(end / 160) are zero.
// Each later chunk has 8 (R + 1) frames: its frame f is the window at start + 160 f, where start = 160 * mel - 256 and mel is
// the chunk's first frame; the chunk's audio is 160 * 8 (R + 1) + 400 samples, zero past the clip's end, with no mask. A
// later chunk is encoded once its audio has arrived. The last chunk is the first whose audio reaches the clip's end.

// a token and the encoder frame it was emitted in (over the whole stream)
struct SessTok {
    int id;
    int frame;
};

struct nemotron_session {
    nemotron_stream_t* enc = nullptr;
    nemotron_decoder_t* dec = nullptr;
    long first_mel = 0;        // 1 + 8 R: the first chunk's frames, and the mel index of the second chunk
    long first_samples = 0;    // 160 * 8 R + 200: the audio of the first chunk
    long chunk_mel = 0;        // 8 (R + 1): the frames of each later chunk
    std::vector<float> x;      // the received samples, from x_base on
    long x_base = 0;           // the absolute index of x[0]
    long received = 0;         // samples pushed so far
    bool flushed = false;      // the clip has ended (last = 1 was pushed)
    bool first_done = false;   // the first chunk is encoded
    bool later_any = false;    // a later chunk is encoded
    bool later_done = false;   // the last chunk is encoded: no more chunks
    long next_mel = 0;         // the mel index of the next later chunk's first frame
    long last_end = 0;         // the audio end (exclusive) of the last later chunk
    int frames = 0;            // encoder frames encoded so far
    size_t polled = 0;        // committed tokens returned by nemotron_session_poll
    // the revision tier (nemotron_session_set_revision): the window in encoder frames (0: off), the committed decoder (the frames
    // before the frontier only), the frontier, the last revision's coverage, the tail (its tokens from the frontier to its
    // coverage), whether the final revision ran, and the committed tokens (what poll and the text give; with the tier off, the
    // live tokens as they are emitted)
    int window = 0;
    nemotron_decoder_t* cdec = nullptr;
    int cut = 0;
    int cover_prev = 0;
    bool revised_final = false;
    std::vector<SessTok> tail;
    std::vector<SessTok> committed;
    nemotron_chunk_hook hook = nullptr;
    void* user = nullptr;
    // the background push (nemotron_session_begin): its thread, and its result under job_mu (job_status: 0 running, 1 done,
    // -1 failed, 2 none: a finished push is taken once)
    mutable std::mutex job_mu;
    std::thread job_th;
    int job_status = 2;
    int job_frames = 0;
    std::string job_error;
};

namespace {

const long NO_LIMIT = std::numeric_limits<long>::max();

// the clip's sample at absolute index i: zero outside the samples received
inline float session_sample(const nemotron_session* s, long i) {
    if (i < 0 || i >= s->received) return 0.f;
    return s->x[(size_t)(i - s->x_base)];
}

// Encodes one chunk of n_mel frames, the first of them with the window at start. The preemphasis is zero from masked_from on,
// and the frames from zero_from on (absolute mel indices) are zero. Returns false on a failure (nemotron_asr_last_error).
bool encode_chunk(nemotron_asr_t* m, nemotron_session* s, long start, int n_mel, long masked_from, long zero_from) {
    const long frame0 = (start + N_FFT / 2) / HOP;  // the absolute mel index of the chunk's first frame
    std::vector<float> mel((size_t)n_mel * N_MELS);
    std::vector<std::complex<double>> buf(N_FFT);
    for (int f = 0; f < n_mel; ++f) {
        float* row = mel.data() + (size_t)f * N_MELS;
        if (frame0 + f >= zero_from) {
            std::fill(row, row + N_MELS, 0.f);
            continue;
        }
        window_log_mel(m, start + (long)HOP * f, [&](long i) -> float {
            if (i < 0 || i >= masked_from) return 0.f;
            return session_sample(s, i) - (i >= 1 ? m->preemph * session_sample(s, i - 1) : 0.f);
        }, buf, row);
    }
    std::vector<float> enc((size_t)(n_mel / 8 + 4) * HIDDEN);
    const int E = nemotron_encode_chunk(m, s->enc, mel.data(), n_mel, enc.data());
    if (E < 0) return false;
    if (nemotron_decode_frames(m, s->dec, enc.data(), E) < 0) return false;
    if (s->hook) s->hook(s->user, mel.data(), n_mel, enc.data(), E);
    s->frames += E;
    return true;
}

// ---- the revision tier (nemotron_session_set_revision; PLAN.md item 22, L4; tests/nemotron_revise_measure.cpp measures it) ----
//
// A revision runs every REVISE_EVERY encoder frames of audio (2 s), and the last push runs the final one. It encodes the offline
// pass over the window (the audio from encoder frame f0 to its end), continues the committed decoder over the frames from the
// frontier, and moves the frontier to the last word start before the last chunk boundary of the coverage (a frame is final when
// its chunk is whole in the audio). The tokens from the frontier to the coverage are the tail: tentative until the next revision.
// The final revision commits everything.

constexpr int REVISE_EVERY = 25;          // encoder frames (2 s of audio) between revisions
constexpr long FRAME_SAMPLES = 160L * 8;  // the audio of one encoder frame (80 ms)
constexpr long FRAME_MEL = 8;             // the mel frames of one encoder frame

struct DecoderGuard {
    nemotron_decoder_t* d;
    ~DecoderGuard() { nemotron_decoder_free(d); }
};

// the window's first encoder frame: on the offline pass's chunk grid, at most the window's length before the coverage, and at or
// before the frontier (the committed decoder continues from there)
long window_first(const nemotron_asr_t* m, const nemotron_session* s, long cover, long cut) {
    const long chunk = nemotron_asr_default_lookahead(m) + 1;
    return std::min(std::max(0L, cover - s->window) / chunk * chunk, cut / chunk * chunk);
}

// the first sample a revision can need from now on (the window's first mel frame's window, and its preemphasis one sample before);
// the audio before it is dropped. A later revision's window starts no earlier than this one's.
long revision_keep(const nemotron_asr_t* m, const nemotron_session* s) {
    const long f0 = window_first(m, s, s->received / FRAME_SAMPLES, s->cut);
    return std::max(0L, f0 * FRAME_SAMPLES - N_FFT / 2 - 1);
}

// the offline pass over the window: the log-mel frames from mel frame 8 f0 to the audio's last whole hop (the frames nemotron_log_mel
// gives the whole audio), encoded in one pass into enc [frames][HIDDEN]. Returns the frames, or -1.
int window_encode(nemotron_asr_t* m, const nemotron_session* s, long f0, std::vector<float>& enc) {
    const long n_mel = s->received / HOP - FRAME_MEL * f0;
    if (n_mel < FRAME_MEL) {
        enc.clear();
        return 0;
    }
    std::vector<float> mel((size_t)n_mel * N_MELS);
    std::vector<std::complex<double>> buf(N_FFT);
    for (long f = 0; f < n_mel; ++f) {
        const long start = (FRAME_MEL * f0 + f) * HOP - N_FFT / 2;  // the centred frame's first sample
        window_log_mel(m, start, [&](long i) -> float {
            if (i < 0 || i >= s->received) return 0.f;
            return session_sample(s, i) - (i >= 1 ? m->preemph * session_sample(s, i - 1) : 0.f);
        }, buf, mel.data() + (size_t)f * N_MELS);
    }
    enc.resize((size_t)(n_mel / FRAME_MEL + 8) * HIDDEN);
    return nemotron_encode_offline(m, mel.data(), (int)n_mel, enc.data());
}

// One revision (see the block's comment). Returns false on a failure (nemotron_asr_last_error).
bool revise(nemotron_asr_t* m, nemotron_session* s, bool final_pass) {
    const long cover = s->received / FRAME_SAMPLES;
    const long chunk = nemotron_asr_default_lookahead(m) + 1;
    const long f0 = window_first(m, s, cover, s->cut);
    std::vector<float> enc;
    const int T = window_encode(m, s, f0, enc);
    if (T < 0) return false;
    const long end = f0 + T;

    // the committed decoder's copy: its state at the frontier, continued over the window's frames from there
    nemotron_decoder_t* clone = nemotron_decoder_clone(s->cdec);
    if (!clone) {
        set_error("nemotron session revision: no decoder");
        return false;
    }
    DecoderGuard d{clone};
    if (end > s->cut && nemotron_decode_frames(m, d.d, enc.data() + (size_t)(s->cut - f0) * HIDDEN, (int)(end - s->cut)) < 0) {
        return false;
    }
    std::vector<SessTok> cand;  // the revision's tokens from the frontier on
    const int count = nemotron_decoder_n_tokens(d.d);
    const int* ids = nemotron_decoder_tokens(d.d);
    const int* frs = nemotron_decoder_token_frames(d.d);
    for (int k = 0; k < count; ++k) {
        if (frs[k] >= s->cut) cand.push_back(SessTok{ids[k], frs[k]});
    }

    // The new frontier. The offline pass's chunked attention gives a frame its right context only to the end of its own chunk, so
    // the frontier is at most the last chunk boundary at or before the coverage (target), and before it, at the last word start (the
    // word starting there is the tail's). With no word start and no token before the target (silence), the frontier is the target.
    // When the frontier has stalled for a whole window, it is moved to the target, which bounds the window's cost.
    const long hi = final_pass ? std::numeric_limits<long>::max() : cover;
    long new_cut = std::numeric_limits<long>::max();
    if (!final_pass) {
        const long target = std::max((long)s->cut, cover / chunk * chunk);
        long last_start = -1;
        bool token_before = false;
        for (const SessTok& t : cand) {
            if (t.frame >= target) break;
            token_before = true;
            if (nemotron_token_starts_word(m, t.id) == 1) last_start = t.frame;
        }
        new_cut = s->cut;
        if (last_start >= 0) new_cut = last_start;
        else if (!token_before) new_cut = target;
        if (new_cut == s->cut && cover - s->cut > s->window) new_cut = target;
        if (new_cut > end) {
            set_error("nemotron session revision: the window ends before its frontier");
            return false;
        }
    }

    // the commit: the candidates before the frontier are final; the tail is the rest up to the coverage
    size_t committed_here = 0;
    for (const SessTok& t : cand) {
        if (t.frame < new_cut) {
            s->committed.push_back(t);
            committed_here += 1;
        }
    }
    s->tail.clear();
    for (const SessTok& t : cand) {
        if (t.frame >= new_cut && t.frame < hi) s->tail.push_back(t);
    }
    if (final_pass) {
        s->revised_final = true;
        return true;
    }
    if (new_cut > s->cut) {
        // the committed decoder moves to the frontier over the same frames: it emits the candidates' tokens before it
        const int emitted = nemotron_decode_frames(m, s->cdec, enc.data() + (size_t)(s->cut - f0) * HIDDEN, (int)(new_cut - s->cut));
        if (emitted < 0) return false;
        if ((size_t)emitted != committed_here) {
            set_error("nemotron session revision: the committed decoder and the window disagree");
            return false;
        }
    }
    s->cut = (int)new_cut;
    s->cover_prev = (int)cover;
    return true;
}

// After a push. With the tier off, the live tokens are committed as they are emitted. With it on, a revision each REVISE_EVERY frames
// of audio, and the final one once the audio has ended.
bool after_push(nemotron_asr_t* m, nemotron_session* s) {
    if (s->window <= 0) {
        for (size_t k = s->committed.size(); k < s->dec->tokens.size(); ++k) {
            s->committed.push_back(SessTok{s->dec->tokens[k], s->dec->token_frames[k]});
        }
        return true;
    }
    if (s->flushed) return s->revised_final || revise(m, s, true);
    if (s->received / FRAME_SAMPLES >= s->cover_prev + REVISE_EVERY) return revise(m, s, false);
    return true;
}

// a whitespace-separated piece's word: lower case, punctuation dropped but the apostrophe (tools/nemotron_check.py's); "" when none
std::string norm_word(const std::string& raw) {
    std::string w;
    for (char c : raw) {
        const char l = (char)std::tolower((unsigned char)c);
        if ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9') || l == '\'') w.push_back(l);
    }
    return w;
}

// the text of token ids, as nemotron_tokens_text writes it ("" for none)
std::string ids_text(const nemotron_asr_t* m, const std::vector<int>& ids) {
    if (ids.empty()) return std::string();
    std::vector<char> buf(256 * ids.size() + 256);
    const int n = nemotron_tokens_text(m, ids.data(), (int)ids.size(), buf.data(), buf.size());
    if (n < 0) return std::string();
    return std::string(buf.data(), (size_t)n);
}

// the words of a run of tokens: each word's tokens [b, e) (a word starts at a token that begins one) and its normalised text
struct WordSpan {
    size_t b, e;
    std::string norm;
};

std::vector<WordSpan> word_spans(const nemotron_asr_t* m, const std::vector<SessTok>& t) {
    std::vector<WordSpan> out;
    for (size_t i = 0; i < t.size(); ++i) {
        if (i == 0 || nemotron_token_starts_word(m, t[i].id) == 1) {
            if (!out.empty()) out.back().e = i;
            out.push_back(WordSpan{i, t.size(), std::string()});
        }
    }
    for (WordSpan& w : out) {
        std::vector<int> ids;
        for (size_t i = w.b; i < w.e; ++i) ids.push_back(t[i].id);
        w.norm = norm_word(ids_text(m, ids));
    }
    return out;
}

// The tentative tokens: the tail, then the live tokens since the last revision's coverage. A live word can repeat the tail's last
// words (the live decoder emits a word later than the revision does), so the live tokens start after the longest overlap of their
// words with the tail's last words (the words compared normalised; a word that normalises to nothing, punctuation, is not counted).
std::vector<SessTok> tentative_tokens(const nemotron_asr_t* m, const nemotron_session* s) {
    if (s->window <= 0 || s->revised_final) return std::vector<SessTok>();
    std::vector<SessTok> live;
    for (size_t k = 0; k < s->dec->tokens.size(); ++k) {
        if (s->dec->token_frames[k] >= s->cover_prev) live.push_back(SessTok{s->dec->tokens[k], s->dec->token_frames[k]});
    }
    const std::vector<WordSpan> tw = word_spans(m, s->tail), lw = word_spans(m, live);
    std::vector<size_t> tn, ln;  // the indices of the words that are not empty
    for (size_t i = 0; i < tw.size(); ++i) {
        if (!tw[i].norm.empty()) tn.push_back(i);
    }
    for (size_t i = 0; i < lw.size(); ++i) {
        if (!lw[i].norm.empty()) ln.push_back(i);
    }
    size_t cut = 0;  // the live tokens before it repeat the tail's last words
    for (size_t j = std::min(tn.size(), ln.size()); j > 0 && cut == 0; --j) {
        bool same = true;
        for (size_t k = 0; k < j && same; ++k) same = lw[ln[k]].norm == tw[tn[tn.size() - j + k]].norm;
        if (same) cut = lw[ln[j - 1]].e;
    }
    // A tail that ends inside a word (the revision's coverage cut it: "Calic") is completed by the live decoder's word ("Calico"): the
    // partial word is left out, and the live word stands for it.
    size_t keep = s->tail.size();
    if (cut == 0 && !tn.empty() && !ln.empty()) {
        const std::string& partial = tw[tn.back()].norm;
        const std::string& word = lw[ln[0]].norm;
        if (word.size() > partial.size() && word.compare(0, partial.size(), partial) == 0) keep = tw[tn.back()].b;
    }
    std::vector<SessTok> out(s->tail.begin(), s->tail.begin() + (long)keep);
    out.insert(out.end(), live.begin() + (long)cut, live.end());
    return out;
}

// the tentative text: the tentative tokens' text
std::string tentative_of(const nemotron_asr_t* m, const nemotron_session* s) {
    std::vector<int> ids;
    for (const SessTok& t : tentative_tokens(m, s)) ids.push_back(t.id);
    return ids_text(m, ids);
}

// Encodes every chunk whose audio is in (or, once the clip has ended, what is left of it).
bool advance(nemotron_asr_t* m, nemotron_session* s) {
    if (!s->first_done) {
        if (!s->flushed && s->received < s->first_samples) return true;
        if (s->received == 0) {
            set_error("nemotron_session_push: the clip is empty");
            return false;
        }
        const long leff = std::min(s->received, s->first_samples);  // a clip shorter than the first chunk is padded past its end
        if (!encode_chunk(m, s, -N_FFT / 2, (int)s->first_mel, leff, leff / HOP)) return false;
        s->first_done = true;
        s->next_mel = s->first_mel;
    }
    // the oracle always runs at least one later chunk, and stops after the first one whose audio reaches the clip's end
    if (s->flushed && s->later_any && s->last_end >= s->received) s->later_done = true;
    while (!s->later_done) {
        const long start = s->next_mel * HOP - N_FFT / 2;
        const long end = start + s->chunk_mel * HOP + 400;
        if (!s->flushed && end > s->received) break;
        if (!encode_chunk(m, s, start, (int)s->chunk_mel, NO_LIMIT, NO_LIMIT)) return false;
        s->later_any = true;
        s->last_end = end;
        s->next_mel += s->chunk_mel;
        if (s->flushed && end >= s->received) s->later_done = true;
        // the next chunk's first window needs the samples from one before its start (the preemphasis)
        long keep = s->next_mel * HOP - N_FFT / 2 - 1;
        if (s->window > 0) keep = std::min(keep, revision_keep(m, s));
        if (keep > s->x_base) {
            const size_t drop = std::min((size_t)(keep - s->x_base), s->x.size());
            s->x.erase(s->x.begin(), s->x.begin() + (long)drop);
            s->x_base += (long)drop;
        }
    }
    return true;
}

// The background push's thread (nemotron_session_begin): the push, its result kept for nemotron_session_take. The message is read
// here, on this thread (nemotron_asr_last_error is per thread). The model's push gate opens last, so a waiting close sees the end.
void run_push(nemotron_asr_t* m, nemotron_session* s, std::vector<float> pcm, int last) {
    const int r = nemotron_session_push(m, s, pcm.data(), pcm.size(), last);
    {
        std::lock_guard<std::mutex> lock(s->job_mu);
        s->job_frames = r;
        s->job_error = r < 0 ? nemotron_asr_last_error() : "";
        s->job_status = r < 0 ? -1 : 1;
    }
    std::lock_guard<std::mutex> lock(m->push_mu);
    m->push_busy = false;
    m->push_cv.notify_all();
}

}  // namespace

// the session's language (the successor's prompt): its decoder's, and the committed decoder's when the revision tier has one
int nemotron_session_set_prompt(nemotron_asr_t* m, nemotron_session_t* s, int id) {
    if (!m || !s) {
        set_error("nemotron_session_set_prompt: bad arguments");
        return -1;
    }
    if (nemotron_decoder_set_prompt(m, s->dec, id) != 0) return -1;
    return s->cdec ? nemotron_decoder_set_prompt(m, s->cdec, id) : 0;
}

nemotron_session_t* nemotron_session_new(nemotron_asr_t* m, int lookahead) {
    if (!m || !nemotron_asr_check_lookahead(m, lookahead)) {
        set_error("nemotron_session_new: the lookahead is not one the checkpoint supports (0, 1, 6 or 13)");
        return nullptr;
    }
    nemotron_stream_t* enc = nemotron_stream_new(m, lookahead);
    if (!enc) return nullptr;
    nemotron_decoder_t* dec = nemotron_decoder_new(m);
    if (!dec) {
        nemotron_stream_free(enc);
        return nullptr;
    }
    nemotron_session* s = new nemotron_session();
    s->enc = enc;
    s->dec = dec;
    s->first_mel = 1 + 8L * lookahead;
    s->first_samples = 160L * 8 * lookahead + 200;
    s->chunk_mel = 8L * (lookahead + 1);
    return s;
}

void nemotron_session_free(nemotron_session_t* s) {
    if (!s) return;
    if (s->job_th.joinable()) s->job_th.join();  // a push still running ends first (its result is dropped)
    nemotron_stream_free(s->enc);
    nemotron_decoder_free(s->dec);
    if (s->cdec) nemotron_decoder_free(s->cdec);
    delete s;
}

void nemotron_session_set_chunk_hook(nemotron_session_t* s, nemotron_chunk_hook hook, void* user) {
    if (!s) return;
    s->hook = hook;
    s->user = user;
}

int nemotron_session_push(nemotron_asr_t* m, nemotron_session_t* s, const float* pcm, size_t n, int last) {
    if (!m || !s || (!pcm && n > 0)) {
        set_error("nemotron_session_push: bad arguments");
        return -1;
    }
    if (s->flushed) {
        set_error("nemotron_session_push: the stream has ended");
        return -1;
    }
    s->x.insert(s->x.end(), pcm, pcm + n);
    s->received += (long)n;
    if (last) s->flushed = true;
    const int before = s->frames;
    if (!advance(m, s)) return -1;
    if (!after_push(m, s)) return -1;
    return s->frames - before;
}

int nemotron_session_begin(nemotron_asr_t* m, nemotron_session_t* s, const float* pcm, size_t n, int last) {
    if (!m || !s || (!pcm && n > 0)) {
        set_error("nemotron_session_begin: bad arguments");
        return -1;
    }
    // (held through the start: the thread's result cannot be set before the status is running)
    std::lock_guard<std::mutex> job(s->job_mu);
    if (s->job_status == 0) return 1;  // this session's push is running
    if (s->flushed) {
        set_error("nemotron_session_begin: the stream has ended");
        return -1;
    }
    {
        std::lock_guard<std::mutex> lock(m->push_mu);
        if (m->push_busy) return 1;  // another push runs on the model
        m->push_busy = true;
    }
    try {
        std::vector<float> copy(n);
        if (n) std::memcpy(copy.data(), pcm, n * sizeof(float));
        if (s->job_th.joinable()) s->job_th.join();  // a finished push's thread: its result is set, so it ends at once
        s->job_th = std::thread(run_push, m, s, std::move(copy), last != 0);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(m->push_mu);
        m->push_busy = false;
        m->push_cv.notify_all();
        set_error(std::string("nemotron_session_begin: ") + e.what());
        return -1;
    }
    s->job_status = 0;
    s->job_frames = 0;
    s->job_error.clear();
    return 0;
}

int nemotron_session_job(const nemotron_session_t* s) {
    if (!s) return 2;
    std::lock_guard<std::mutex> lock(s->job_mu);
    return s->job_status;
}

int nemotron_session_take(nemotron_session_t* s) {
    if (!s) {
        set_error("nemotron_session_take: bad arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lock(s->job_mu);
    if (s->job_status == 0 || s->job_status == 2) {
        set_error("nemotron_session_take: no finished push");
        return -1;
    }
    if (s->job_th.joinable()) s->job_th.join();  // (its result is set: the thread ends at once)
    const int status = s->job_status;
    s->job_status = 2;
    if (status < 0) {
        set_error(s->job_error);
        s->job_error.clear();
        return -1;
    }
    return s->job_frames;
}

int nemotron_session_poll(nemotron_session_t* s, int* tokens, int* frames, int cap) {
    if (!s || !tokens || !frames || cap < 0) {
        set_error("nemotron_session_poll: bad arguments");
        return -1;
    }
    int k = 0;
    while (s->polled < s->committed.size() && k < cap) {
        tokens[k] = s->committed[s->polled].id;
        frames[k] = s->committed[s->polled].frame;
        ++s->polled;
        ++k;
    }
    return k;
}

int nemotron_session_text(const nemotron_asr_t* m, const nemotron_session_t* s, char* text, size_t text_len) {
    if (!s) {
        set_error("nemotron_session_text: bad arguments");
        return -1;
    }
    std::vector<int> ids;
    for (const SessTok& t : s->committed) ids.push_back(t.id);
    return nemotron_tokens_text(m, ids.data(), (int)ids.size(), text, text_len);
}

int nemotron_session_frames(const nemotron_session_t* s) { return s ? s->frames : 0; }

int nemotron_session_set_revision(nemotron_asr_t* m, nemotron_session_t* s, int window) {
    if (!m || !s || window < 0) {
        set_error("nemotron_session_set_revision: bad arguments");
        return -1;
    }
    if (s->received > 0) {
        set_error("nemotron_session_set_revision: the tier is set before the first push");
        return -1;
    }
    if (window == 0) {
        s->window = 0;
        return 0;
    }
    if (window < nemotron_asr_default_lookahead(m) + 1) {
        set_error("nemotron_session_set_revision: the window is shorter than the offline pass's chunk");
        return -1;
    }
    if (!s->cdec) {
        s->cdec = nemotron_decoder_new(m);
        if (!s->cdec) return -1;
        if (s->dec) s->cdec->prompt = s->dec->prompt;  // the session's language
    }
    s->window = window;
    return 0;
}

int nemotron_session_tentative_text(const nemotron_asr_t* m, const nemotron_session_t* s, char* text, size_t text_len) {
    if (!m || !s || !text || text_len == 0) {
        set_error("nemotron_session_tentative_text: bad arguments");
        return -1;
    }
    const std::string out = tentative_of(m, s);
    if (out.size() + 1 > text_len) {
        set_error("nemotron_session_tentative_text: the buffer is too small");
        return -1;
    }
    std::memcpy(text, out.c_str(), out.size() + 1);
    return (int)out.size();
}

int nemotron_session_tentative_tokens(const nemotron_asr_t* m, const nemotron_session_t* s, int* ids, int* frames, int cap) {
    if (!m || !s || !ids || !frames || cap < 0) {
        set_error("nemotron_session_tentative_tokens: bad arguments");
        return -1;
    }
    const std::vector<SessTok> t = tentative_tokens(m, s);
    if ((int)t.size() > cap) {
        set_error("nemotron_session_tentative_tokens: the buffer is too small");
        return -1;
    }
    for (size_t i = 0; i < t.size(); ++i) {
        ids[i] = t[i].id;
        frames[i] = t[i].frame;
    }
    return (int)t.size();
}

int nemotron_session_ended(const nemotron_session_t* s) { return s && s->flushed && s->later_done ? 1 : 0; }
