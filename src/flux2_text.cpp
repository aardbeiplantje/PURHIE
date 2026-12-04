/* FLUX.2 dev's text encoder on the device (see flux2_text.h). The formulas are the Mistral decoder layer's: RMS norms with eps 1e-5,
 * rotate-half RoPE at theta 1e9 over the positions 0..T-1, grouped-query causal attention, SwiGLU. The prompt is right-padded: the real
 * rows attend the real keys causally (sddev::causal_attn), the pad rows attend all the real keys (sddev::alp_attention, non-causal over
 * the first n_real rows), which is the pipeline's mask (no row is fully masked). */
#include "flux2_text.h"

#include "sd_device.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace flux2 {

namespace {

constexpr int D = 5120, HEADS = 32, KVH = 8, HEAD = 128, MLP = 32768, LAYERS = 30, VOCAB = 131072;
constexpr float EPS = 1e-5f;
constexpr double THETA = 1e9;

class DevBuf {
public:
    explicit DevBuf(size_t count, bool zero = false) : n_(count) { p_ = static_cast<float*>(sddev::alloc(sizeof(float) * count, zero)); }
    DevBuf(DevBuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { reset(); }
    float* get() const { return p_; }

private:
    void reset() { if (p_) sddev::release(p_, sizeof(float) * n_); p_ = nullptr; n_ = 0; }
    float* p_ = nullptr;
    size_t n_ = 0;
};

bool bf16(const zimage::SafeTensors& st, const std::string& name, std::vector<size_t> shape, const uint16_t*& p) {
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, p, s) || s != shape) {
        fprintf(stderr, "flux2 text: %s missing or of the wrong shape\n", name.c_str());
        return false;
    }
    return true;
}

std::vector<std::string> layer_names(int l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    return {p + "input_layernorm.weight", p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight",
            p + "self_attn.o_proj.weight", p + "post_attention_layernorm.weight", p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight",
            p + "mlp.down_proj.weight"};
}

/* the registration of one layer's tensors at a time: open() releases the previous window (the device idle first) and registers the
 * next; the destructor releases the last */
class Window {
public:
    /* on: false when the whole file is registered already (open then registers nothing) */
    Window(const zimage::SafeTensors& st, bool on) : st_(st), on_(on) {}
    ~Window() {
        if (on_) release();
    }
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    bool open(const std::vector<std::string>& names) {
        if (!on_) return true;
        release();
        return st_.register_tensors(names);
    }

private:
    void release() {
        sddev::wait_device();
        st_.release_registered();
    }
    const zimage::SafeTensors& st_;
    bool on_;
};

}  // namespace

bool dev_mistral_stack(const zimage::SafeTensors& st, const int* ids, int T, int n_real, float* out, bool windowed) {
    if (!ids || !out || T < 1 || T > 1024 || n_real < 1 || n_real > T) {
        fprintf(stderr, "flux2 text: %d tokens, %d real (1 to 1024 tokens, the real ones first)\n", T, n_real);
        return false;
    }
    if (!sddev::enabled()) {
        fprintf(stderr, "flux2 text: no device\n");
        return false;
    }
    if (!windowed && !st.device_registered()) {
        fprintf(stderr, "flux2 text: the file is not registered (windowed false)\n");
        return false;
    }
    if (!st.has("model.layers." + std::to_string(LAYERS - 1) + ".mlp.gate_proj.weight") ||
        st.has("model.layers." + std::to_string(LAYERS) + ".mlp.gate_proj.weight")) {
        fprintf(stderr, "flux2 text: the file does not hold %d text layers\n", LAYERS);
        return false;
    }
    const uint16_t* emb = nullptr;
    if (!bf16(st, "model.embed_tokens.weight", {(size_t)VOCAB, (size_t)D}, emb)) return false;

    /* the embedding rows, read from the mapping on the host (the rows are the activations' input) */
    DevBuf X((size_t)T * D);
    for (int t = 0; t < T; ++t) {
        if (ids[t] < 0 || ids[t] >= VOCAB) {
            fprintf(stderr, "flux2 text: token %d out of range\n", ids[t]);
            return false;
        }
        const uint16_t* row = emb + (size_t)ids[t] * D;
        float* dst = X.get() + (size_t)t * D;
        for (int c = 0; c < D; ++c) {
            const uint32_t bits = (uint32_t)row[c] << 16;
            std::memcpy(&dst[c], &bits, 4);
        }
    }
    /* RoPE: angle = position * theta^(-2i/128), i in 0..63 (rotate-half pairs); the positions are the rows' (0..T-1, as the pipeline's
     * position ids of the padded prompt) */
    DevBuf cs((size_t)T * 64), sn((size_t)T * 64);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 64; ++i) {
            const double f = std::pow(THETA, -2.0 * i / HEAD);
            cs.get()[(size_t)t * 64 + i] = (float)std::cos(t * f);
            sn.get()[(size_t)t * 64 + i] = (float)std::sin(t * f);
        }
    DevBuf zeros((size_t)MLP, true);
    DevBuf h((size_t)T * D), q((size_t)T * HEADS * HEAD), k((size_t)T * KVH * HEAD), v((size_t)T * KVH * HEAD);
    DevBuf att((size_t)T * HEADS * HEAD), o((size_t)T * D), h2((size_t)T * D), g((size_t)T * MLP), u((size_t)T * MLP), dn((size_t)T * D);

    Window window(st, windowed);
    for (int l = 0; l < LAYERS; ++l) {
        if (!window.open(layer_names(l))) {
            fprintf(stderr, "flux2 text: layer %d does not register\n", l);
            return false;
        }
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const uint16_t *wln = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *wpln = nullptr, *wg = nullptr,
                       *wu = nullptr, *wd = nullptr;
        if (!bf16(st, p + "input_layernorm.weight", {D}, wln) ||
            !bf16(st, p + "self_attn.q_proj.weight", {HEADS * HEAD, D}, wq) ||
            !bf16(st, p + "self_attn.k_proj.weight", {KVH * HEAD, D}, wk) ||
            !bf16(st, p + "self_attn.v_proj.weight", {KVH * HEAD, D}, wv) ||
            !bf16(st, p + "self_attn.o_proj.weight", {D, HEADS * HEAD}, wo) ||
            !bf16(st, p + "post_attention_layernorm.weight", {D}, wpln) ||
            !bf16(st, p + "mlp.gate_proj.weight", {MLP, D}, wg) || !bf16(st, p + "mlp.up_proj.weight", {MLP, D}, wu) ||
            !bf16(st, p + "mlp.down_proj.weight", {D, MLP}, wd))
            return false;
        /* attention: the real rows causally over the real keys, the pad rows over the real keys */
        sddev::rms_norm(X.get(), T, D, wln, EPS, h.get());
        sddev::linear_bf16(h.get(), T, wq, D, HEADS * HEAD, zeros.get(), q.get());
        sddev::linear_bf16(h.get(), T, wk, D, KVH * HEAD, zeros.get(), k.get());
        sddev::linear_bf16(h.get(), T, wv, D, KVH * HEAD, zeros.get(), v.get());
        sddev::rope_half(q.get(), T, HEADS, cs.get(), sn.get());
        sddev::rope_half(k.get(), T, KVH, cs.get(), sn.get());
        sddev::causal_attn(q.get(), k.get(), v.get(), n_real, HEADS, KVH, att.get());
        if (T > n_real)
            sddev::alp_attention(q.get() + (size_t)n_real * HEADS * HEAD, T - n_real, k.get(), v.get(), n_real, 0, false, HEADS, KVH,
                                 att.get() + (size_t)n_real * HEADS * HEAD);
        sddev::linear_bf16(att.get(), T, wo, HEADS * HEAD, D, zeros.get(), o.get());
        sddev::add(X.get(), o.get(), (size_t)T * D);
        /* SwiGLU */
        sddev::rms_norm(X.get(), T, D, wpln, EPS, h2.get());
        sddev::linear_bf16(h2.get(), T, wg, D, MLP, zeros.get(), g.get());
        sddev::linear_bf16(h2.get(), T, wu, D, MLP, zeros.get(), u.get());
        sddev::swiglu(g.get(), u.get(), g.get(), (size_t)T * MLP);
        sddev::linear_bf16(g.get(), T, wd, MLP, D, zeros.get(), dn.get());
        sddev::add(X.get(), dn.get(), (size_t)T * D);
        /* the taps: the stream after layer 10 and after layer 20 (before any norm) */
        if (l + 1 == 10 || l + 1 == 20) {
            const int j = (l + 1) / 10 - 1;
            for (int t = 0; t < T; ++t) std::memcpy(out + ((size_t)t * 3 + j) * D, X.get() + (size_t)t * D, sizeof(float) * D);
        }
    }
    /* the tap after layer 30 is the final RMSNorm's output */
    const uint16_t* wn = nullptr;
    if (!bf16(st, "model.norm.weight", {D}, wn)) return false;
    if (!window.open({"model.norm.weight"})) {
        fprintf(stderr, "flux2 text: the final norm does not register\n");
        return false;
    }
    DevBuf N((size_t)T * D);
    sddev::rms_norm(X.get(), T, D, wn, EPS, N.get());
    for (int t = 0; t < T; ++t) std::memcpy(out + ((size_t)t * 3 + 2) * D, N.get() + (size_t)t * D, sizeof(float) * D);
    return true;
}

}  // namespace flux2
