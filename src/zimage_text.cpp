/* Z-Image's and FLUX.2 klein's text encoder on the device: see zimage_text.h. The formulas are the Qwen3 decoder layer's (RMS norms with
 * eps 1e-6, per-head QK norms, rotate-half RoPE at theta 1e6, grouped-query causal attention, SwiGLU). The sizes are the file's (read
 * from its tensors): Qwen3-4B has width 2560 and MLP 9728, Qwen3-8B width 4096 and MLP 12288, both 36 layers, 32 query and 8 KV heads of
 * 128. The eps and the theta are the two configs' own. */
#include "zimage_text.h"

#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace zimage {

namespace {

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

const float EPS = 1e-6f;
const int VOCAB = 151936;

/* the Qwen3 sizes of the file: width, query heads, KV heads, head width, MLP width, decoder layers */
struct Dims {
    int D = 0, HEADS = 0, KV = 0, HEAD = 0, MLP = 0, LAYERS = 0;
};

/* read from the HF tensors' names and shapes; false if the file is not a Qwen3 this encoder runs (the head width 128 is the kernels') */
bool dims_of(const SafeTensors& st, Dims& d) {
    std::vector<size_t> s;
    const uint16_t* p = nullptr;
    if (!st.bf16_in_place("model.embed_tokens.weight", p, s) || s.size() != 2 || s[0] != (size_t)VOCAB) return false;
    d.D = (int)s[1];
    d.LAYERS = 0;
    while (st.has("model.layers." + std::to_string(d.LAYERS) + ".input_layernorm.weight")) ++d.LAYERS;
    const std::string l0 = "model.layers.0.";
    if (d.LAYERS < 1 || !st.bf16_in_place(l0 + "self_attn.q_norm.weight", p, s) || s.size() != 1) return false;
    d.HEAD = (int)s[0];
    if (!st.bf16_in_place(l0 + "self_attn.q_proj.weight", p, s) || s.size() != 2 || s[1] != (size_t)d.D || s[0] % (size_t)d.HEAD)
        return false;
    d.HEADS = (int)(s[0] / (size_t)d.HEAD);
    if (!st.bf16_in_place(l0 + "self_attn.k_proj.weight", p, s) || s.size() != 2 || s[1] != (size_t)d.D || s[0] % (size_t)d.HEAD)
        return false;
    d.KV = (int)(s[0] / (size_t)d.HEAD);
    if (!st.bf16_in_place(l0 + "mlp.gate_proj.weight", p, s) || s.size() != 2 || s[1] != (size_t)d.D) return false;
    d.MLP = (int)s[0];
    return d.HEAD == 128 && d.HEADS > 0 && d.KV > 0 && d.HEADS % d.KV == 0 && d.MLP > 0;
}

bool bf16(const SafeTensors& st, const std::string& name, std::vector<size_t> shape, const uint16_t*& p) {
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, p, s) || s != shape) {
        fprintf(stderr, "zimage text: %s missing or of the wrong shape\n", name.c_str());
        return false;
    }
    return true;
}

/* y = x W^T (no bias), x [T][in] */
void lin(const float* x, int T, const uint16_t* W, int in, int out, const float* zeros, float* y) {
    sddev::linear_bf16(x, T, W, in, out, zeros, y);
}

}  // namespace

/* The forward pass over the first n_layers layers. out (may be null): the stream after the last one, [T][D]. stack (with nt
 * taps, may be null): stack[t][j] is the stream after the layer count taps[j] (1 to n_layers) */
static bool encode_layers(const SafeTensors& st, const Dims& d, const int* ids, int T, int n_layers, const int* taps, int nt,
                          float* out, float* stack) {
    if (n_layers < 1 || n_layers > d.LAYERS || (nt > 0 && !taps)) return false;
    for (int j = 0; j < nt; ++j)
        if (taps[j] < 1 || taps[j] > n_layers) return false;
    if (!sddev::enabled()) { fprintf(stderr, "zimage text: no device\n"); return false; }
    if (T < 1 || T > 1024) { fprintf(stderr, "zimage text: %d tokens (1 to 1024)\n", T); return false; }
    const int D = d.D, HEADS = d.HEADS, KV_HEADS = d.KV, HEAD = d.HEAD, MLP = d.MLP;
    const uint16_t* emb = nullptr;
    if (!bf16(st, "model.embed_tokens.weight", {(size_t)VOCAB, (size_t)D}, emb)) return false;
    /* the embedding rows (read in place from the mapping: the rows are the activations' input) */
    DevBuf X((size_t)T * D);
    for (int t = 0; t < T; ++t) {
        if (ids[t] < 0 || ids[t] >= VOCAB) { fprintf(stderr, "zimage text: token %d out of range\n", ids[t]); return false; }
        const uint16_t* row = emb + (size_t)ids[t] * D;
        for (int c = 0; c < D; ++c) {
            const uint32_t bits = (uint32_t)row[c] << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            X.get()[(size_t)t * D + c] = f;
        }
    }
    /* RoPE: angle = position * theta^(-2i/128), i in 0..63 (rotate-half pairs) */
    DevBuf cs((size_t)T * 64), sn((size_t)T * 64);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 64; ++i) {
            const double f = std::pow(1e6, -2.0 * i / 128.0);
            cs.get()[t * 64 + i] = (float)std::cos(t * f);
            sn.get()[t * 64 + i] = (float)std::sin(t * f);
        }
    /* the zero bias of every linear: as wide as the widest output */
    DevBuf zeros((size_t)std::max({MLP, D, HEADS * HEAD}), true);
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const uint16_t *wln = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wqn = nullptr, *wkn = nullptr, *wo = nullptr,
                       *wpln = nullptr, *wg = nullptr, *wu = nullptr, *wd = nullptr;
        if (!bf16(st, p + "input_layernorm.weight", {(size_t)D}, wln) ||
            !bf16(st, p + "self_attn.q_proj.weight", {(size_t)HEADS * HEAD, (size_t)D}, wq) ||
            !bf16(st, p + "self_attn.k_proj.weight", {(size_t)KV_HEADS * HEAD, (size_t)D}, wk) ||
            !bf16(st, p + "self_attn.v_proj.weight", {(size_t)KV_HEADS * HEAD, (size_t)D}, wv) ||
            !bf16(st, p + "self_attn.q_norm.weight", {(size_t)HEAD}, wqn) || !bf16(st, p + "self_attn.k_norm.weight", {(size_t)HEAD}, wkn) ||
            !bf16(st, p + "self_attn.o_proj.weight", {(size_t)D, (size_t)HEADS * HEAD}, wo) ||
            !bf16(st, p + "post_attention_layernorm.weight", {(size_t)D}, wpln) ||
            !bf16(st, p + "mlp.gate_proj.weight", {(size_t)MLP, (size_t)D}, wg) ||
            !bf16(st, p + "mlp.up_proj.weight", {(size_t)MLP, (size_t)D}, wu) ||
            !bf16(st, p + "mlp.down_proj.weight", {(size_t)D, (size_t)MLP}, wd))
            return false;
        /* attention */
        DevBuf h((size_t)T * D);
        sddev::rms_norm(X.get(), T, D, wln, EPS, h.get());
        DevBuf q((size_t)T * HEADS * HEAD), k((size_t)T * KV_HEADS * HEAD), v((size_t)T * KV_HEADS * HEAD);
        lin(h.get(), T, wq, D, HEADS * HEAD, zeros.get(), q.get());
        lin(h.get(), T, wk, D, KV_HEADS * HEAD, zeros.get(), k.get());
        lin(h.get(), T, wv, D, KV_HEADS * HEAD, zeros.get(), v.get());
        sddev::rms_norm(q.get(), T * HEADS, HEAD, wqn, EPS, q.get());
        sddev::rms_norm(k.get(), T * KV_HEADS, HEAD, wkn, EPS, k.get());
        sddev::rope_half(q.get(), T, HEADS, cs.get(), sn.get());
        sddev::rope_half(k.get(), T, KV_HEADS, cs.get(), sn.get());
        DevBuf att((size_t)T * HEADS * HEAD);
        sddev::causal_attn(q.get(), k.get(), v.get(), T, HEADS, KV_HEADS, att.get());
        DevBuf o((size_t)T * D);
        lin(att.get(), T, wo, HEADS * HEAD, D, zeros.get(), o.get());
        sddev::add(X.get(), o.get(), (size_t)T * D);
        /* SwiGLU MLP */
        DevBuf h2((size_t)T * D);
        sddev::rms_norm(X.get(), T, D, wpln, EPS, h2.get());
        DevBuf g((size_t)T * MLP), u((size_t)T * MLP);
        lin(h2.get(), T, wg, D, MLP, zeros.get(), g.get());
        lin(h2.get(), T, wu, D, MLP, zeros.get(), u.get());
        sddev::swiglu(g.get(), u.get(), g.get(), (size_t)T * MLP);
        DevBuf dn((size_t)T * D);
        lin(g.get(), T, wd, MLP, D, zeros.get(), dn.get());
        sddev::add(X.get(), dn.get(), (size_t)T * D);
        for (int j = 0; j < nt && stack; ++j)  // the taps: the stream after this many layers
            if (taps[j] == l + 1)
                for (int t = 0; t < T; ++t)
                    std::memcpy(stack + ((size_t)t * nt + j) * D, X.get() + (size_t)t * D, sizeof(float) * D);
    }
    if (out) std::memcpy(out, X.get(), sizeof(float) * (size_t)T * D);
    return true;
}

bool dev_text_encode(const SafeTensors& st, const int* ids, int T, float* out) {
    Dims d;
    if (!dims_of(st, d)) { fprintf(stderr, "zimage text: the file is not a Qwen3 (HF names)\n"); return false; }
    /* the pipeline's hidden_states[-2]: the stream after all but the last layer */
    return encode_layers(st, d, ids, T, d.LAYERS - 1, nullptr, 0, out, nullptr);
}

bool dev_text_encode_stack(const SafeTensors& st, const int* ids, int T, const int* layers, int nl, float* out) {
    if (!layers || nl < 1 || !out) return false;
    Dims d;
    if (!dims_of(st, d)) { fprintf(stderr, "zimage text: the file is not a Qwen3 (HF names)\n"); return false; }
    int top = 0;
    for (int j = 0; j < nl; ++j) top = layers[j] > top ? layers[j] : top;
    return encode_layers(st, d, ids, T, top, layers, nl, nullptr, out);
}

}  // namespace zimage
