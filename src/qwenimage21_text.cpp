/* Qwen-Image 2.1's text encoder on the device: see qwenimage21_text.h. The embedding rows are dequantised and rotated on the host (a
 * lookup of the text tokens' rows; the image pads take the vision tower's tokens); everything else is on the device: the ConvRot
 * linears (in pieces of rows: short launches), the RMS norms (BF16 weights), rotate-half RoPE (M-RoPE's angles with an image), causal
 * grouped-query attention (sddev::alp_attention: one score per key in shared memory, T <= 8192 here; the rows in launches), SwiGLU.
 * The deepstack features are added at the pads on the host (the residual stream is in mapped memory; a few rows once). */
#include "qwenimage21_text.h"

#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace qwenimage21 {

namespace {

const int HID = 4096, HEADS = 32, KV = 8, HD = 128, MLP = 12288, LAYERS = 36, VOCAB = 151936;
const float EPS = 1e-6f;
const double THETA = 5000000.0;

class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t count, bool zero = false) : n_(count) { p_ = static_cast<float*>(sddev::alloc(sizeof(float) * count, zero)); }
    DevBuf(DevBuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (p_) sddev::release(p_, sizeof(float) * n_);
            p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0;
        }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p_) sddev::release(p_, sizeof(float) * n_); }
    float* get() const { return p_; }

private:
    float* p_ = nullptr;
    size_t n_ = 0;
};

struct QLin {
    const int8_t* W = nullptr;
    const float* s = nullptr;
    int in = 0, out = 0;
};

bool load_q(const zimage::SafeTensors& st, const std::string& base, int in, int out, QLin& L) {
    std::vector<size_t> sw, ss;
    if (!st.i8_in_place(base + ".weight", L.W, sw) || sw != std::vector<size_t>{(size_t)out, (size_t)in} ||
        !st.f32_in_place(base + ".weight_scale", L.s, ss) || ss.size() != 2 || ss[0] != (size_t)out) {
        fprintf(stderr, "qwenimage21 text: %s (int8 %dx%d) missing or of the wrong shape\n", base.c_str(), out, in);
        return false;
    }
    L.in = in;
    L.out = out;
    return true;
}

bool bf(const zimage::SafeTensors& st, const std::string& name, size_t count, const uint16_t*& p) {
    std::vector<size_t> s;
    size_t n = 1;
    if (!st.bf16_in_place(name, p, s)) {
        fprintf(stderr, "qwenimage21 text: %s missing or not BF16\n", name.c_str());
        return false;
    }
    for (size_t d : s) n *= d;
    if (n != count) {
        fprintf(stderr, "qwenimage21 text: %s has %zu elements, want %zu\n", name.c_str(), n, count);
        return false;
    }
    return true;
}

/* y [T][out] = the ConvRot linear of x, the rows in pieces of about 40 ms of the int8 kernel's work (AGENTS.md: short launches; xr
 * the rotated input's scratch, [rows][in]) */
void lin(const QLin& L, const float* x, int T, const float* H, float* xr, float* y) {
    const int most = std::max(64, (int)(4e10 / ((double)L.out * L.in)) / 64 * 64);
    const int pieces = (T + most - 1) / most, rows = (T + pieces - 1) / pieces;
    for (int r0 = 0; r0 < T; r0 += rows) {
        const int n = std::min(rows, T - r0);
        sddev::linear_convrot(x + (size_t)r0 * L.in, n, L.W, L.s, H, L.in, L.out, xr, y + (size_t)r0 * L.out);
    }
}

const int kImagePad = 151655;

/* causal attention with the grouped key/value heads (sddev::alp_attention: a block per query row and head, the scores in shared
 * memory), the query rows in launches of about 512K query-key pairs (about 15 ms at 32 heads; AGENTS.md: short launches) */
void causal(const float* q, const float* k, const float* v, int T, float* att) {
    for (int r0 = 0; r0 < T;) {
        int n = 0;
        for (long pairs = 0; r0 + n < T && (n == 0 || pairs + r0 + n + 1 <= (512L << 10)); ++n) pairs += r0 + n + 1;
        sddev::alp_attention(q + (size_t)r0 * HEADS * HD, n, k, v, r0 + n, r0, true, HEADS, KV, att + (size_t)r0 * HEADS * HD);
        r0 += n;
    }
}

}  // namespace

struct Text21Encode::State {
    explicit State(const zimage::SafeTensors& s) : st(s) {}
    const zimage::SafeTensors& st;
    int T = 0, n_img = 0, at = 0;
    bool finished = false;
    std::vector<int> pads;  /* the image pads' rows, in order */
    const float* ds = nullptr;
    DevBuf H, X, cs, sn, xr, h, q, k, v, att, o, g, u, d;
};

Text21Encode::Text21Encode() = default;
Text21Encode::~Text21Encode() = default;
int Text21Encode::layers() { return LAYERS; }
int Text21Encode::done() const { return s_->at; }
int Text21Encode::tokens() const { return s_->T; }

std::unique_ptr<Text21Encode> Text21Encode::begin(const zimage::SafeTensors& st, const int* ids, int T, const int* pos,
                                                  const float* img, const float* ds, int n_img) {
    if (!sddev::enabled()) { fprintf(stderr, "qwenimage21 text: no device\n"); return nullptr; }
    if (!ids || T < 1 || T > 8192) { fprintf(stderr, "qwenimage21 text: %d tokens (1 to 8192)\n", T); return nullptr; }
    std::unique_ptr<Text21Encode> e(new Text21Encode());
    e->s_.reset(new State(st));
    State& s = *e->s_;
    s.T = T;
    s.ds = ds;
    s.n_img = img ? n_img : 0;
    if (img)
        for (int t = 0; t < T; ++t)
            if (ids[t] == kImagePad) s.pads.push_back(t);
    if ((int)s.pads.size() != s.n_img) {
        fprintf(stderr, "qwenimage21 text: %zu image pads for %d image tokens\n", s.pads.size(), s.n_img);
        return nullptr;
    }

    /* the Hadamard of 256 (the same as the DiT's ConvRot layers) */
    static const double H4[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};
    std::vector<double> Hd = {1.0};
    int n = 1;
    while (n < 256) {
        std::vector<double> K((size_t)n * 4 * n * 4);
        for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
            K[(size_t)(a * 4 + i) * (n * 4) + (b * 4 + j)] = Hd[(size_t)a * n + b] * H4[i][j];
        Hd.swap(K);
        n *= 4;
    }
    std::vector<float> Hf(256 * 256);
    for (size_t i = 0; i < Hf.size(); ++i) Hf[i] = (float)(Hd[i] / 16.0);
    s.H = DevBuf((size_t)256 * 256);
    std::memcpy(s.H.get(), Hf.data(), Hf.size() * 4);

    /* the embedding rows: W[r] = (q[r] s[r]) H (the rotation along the hidden dimension), gathered for the T tokens on the host */
    const int8_t* Eq = nullptr;
    const float* Es = nullptr;
    std::vector<size_t> se, ses;
    if (!st.i8_in_place("model.embed_tokens.weight", Eq, se) || se != std::vector<size_t>{(size_t)VOCAB, (size_t)HID} ||
        !st.f32_in_place("model.embed_tokens.weight_scale", Es, ses)) {
        fprintf(stderr, "qwenimage21 text: the embedding table missing\n");
        return nullptr;
    }
    s.X = DevBuf((size_t)T * HID);
    {
        std::vector<float> rows((size_t)T * HID);
        for (size_t k = 0; k < s.pads.size(); ++k)
            std::memcpy(rows.data() + (size_t)s.pads[k] * HID, img + k * HID, sizeof(float) * HID);
        for (int t = 0; t < T; ++t) {
            if (ids[t] < 0 || ids[t] >= VOCAB) {
                fprintf(stderr, "qwenimage21 text: token %d out of range\n", ids[t]);
                return nullptr;
            }
            if (img && ids[t] == kImagePad) continue;
            const int8_t* q = Eq + (size_t)ids[t] * HID;
            const float sc = Es[ids[t]];
            for (int b = 0; b < HID / 256; ++b)
                for (int c = 0; c < 256; ++c) {
                    double acc = 0;
                    for (int j = 0; j < 256; ++j) acc += (double)q[b * 256 + j] * sc * Hd[(size_t)j * 256 + c] / 16.0;  /* the normalised H */
                    rows[(size_t)t * HID + b * 256 + c] = (float)acc;
                }
        }
        std::memcpy(s.X.get(), rows.data(), rows.size() * 4);
    }

    /* RoPE: rotate-half at theta 5e6, the cos and sin per position [T][64]; with M-RoPE positions, frequency i takes the height
     * (i % 3 == 1) or the width (i % 3 == 2) position below 60, else the temporal one (apply_interleaved_mrope, [24, 20, 20]) */
    s.cs = DevBuf((size_t)T * 64);
    s.sn = DevBuf((size_t)T * 64);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 64; ++i) {
            const double f = std::pow(THETA, -2.0 * i / HD);
            const int axis = i < 60 && i % 3 ? i % 3 : 0;
            const double p = pos ? (double)pos[(size_t)axis * T + t] : (double)t;
            s.cs.get()[t * 64 + i] = (float)std::cos(p * f);
            s.sn.get()[t * 64 + i] = (float)std::sin(p * f);
        }

    s.xr = DevBuf((size_t)T * MLP);
    s.h = DevBuf((size_t)T * HID);
    s.q = DevBuf((size_t)T * HID);
    s.k = DevBuf((size_t)T * KV * HD);
    s.v = DevBuf((size_t)T * KV * HD);
    s.att = DevBuf((size_t)T * HID);
    s.o = DevBuf((size_t)T * HID);
    s.g = DevBuf((size_t)T * MLP);
    s.u = DevBuf((size_t)T * MLP);
    s.d = DevBuf((size_t)T * HID);
    return e;
}

bool Text21Encode::run(int n) {
    State& s = *s_;
    const int T = s.T;
    for (; n > 0 && s.at < LAYERS; --n, ++s.at) {
        const int l = s.at;
        const std::string p = "model.layers." + std::to_string(l) + ".";
        QLin wq, wk, wv, wo, wg, wu, wd;
        const uint16_t *ln1 = nullptr, *ln2 = nullptr, *qn = nullptr, *kn = nullptr;
        if (!bf(s.st, p + "input_layernorm.weight", HID, ln1) || !bf(s.st, p + "post_attention_layernorm.weight", HID, ln2) ||
            !bf(s.st, p + "self_attn.q_norm.weight", HD, qn) || !bf(s.st, p + "self_attn.k_norm.weight", HD, kn) ||
            !load_q(s.st, p + "self_attn.q_proj", HID, HEADS * HD, wq) || !load_q(s.st, p + "self_attn.k_proj", HID, KV * HD, wk) ||
            !load_q(s.st, p + "self_attn.v_proj", HID, KV * HD, wv) || !load_q(s.st, p + "self_attn.o_proj", HEADS * HD, HID, wo) ||
            !load_q(s.st, p + "mlp.gate_proj", HID, MLP, wg) || !load_q(s.st, p + "mlp.up_proj", HID, MLP, wu) ||
            !load_q(s.st, p + "mlp.down_proj", MLP, HID, wd))
            return false;
        /* attention */
        sddev::rms_norm(s.X.get(), T, HID, ln1, EPS, s.h.get());
        lin(wq, s.h.get(), T, s.H.get(), s.xr.get(), s.q.get());
        lin(wk, s.h.get(), T, s.H.get(), s.xr.get(), s.k.get());
        lin(wv, s.h.get(), T, s.H.get(), s.xr.get(), s.v.get());
        sddev::rms_norm(s.q.get(), T * HEADS, HD, qn, EPS, s.q.get());
        sddev::rms_norm(s.k.get(), T * KV, HD, kn, EPS, s.k.get());
        sddev::rope_half(s.q.get(), T, HEADS, s.cs.get(), s.sn.get());
        sddev::rope_half(s.k.get(), T, KV, s.cs.get(), s.sn.get());
        causal(s.q.get(), s.k.get(), s.v.get(), T, s.att.get());
        lin(wo, s.att.get(), T, s.H.get(), s.xr.get(), s.o.get());
        sddev::add(s.X.get(), s.o.get(), (size_t)T * HID);
        /* SwiGLU */
        sddev::rms_norm(s.X.get(), T, HID, ln2, EPS, s.h.get());
        lin(wg, s.h.get(), T, s.H.get(), s.xr.get(), s.g.get());
        lin(wu, s.h.get(), T, s.H.get(), s.xr.get(), s.u.get());
        sddev::swiglu(s.g.get(), s.u.get(), s.g.get(), (size_t)T * MLP);
        lin(wd, s.g.get(), T, s.H.get(), s.xr.get(), s.d.get());
        sddev::add(s.X.get(), s.d.get(), (size_t)T * HID);
        /* the deepstack features at the pads after the first layers (_deepstack_process) */
        if (s.ds && l < 3)
            for (size_t i = 0; i < s.pads.size(); ++i) {
                float* x = s.X.get() + (size_t)s.pads[i] * HID;
                const float* a = s.ds + ((size_t)l * s.n_img + i) * HID;
                for (int c = 0; c < HID; ++c) x[c] += a[c];
            }
    }
    return true;
}

bool Text21Encode::finish(float* out) {
    State& s = *s_;
    if (!out || s.finished || s.at < LAYERS) return false;
    s.finished = true;
    std::memcpy(out, s.X.get(), sizeof(float) * (size_t)s.T * HID);
    s.X = DevBuf();
    s.xr = DevBuf();
    s.g = DevBuf();
    s.u = DevBuf();
    return true;
}

bool dev_text21_encode(const zimage::SafeTensors& st, const int* ids, int T, float* out) {
    std::unique_ptr<Text21Encode> e = Text21Encode::begin(st, ids, T);
    return e && e->run(Text21Encode::layers()) && e->finish(out);
}

bool dev_text21_encode_vl(const zimage::SafeTensors& st, const int* ids, int T, const int* pos, const float* img, const float* ds,
                          int n_img, float* out) {
    if (!pos || !img || n_img < 1) { fprintf(stderr, "qwenimage21 text: the image input is incomplete\n"); return false; }
    std::unique_ptr<Text21Encode> e = Text21Encode::begin(st, ids, T, pos, img, ds, n_img);
    return e && e->run(Text21Encode::layers()) && e->finish(out);
}

}  // namespace qwenimage21
