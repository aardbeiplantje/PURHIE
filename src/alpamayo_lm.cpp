/* Alpamayo 2 Super's backbone layers on the device: see alpamayo_lm.h. The same layer as the expert's (alpamayo_expert.cpp) with the
 * backbone's widths and a causal attention over the prompt (sddev::causal_attn). */
#include "alpamayo_lm.h"

#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace alpamayo {

void mrope_positions(const std::vector<int>& types, const std::vector<std::array<int, 3>>& grids, int merge, std::vector<int> pos[3],
                     int& delta) {
    for (int k = 0; k < 3; ++k) pos[k].assign(types.size(), 0);
    int cur = 0, img = 0;
    size_t t = 0;
    while (t < types.size()) {
        if (types[t] == 0) {  /* a run of text: the positions count up, the same in the three streams */
            size_t e = t;
            while (e < types.size() && types[e] == 0) ++e;
            for (size_t i = t; i < e; ++i)
                for (int k = 0; k < 3; ++k) pos[k][i] = cur + (int)(i - t);
            cur += (int)(e - t);
            t = e;
        } else {  /* an image: its grid of the merged patches from the current position (the height and the width vary, the temporal does not) */
            size_t e = t;
            while (e < types.size() && types[e] == 1) ++e;
            const std::array<int, 3>& g = grids.at(img++);
            const int gt = g[0], gh = g[1] / merge, gw = g[2] / merge;
            if ((size_t)(gt * gh * gw) != e - t) throw std::runtime_error("mrope_positions: an image's tokens do not match its grid");
            for (int i = 0; i < gt * gh * gw; ++i) {
                const int w = i % gw, h = (i / gw) % gh, tt = i / (gh * gw);
                pos[0][t + i] = cur + tt;
                pos[1][t + i] = cur + h;
                pos[2][t + i] = cur + w;
            }
            cur += std::max(g[1], g[2]) / merge;
            t = e;
        }
    }
    int mx = 0;
    for (int k = 0; k < 3; ++k)
        for (int v : pos[k]) mx = std::max(mx, v);
    delta = types.empty() ? 0 : mx + 1 - (int)types.size();
}

void mrope_tables(const int* pos3, int T, float* cs, float* sn) {
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 64; ++i) {
            /* the interleaved sections: frequency i takes the height (i % 3 == 1) or the width (i % 3 == 2) position below 60, else the
             * temporal one */
            const int axis = (i < 60 && i % 3) ? i % 3 : 0;
            const double p = (double)pos3[axis * T + t];
            const double f = std::pow(5000000.0, -2.0 * i / 128);  /* the backbone's rope_theta, head dim 128 */
            cs[t * 64 + i] = (float)std::cos(p * f);
            sn[t * 64 + i] = (float)std::sin(p * f);
        }
}

namespace {

const int HID = 5120, HEADS = 64, KV = 8, HD = 128, MLP = 25600;
const float EPS = 1e-6f;
const double THETA = 5000000.0;
const int MAX_T = 8192;  /* the attention's shared scores */

class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t count, bool zero = true) : n_(count) { p_ = static_cast<float*>(sddev::alloc(sizeof(float) * count, zero)); }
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

struct Files {
    std::vector<const zimage::SafeTensors*> f;
    bool bf(const std::string& name, const std::vector<size_t>& shape, const uint16_t*& ptr) const {
        for (const zimage::SafeTensors* s : f) {
            if (!s->has(name)) continue;
            std::vector<size_t> sh;
            if (!s->bf16_in_place(name, ptr, sh) || sh != shape) {
                fprintf(stderr, "alpamayo backbone: %s is not BF16 of the expected shape\n", name.c_str());
                return false;
            }
            return true;
        }
        fprintf(stderr, "alpamayo backbone: %s is missing\n", name.c_str());
        return false;
    }
};

}  // namespace

struct Backbone::Impl {
    Files files;
    struct Layer {
        const uint16_t *ln1 = nullptr, *ln2 = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        const uint16_t *qn = nullptr, *kn = nullptr, *wg = nullptr, *wu = nullptr, *wd = nullptr;
    };
    std::vector<Layer> layers;
    const uint16_t* normw = nullptr;
    DevBuf zeros;
    DevBuf X, a, q, k, v, att, o, g, u, d, cs, sn;
    int T_cap = 0;

    bool load_weights(const std::vector<const zimage::SafeTensors*>& files_in, int n) {
        files.f = files_in;
        const std::string pre = "vlm.model.language_model.";
        layers.resize(n);
        for (int l = 0; l < n; ++l) {
            const std::string p = pre + "layers." + std::to_string(l) + ".";
            Layer& W = layers[l];
            if (!files.bf(p + "input_layernorm.weight", {HID}, W.ln1) || !files.bf(p + "post_attention_layernorm.weight", {HID}, W.ln2) ||
                !files.bf(p + "self_attn.q_proj.weight", {HEADS * HD, HID}, W.wq) ||
                !files.bf(p + "self_attn.k_proj.weight", {KV * HD, HID}, W.wk) ||
                !files.bf(p + "self_attn.v_proj.weight", {KV * HD, HID}, W.wv) ||
                !files.bf(p + "self_attn.o_proj.weight", {HID, HEADS * HD}, W.wo) ||
                !files.bf(p + "self_attn.q_norm.weight", {HD}, W.qn) || !files.bf(p + "self_attn.k_norm.weight", {HD}, W.kn) ||
                !files.bf(p + "mlp.gate_proj.weight", {MLP, HID}, W.wg) || !files.bf(p + "mlp.up_proj.weight", {MLP, HID}, W.wu) ||
                !files.bf(p + "mlp.down_proj.weight", {HID, MLP}, W.wd))
                return false;
        }
        if (!files.bf(pre + "norm.weight", {HID}, normw)) return false;
        zeros = DevBuf((size_t)MLP);  /* the zero biases of the linears: the widest output (the MLP's) */
        return true;
    }

    void ensure(int T) {
        if (T <= T_cap) return;
        T_cap = T;
        X = DevBuf((size_t)T * HID, false); a = DevBuf((size_t)T * HID, false); o = DevBuf((size_t)T * HID, false);
        q = DevBuf((size_t)T * HEADS * HD, false); k = DevBuf((size_t)T * KV * HD, false); v = DevBuf((size_t)T * KV * HD, false);
        att = DevBuf((size_t)T * HEADS * HD, false);
        g = DevBuf((size_t)T * MLP, false); u = DevBuf((size_t)T * MLP, false); d = DevBuf((size_t)T * HID, false);
        cs = DevBuf((size_t)T * 64, false); sn = DevBuf((size_t)T * 64, false);
    }
};

Backbone::~Backbone() {
    delete impl_;
}

bool Backbone::load(const std::vector<const zimage::SafeTensors*>& files, int layers) {
    if (layers < 1 || layers > 64) {
        fprintf(stderr, "alpamayo backbone: %d layers (1 to 64)\n", layers);
        return false;
    }
    delete impl_;
    impl_ = new Impl();
    try {
        if (!impl_->load_weights(files, layers)) {
            delete impl_;
            impl_ = nullptr;
            return false;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "alpamayo backbone: %s\n", e.what());
        delete impl_;
        impl_ = nullptr;
        return false;
    }
    return true;
}

bool Backbone::prefill(const float* hidden, int T, float* out, const int* pos3, float* kcache, float* vcache) {
    if (!impl_) return false;
    if (T < 1 || T > MAX_T) {
        fprintf(stderr, "alpamayo backbone: a prefill of %d tokens (1 to %d for now)\n", T, MAX_T);
        return false;
    }
    Impl& m = *impl_;
    try {
        m.ensure(T);
        std::vector<int> text_pos;
        if (!pos3) {
            text_pos.resize((size_t)3 * T);
            for (int k = 0; k < 3; ++k)
                for (int t = 0; t < T; ++t) text_pos[(size_t)k * T + t] = t;
            pos3 = text_pos.data();
        }
        std::vector<float> cs((size_t)T * 64), sn((size_t)T * 64);
        mrope_tables(pos3, T, cs.data(), sn.data());
        std::memcpy(m.cs.get(), cs.data(), sizeof(float) * cs.size());
        std::memcpy(m.sn.get(), sn.data(), sizeof(float) * sn.size());
        std::memcpy(m.X.get(), hidden, sizeof(float) * (size_t)T * HID);
        for (size_t l = 0; l < m.layers.size(); ++l) {
            const Impl::Layer& W = m.layers[l];
            sddev::rms_norm(m.X.get(), T, HID, W.ln1, EPS, m.a.get());
            sddev::linear_bf16(m.a.get(), T, W.wq, HID, HEADS * HD, m.zeros.get(), m.q.get());
            sddev::linear_bf16(m.a.get(), T, W.wk, HID, KV * HD, m.zeros.get(), m.k.get());
            sddev::linear_bf16(m.a.get(), T, W.wv, HID, KV * HD, m.zeros.get(), m.v.get());
            sddev::rms_norm(m.q.get(), T * HEADS, HD, W.qn, EPS, m.q.get());
            sddev::rms_norm(m.k.get(), T * KV, HD, W.kn, EPS, m.k.get());
            sddev::rope_half(m.q.get(), T, HEADS, m.cs.get(), m.sn.get());
            sddev::rope_half(m.k.get(), T, KV, m.cs.get(), m.sn.get());
            if (kcache) std::memcpy(kcache + l * (size_t)T * KV * HD, m.k.get(), sizeof(float) * (size_t)T * KV * HD);
            if (vcache) std::memcpy(vcache + l * (size_t)T * KV * HD, m.v.get(), sizeof(float) * (size_t)T * KV * HD);
            sddev::alp_attention(m.q.get(), T, m.k.get(), m.v.get(), T, 0, true, HEADS, KV, m.att.get());
            sddev::linear_bf16(m.att.get(), T, W.wo, HEADS * HD, HID, m.zeros.get(), m.o.get());
            sddev::add(m.X.get(), m.o.get(), (size_t)T * HID);
            sddev::rms_norm(m.X.get(), T, HID, W.ln2, EPS, m.a.get());
            sddev::linear_bf16(m.a.get(), T, W.wg, HID, MLP, m.zeros.get(), m.g.get());
            sddev::linear_bf16(m.a.get(), T, W.wu, HID, MLP, m.zeros.get(), m.u.get());
            sddev::swiglu(m.g.get(), m.u.get(), m.g.get(), (size_t)T * MLP);
            sddev::linear_bf16(m.g.get(), T, W.wd, MLP, HID, m.zeros.get(), m.d.get());
            sddev::add(m.X.get(), m.d.get(), (size_t)T * HID);
        }
        sddev::rms_norm(m.X.get(), T, HID, m.normw, EPS, m.a.get());
    } catch (const std::exception& e) {
        fprintf(stderr, "alpamayo backbone: %s\n", e.what());
        return false;
    }
    std::memcpy(out, m.a.get(), sizeof(float) * (size_t)T * HID);
    return true;
}

}  // namespace alpamayo
