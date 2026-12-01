/* Alpamayo 2 Super's action expert on the device: see alpamayo_expert.h. The layer loop is the Qwen-Image text encoder's (qwenimage21_text.cpp)
 * with BF16 weights, a non-causal attention over the cache (sd_gpu.hip alp_attn_full) and no image rows. The action input projection
 * (PerWaypointActionInProjV2): the 60 features of each waypoint on the host (2 x 20 Fourier features of the action, 20 of the
 * timestep), then Linear(60, 512), SiLU, RMSNorm, Linear(512, 512), SiLU, RMSNorm, Linear(512, 1536) and LayerNorm, on the device. */
#include "alpamayo_expert.h"

#include "sd_device.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace alpamayo {

namespace {

const int HID = 1536, HEADS = 16, KV = 8, HD = 128, MLP = 6144, LAYERS = 64, ACT = 2;
const int EMB = 512, FEAT = 60, NFOUR = 20;  /* the action input's hidden width, its features per waypoint, the Fourier features */
const float EPS = 1e-6f, EPS_IN = 1e-5f;     /* the backbone's RMS norms; the action projection's RMSNorm and LayerNorm */
const double THETA = 5000000.0;
const double MAX_FREQ = 100.0;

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

inline float bf_to_f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* the expert's tensors: looked up in the files, BF16 in place, checked for their shapes */
struct Files {
    std::vector<const zimage::SafeTensors*> f;
    bool bf(const std::string& name, const std::vector<size_t>& shape, const uint16_t*& ptr) const {
        for (const zimage::SafeTensors* s : f) {
            if (!s->has(name)) continue;
            std::vector<size_t> sh;
            if (!s->bf16_in_place(name, ptr, sh) || sh != shape) {
                fprintf(stderr, "alpamayo expert: %s is not BF16 of the expected shape\n", name.c_str());
                return false;
            }
            return true;
        }
        fprintf(stderr, "alpamayo expert: %s is missing\n", name.c_str());
        return false;
    }
    /* a BF16 bias as floats (the device's linear takes the bias as FP32) */
    bool bias(const std::string& name, size_t n, std::vector<float>& out) const {
        const uint16_t* p = nullptr;
        if (!bf(name, {n}, p)) return false;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) out[i] = bf_to_f(p[i]);
        return true;
    }
};

/* the Fourier features of one scalar (FourierEncoderV2 with max_freq 100 and 20 features: sin of the first 10, cos of the next 10,
 * each times sqrt(2)); the frequencies are logspace(0, log10(100), 10) */
void fourier(double x, float* out) {
    const double s2 = std::sqrt(2.0);
    for (int i = 0; i < NFOUR / 2; ++i) {
        const double freq = std::pow(MAX_FREQ, (double)i / (NFOUR / 2 - 1));
        const double arg = x * freq * 2.0 * 3.14159265358979323846;
        out[i] = (float)(std::sin(arg) * s2);
        out[NFOUR / 2 + i] = (float)(std::cos(arg) * s2);
    }
}

}  // namespace

struct Expert::Impl {
    Files files;
    double attn_seconds = 0;  /* the attention's time in the steps so far (the device synchronised by each call) */
    int P = 0;
    struct Layer {
        const uint16_t *ln1 = nullptr, *ln2 = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        const uint16_t *qn = nullptr, *kn = nullptr, *wg = nullptr, *wu = nullptr, *wd = nullptr;
    };
    std::vector<Layer> layers;
    const uint16_t *normw = nullptr, *w0 = nullptr, *rms1 = nullptr, *w3 = nullptr, *rms2 = nullptr, *w6 = nullptr;
    const uint16_t *lnw = nullptr, *lnb = nullptr, *wout = nullptr;
    DevBuf b0, b3, b6, bout, zeros;
    DevBuf F, Y1, Y2, E, E2, a, q, att, o, g, u, d, cs, sn, outv;
    std::vector<DevBuf> K, V;  /* per layer: the prefix (P rows) and the expert's own rows (NA), [row][KV][HD] */

    bool load_weights(const std::vector<const zimage::SafeTensors*>& files_in, int P_in, const float* kp, const float* vp, int rope_delta) {
        files.f = files_in;
        P = P_in;
        const std::string pre = "expert.";
        const std::string ip = pre + "action_in_proj.";
        std::vector<float> fb0, fb3, fb6, fbout;
        if (!files.bf(ip + "encoder.trunk.0.weight", {EMB, FEAT}, w0) || !files.bias(ip + "encoder.trunk.0.bias", EMB, fb0) ||
            !files.bf(ip + "encoder.trunk.2.weight", {EMB}, rms1) || !files.bf(ip + "encoder.trunk.3.weight", {EMB, EMB}, w3) ||
            !files.bias(ip + "encoder.trunk.3.bias", EMB, fb3) || !files.bf(ip + "encoder.trunk.5.weight", {EMB}, rms2) ||
            !files.bf(ip + "encoder.trunk.6.weight", {HID, EMB}, w6) || !files.bias(ip + "encoder.trunk.6.bias", HID, fb6) ||
            !files.bf(ip + "norm.weight", {HID}, lnw) || !files.bf(ip + "norm.bias", {HID}, lnb))
            return false;
        const std::string ep = pre + "expert.";
        layers.resize(LAYERS);
        for (int l = 0; l < LAYERS; ++l) {
            const std::string p = ep + "layers." + std::to_string(l) + ".";
            Layer& W = layers[l];
            if (!files.bf(p + "input_layernorm.weight", {HID}, W.ln1) ||
                !files.bf(p + "post_attention_layernorm.weight", {HID}, W.ln2) ||
                !files.bf(p + "self_attn.q_proj.weight", {HEADS * HD, HID}, W.wq) ||
                !files.bf(p + "self_attn.k_proj.weight", {KV * HD, HID}, W.wk) ||
                !files.bf(p + "self_attn.v_proj.weight", {KV * HD, HID}, W.wv) ||
                !files.bf(p + "self_attn.o_proj.weight", {HID, HEADS * HD}, W.wo) ||
                !files.bf(p + "self_attn.q_norm.weight", {HD}, W.qn) || !files.bf(p + "self_attn.k_norm.weight", {HD}, W.kn) ||
                !files.bf(p + "mlp.gate_proj.weight", {MLP, HID}, W.wg) || !files.bf(p + "mlp.up_proj.weight", {MLP, HID}, W.wu) ||
                !files.bf(p + "mlp.down_proj.weight", {HID, MLP}, W.wd))
                return false;
        }
        const std::string op = pre + "action_out_proj.";
        if (!files.bf(ep + "norm.weight", {HID}, normw) || !files.bf(op + "weight", {ACT, HID}, wout) ||
            !files.bias(op + "bias", ACT, fbout))
            return false;

        /* device buffers: the biases and the zeros the linears without one read, the activations, the cache */
        b0 = DevBuf(EMB); b3 = DevBuf(EMB); b6 = DevBuf(HID); bout = DevBuf(ACT);
        std::memcpy(b0.get(), fb0.data(), sizeof(float) * EMB);
        std::memcpy(b3.get(), fb3.data(), sizeof(float) * EMB);
        std::memcpy(b6.get(), fb6.data(), sizeof(float) * HID);
        std::memcpy(bout.get(), fbout.data(), sizeof(float) * ACT);
        zeros = DevBuf((size_t)MLP);
        F = DevBuf((size_t)NA * FEAT, false); Y1 = DevBuf((size_t)NA * EMB, false); Y2 = DevBuf((size_t)NA * EMB, false);
        E = DevBuf((size_t)NA * HID, false); E2 = DevBuf((size_t)NA * HID, false); a = DevBuf((size_t)NA * HID, false);
        q = DevBuf((size_t)NA * HEADS * HD, false); att = DevBuf((size_t)NA * HEADS * HD, false); o = DevBuf((size_t)NA * HID, false);
        g = DevBuf((size_t)NA * MLP, false); u = DevBuf((size_t)NA * MLP, false); d = DevBuf((size_t)NA * HID, false);
        outv = DevBuf((size_t)NA * ACT, false);
        cs = DevBuf((size_t)NA * 64, false); sn = DevBuf((size_t)NA * 64, false);
        /* the RoPE of the expert's rows: position P + rope_delta + t (the three M-RoPE streams are equal for these rows, so the
         * interleaved sections reduce to plain rotate-half RoPE) */
        for (int t = 0; t < NA; ++t)
            for (int i = 0; i < 64; ++i) {
                const double f = std::pow(THETA, -2.0 * i / HD);
                const double ang = (double)(P + rope_delta + t) * f;
                cs.get()[t * 64 + i] = (float)std::cos(ang);
                sn.get()[t * 64 + i] = (float)std::sin(ang);
            }
        K.clear(); V.clear();
        const size_t rows = (size_t)(P + NA) * KV * HD, pref = (size_t)P * KV * HD;
        for (int l = 0; l < LAYERS; ++l) {
            K.emplace_back(rows, false);
            V.emplace_back(rows, false);
            if (P > 0) {
                std::memcpy(K[l].get(), kp + (size_t)l * pref, sizeof(float) * pref);
                std::memcpy(V[l].get(), vp + (size_t)l * pref, sizeof(float) * pref);
            }
        }
        return true;
    }

    /* the action input projection into E2 (the expert's tokens) */
    bool embed_dev(const float* x, float t) {
        float* fh = F.get();
        for (int j = 0; j < NA; ++j) {
            fourier(x[2 * j], fh + j * FEAT);
            fourier(x[2 * j + 1], fh + j * FEAT + NFOUR);
            fourier(t, fh + j * FEAT + 2 * NFOUR);
        }
        sddev::linear_bf16(F.get(), NA, w0, FEAT, EMB, b0.get(), Y1.get());
        sddev::silu(Y1.get(), (size_t)NA * EMB);
        sddev::rms_norm(Y1.get(), NA, EMB, rms1, EPS_IN, Y2.get());
        sddev::linear_bf16(Y2.get(), NA, w3, EMB, EMB, b3.get(), Y1.get());
        sddev::silu(Y1.get(), (size_t)NA * EMB);
        sddev::rms_norm(Y1.get(), NA, EMB, rms2, EPS_IN, Y2.get());
        sddev::linear_bf16(Y2.get(), NA, w6, EMB, HID, b6.get(), E.get());
        sddev::layer_norm_bf16(E.get(), NA, HID, lnw, lnb, EPS_IN, E2.get());
        return true;
    }

    /* the 64 layers over the cache, then the final norm and the output projection into outv */
    void layers_dev() {
        for (int l = 0; l < LAYERS; ++l) {
            const Layer& W = layers[l];
            float* kt = K[l].get() + (size_t)P * KV * HD;  /* the expert's own rows of the cache */
            float* vt = V[l].get() + (size_t)P * KV * HD;
            sddev::rms_norm(E2.get(), NA, HID, W.ln1, EPS, a.get());
            sddev::linear_bf16(a.get(), NA, W.wq, HID, HEADS * HD, zeros.get(), q.get());
            sddev::linear_bf16(a.get(), NA, W.wk, HID, KV * HD, zeros.get(), kt);
            sddev::linear_bf16(a.get(), NA, W.wv, HID, KV * HD, zeros.get(), vt);
            sddev::rms_norm(q.get(), NA * HEADS, HD, W.qn, EPS, q.get());
            sddev::rms_norm(kt, NA * KV, HD, W.kn, EPS, kt);
            sddev::rope_half(q.get(), NA, HEADS, cs.get(), sn.get());
            sddev::rope_half(kt, NA, KV, cs.get(), sn.get());
            const auto ta = std::chrono::steady_clock::now();
            sddev::alp_attention(q.get(), NA, K[l].get(), V[l].get(), P + NA, 0, false, HEADS, KV, att.get());
            attn_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
            sddev::linear_bf16(att.get(), NA, W.wo, HEADS * HD, HID, zeros.get(), o.get());
            sddev::add(E2.get(), o.get(), (size_t)NA * HID);
            sddev::rms_norm(E2.get(), NA, HID, W.ln2, EPS, a.get());
            sddev::linear_bf16(a.get(), NA, W.wg, HID, MLP, zeros.get(), g.get());
            sddev::linear_bf16(a.get(), NA, W.wu, HID, MLP, zeros.get(), u.get());
            sddev::swiglu(g.get(), u.get(), g.get(), (size_t)NA * MLP);
            sddev::linear_bf16(g.get(), NA, W.wd, MLP, HID, zeros.get(), d.get());
            sddev::add(E2.get(), d.get(), (size_t)NA * HID);
        }
        sddev::rms_norm(E2.get(), NA, HID, normw, EPS, a.get());
        sddev::linear_bf16(a.get(), NA, wout, HID, ACT, bout.get(), outv.get());
    }
};

Expert::~Expert() {
    delete impl_;
}

bool Expert::load(const std::vector<const zimage::SafeTensors*>& files, int P, const float* kp, const float* vp, int rope_delta) {
    if (P < 0 || P + NA > 8192) {
        fprintf(stderr, "alpamayo expert: the prefix of %d positions (at most 8128: the attention's shared scores)\n", P);
        return false;
    }
    if (P > 0 && (!kp || !vp)) {
        fprintf(stderr, "alpamayo expert: the prefix's keys and values are missing\n");
        return false;
    }
    delete impl_;
    impl_ = new Impl();
    P_ = P;
    try {
        if (!impl_->load_weights(files, P, kp, vp, rope_delta)) {
            delete impl_;
            impl_ = nullptr;
            return false;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "alpamayo expert: %s\n", e.what());
        delete impl_;
        impl_ = nullptr;
        return false;
    }
    return true;
}

bool Expert::embed(const float* x, float t, float* e) {
    if (!impl_) return false;
    try {
        impl_->embed_dev(x, t);
    } catch (const std::exception& ex) {
        fprintf(stderr, "alpamayo expert: %s\n", ex.what());
        return false;
    }
    std::memcpy(e, impl_->E2.get(), sizeof(float) * (size_t)NA * HID);
    return true;
}

bool Expert::step(const float* x, float t, float* v) {
    if (!impl_) return false;
    try {
        impl_->embed_dev(x, t);
        impl_->layers_dev();
    } catch (const std::exception& ex) {
        fprintf(stderr, "alpamayo expert: %s\n", ex.what());
        return false;
    }
    std::memcpy(v, impl_->outv.get(), sizeof(float) * (size_t)NA * ACT);
    return true;
}

double Expert::attention_seconds() const {
    return impl_ ? impl_->attn_seconds : 0.0;
}

}  // namespace alpamayo
