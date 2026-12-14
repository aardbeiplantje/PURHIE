/* Z-Image's VAE decoder on the device: see zimage_vae.h. The formulas are the diffusers AutoencoderKL decoder's. */
#include "zimage_vae.h"

#include "sd_device.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace zimage {

namespace {

/* a device buffer of floats, released at its end; movable */
class DevBuf {
public:
    explicit DevBuf(size_t count) : n_(count) { p_ = static_cast<float*>(sddev::alloc(sizeof(float) * count, false)); }
    DevBuf(DevBuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { reset(); }
    float* get() const { return p_; }
    size_t size() const { return n_; }

private:
    void reset() { if (p_) sddev::release(p_, sizeof(float) * n_); p_ = nullptr; n_ = 0; }
    float* p_ = nullptr;
    size_t n_ = 0;
};

const int kGroups = 32;
const float kEps = 1e-6f;

/* the F32 tensor by name (in place), its shape */
bool weight(const SafeTensors& st, const std::string& name, const float*& p, std::vector<size_t>& s) {
    if (!st.f32_in_place(name, p, s)) {
        fprintf(stderr, "zimage vae: %s missing\n", name.c_str());
        return false;
    }
    return true;
}

/* y = conv(x) with the named weight [cout][cin][k][k] and bias, stride 1, pad k / 2; x [cin][H][W] */
bool conv_named(const SafeTensors& st, const std::string& name, const float* x, int cin, int H, int W, DevBuf& y, bool exact = false) {
    const float *w = nullptr, *b = nullptr;
    std::vector<size_t> sw, sb;
    if (!weight(st, name + ".weight", w, sw) || !weight(st, name + ".bias", b, sb)) return false;
    if (sw.size() != 4 || (int)sw[1] != cin) {
        fprintf(stderr, "zimage vae: %s has the wrong input channels\n", name.c_str());
        return false;
    }
    const int cout = (int)sw[0], k = (int)sw[2], pad = k / 2;
    y = DevBuf((size_t)cout * H * W);
    if (exact)
        sddev::conv2d_f32_exact(x, cin, H, W, w, cout, b, k, pad, 1, y.get(), H, W);
    else
        sddev::conv2d_f32(x, cin, H, W, w, cout, b, k, pad, 1, y.get(), H, W);
    return true;
}

/* GroupNorm (32 groups, eps 1e-6) with the named affine weights, channel-major x [C][HW] */
bool norm_named(const SafeTensors& st, const std::string& name, const float* x, int C, int HW, DevBuf& y) {
    const float *g = nullptr, *b = nullptr;
    std::vector<size_t> sg, sb;
    if (!weight(st, name + ".weight", g, sg) || !weight(st, name + ".bias", b, sb)) return false;
    if ((int)sg[0] != C) {
        fprintf(stderr, "zimage vae: %s has %zu channels, the input %d\n", name.c_str(), sg[0], C);
        return false;
    }
    y = DevBuf((size_t)C * HW);
    sddev::group_norm_f32(x, C, HW, kGroups, g, b, kEps, y.get());
    return true;
}

/* the ResNet block: h = conv1(silu(norm1(x))); h = conv2(silu(norm2(h))); x' = (nin_shortcut(x) if the channels change) + h */
bool resnet(const SafeTensors& st, const std::string& pre, DevBuf& x, int& C, int H, int W, const char* shortcut = "nin_shortcut", bool exact = false) {
    const int HW = H * W;
    std::vector<size_t> s1;
    const float* g1 = nullptr;
    if (!st.f32_in_place(pre + ".norm1.weight", g1, s1)) return false;
    const int cin = (int)s1[0];
    if (cin != C) { fprintf(stderr, "zimage vae: %s expects %d channels, has %d\n", pre.c_str(), cin, C); return false; }
    DevBuf h1((size_t)0);
    if (!norm_named(st, pre + ".norm1", x.get(), cin, HW, h1)) return false;
    sddev::silu(h1.get(), (size_t)cin * HW);
    DevBuf c1((size_t)0);
    if (!conv_named(st, pre + ".conv1", h1.get(), cin, H, W, c1, exact)) return false;
    const float* g2 = nullptr;
    std::vector<size_t> s2;
    if (!st.f32_in_place(pre + ".norm2.weight", g2, s2)) return false;
    const int cout = (int)s2[0];
    DevBuf h2((size_t)0);
    if (!norm_named(st, pre + ".norm2", c1.get(), cout, HW, h2)) return false;
    sddev::silu(h2.get(), (size_t)cout * HW);
    DevBuf c2((size_t)0);
    if (!conv_named(st, pre + ".conv2", h2.get(), cout, H, W, c2, exact)) return false;
    if (cin != cout) {
        DevBuf sc((size_t)0);
        if (!conv_named(st, pre + "." + shortcut, x.get(), cin, H, W, sc, exact)) return false;
        sddev::add(c2.get(), sc.get(), (size_t)cout * HW);
    } else {
        sddev::add(c2.get(), x.get(), (size_t)cout * HW);
    }
    x = std::move(c2);
    C = cout;
    return true;
}

/* the mid attention: x += proj_out(attention(q, k, v)) over the HW tokens (one head of C channels) */
bool mid_attn(const SafeTensors& st, DevBuf& x, int C, int H, int W) {
    const int HW = H * W;
    DevBuf g((size_t)0);
    if (!norm_named(st, "decoder.mid.attn_1.norm", x.get(), C, HW, g)) return false;
    DevBuf q((size_t)0), k((size_t)0), v((size_t)0);
    if (!conv_named(st, "decoder.mid.attn_1.q", g.get(), C, H, W, q) || !conv_named(st, "decoder.mid.attn_1.k", g.get(), C, H, W, k) ||
        !conv_named(st, "decoder.mid.attn_1.v", g.get(), C, H, W, v))
        return false;
    DevBuf qt((size_t)C * HW), kt((size_t)C * HW), vt((size_t)C * HW), ot((size_t)C * HW), o((size_t)C * HW);
    sddev::to_tokens(q.get(), C, HW, qt.get());
    sddev::to_tokens(k.get(), C, HW, kt.get());
    sddev::to_tokens(v.get(), C, HW, vt.get());
    sddev::attention(qt.get(), HW, kt.get(), vt.get(), HW, C, 1, ot.get());
    sddev::to_chw(ot.get(), C, HW, o.get());
    DevBuf p((size_t)0);
    if (!conv_named(st, "decoder.mid.attn_1.proj_out", o.get(), C, H, W, p)) return false;
    sddev::add(x.get(), p.get(), (size_t)C * HW);
    return true;
}

/* y = x W^T + b over T token rows: x [T][cin], the named weight [cout][cin] and bias [cout] */
bool linear_named(const SafeTensors& st, const std::string& name, const float* x, int T, int cin, int cout, DevBuf& y) {
    const float *w = nullptr, *b = nullptr;
    std::vector<size_t> sw, sb;
    if (!weight(st, name + ".weight", w, sw) || !weight(st, name + ".bias", b, sb)) return false;
    if (sw.size() != 2 || (int)sw[0] != cout || (int)sw[1] != cin) {
        fprintf(stderr, "zimage vae: %s has the wrong shape\n", name.c_str());
        return false;
    }
    y = DevBuf((size_t)T * cout);
    sddev::linear_f32(x, T, w, cin, cout, b, y.get());
    return true;
}

/* the diffusers mid attention (one head over the HW tokens, linear q, k, v and output layers): x += to_out(attention(q, k, v)) of
 * group_norm(x) */
bool mid_attn_linear(const SafeTensors& st, const std::string& pre, DevBuf& x, int C, int H, int W) {
    const int HW = H * W;
    DevBuf g((size_t)0);
    if (!norm_named(st, pre + ".group_norm", x.get(), C, HW, g)) return false;
    DevBuf gt((size_t)C * HW);
    sddev::to_tokens(g.get(), C, HW, gt.get());
    DevBuf q((size_t)0), k((size_t)0), v((size_t)0);
    if (!linear_named(st, pre + ".to_q", gt.get(), HW, C, C, q) || !linear_named(st, pre + ".to_k", gt.get(), HW, C, C, k) ||
        !linear_named(st, pre + ".to_v", gt.get(), HW, C, C, v))
        return false;
    DevBuf ot((size_t)C * HW);
    sddev::attention(q.get(), HW, k.get(), v.get(), HW, C, 1, ot.get());
    DevBuf p((size_t)0);
    if (!linear_named(st, pre + ".to_out.0", ot.get(), HW, C, C, p)) return false;
    DevBuf pc((size_t)C * HW);
    sddev::to_chw(p.get(), C, HW, pc.get());
    sddev::add(x.get(), pc.get(), (size_t)C * HW);
    return true;
}

}  // namespace

/* a decode's state between its pieces: the activation and its shape, the stages still to run (each a resnet, the mid attention or
 * an upsampling, on x), and the layout's names: the Flux VAE's (begin) or FLUX.2's (begin2) */
struct VaeDecode::State {
    explicit State(const SafeTensors& s) : st(s) {}
    const SafeTensors& st;
    DevBuf x{(size_t)0};
    int C = 0, H = 0, W = 0;
    std::vector<std::function<bool()>> stages;
    size_t at = 0;
    bool finished = false;
    std::string norm_out = "decoder.conv_norm_out";
    bool exact = true;  /* the exact convolution (FLUX.2's), else the fast one (the Flux VAE's) */
};

namespace {
/* the upsampling stage: nearest 2x, then the named 3x3 convolution */
std::function<bool()> upsample_stage(VaeDecode::State* p, const std::string& conv) {
    return [p, conv]() {
        DevBuf u((size_t)p->C * 4 * p->H * p->W);
        sddev::upsample2(p->x.get(), p->C, p->H, p->W, u.get());
        p->H *= 2;
        p->W *= 2;
        DevBuf c_up((size_t)0);
        if (!conv_named(p->st, conv, u.get(), p->C, p->H, p->W, c_up, p->exact)) return false;
        p->x = std::move(c_up);
        return true;
    };
}
}  // namespace

VaeDecode::VaeDecode() = default;
VaeDecode::~VaeDecode() = default;
int VaeDecode::stages() const { return (int)s_->stages.size(); }
int VaeDecode::done() const { return (int)s_->at; }

std::unique_ptr<VaeDecode> VaeDecode::begin(const SafeTensors& st, const float* latent, int H0, int W0) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage vae: no device\n"); return nullptr; }
    if (!latent || H0 < 1 || W0 < 1) return nullptr;
    const float scale = 0.3611f, shift = 0.1159f;  /* the Flux autoencoder's scaling and shift (its config) */
    std::unique_ptr<VaeDecode> d(new VaeDecode());
    d->s_.reset(new State(st));
    State& s = *d->s_;
    s.norm_out = "decoder.norm_out";
    s.exact = false;
    DevBuf x((size_t)16 * H0 * W0);
    for (size_t i = 0; i < x.size(); ++i) x.get()[i] = latent[i] / scale + shift;
    if (!conv_named(st, "decoder.conv_in", x.get(), 16, H0, W0, s.x)) return nullptr;
    s.C = 512;
    s.H = H0;
    s.W = W0;
    /* the stages: the mid block, then the up levels from the lowest resolution (up.3) to up.0, three resnets each and an upsampling
     * after the first three */
    State* p = &s;
    auto res = [p](const std::string& name) { return [p, name]() { return resnet(p->st, name, p->x, p->C, p->H, p->W); }; };
    s.stages.push_back(res("decoder.mid.block_1"));
    s.stages.push_back([p]() { return mid_attn(p->st, p->x, p->C, p->H, p->W); });
    s.stages.push_back(res("decoder.mid.block_2"));
    for (int up = 3; up >= 0; --up) {
        const std::string pre = "decoder.up." + std::to_string(up);
        for (int b = 0; b < 3; ++b) s.stages.push_back(res(pre + ".block." + std::to_string(b)));
        if (up != 0) s.stages.push_back(upsample_stage(p, pre + ".upsample.conv"));
    }
    return d;
}

std::unique_ptr<VaeDecode> VaeDecode::begin2(const SafeTensors& st, const float* packed, int h, int w) {
    if (!sddev::enabled()) { fprintf(stderr, "flux2 vae: no device\n"); return nullptr; }
    if (!packed || h < 1 || w < 1) return nullptr;
    const float *mean = nullptr, *var = nullptr;
    std::vector<size_t> sm, sv;
    if (!weight(st, "bn.running_mean", mean, sm) || !weight(st, "bn.running_var", var, sv)) return nullptr;
    if (sm.size() != 1 || sm[0] != 128 || sv.size() != 1 || sv[0] != 128) {  /* the shapes [128] */
        fprintf(stderr, "flux2 vae: the batch-norm statistics are not [128]\n");
        return nullptr;
    }
    std::unique_ptr<VaeDecode> d(new VaeDecode());
    d->s_.reset(new State(st));
    State& s = *d->s_;
    const float bn_eps = 1e-4f;  /* the config's batch_norm_eps */
    /* the batch-norm's denormalisation and the 2 x 2 unpatchify, on the host: packed channel c * 4 + a * 2 + b of latent channel c
     * is the pixel (2i + a, 2j + b) of [2h][2w] */
    int H = 2 * h, W = 2 * w;
    DevBuf x((size_t)32 * H * W);
    for (int c = 0; c < 32; ++c)
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                const int k = c * 4 + a * 2 + b;
                const float sd = std::sqrt(var[k] + bn_eps), m = mean[k];
                for (int i = 0; i < h; ++i)
                    for (int j = 0; j < w; ++j)
                        x.get()[((size_t)c * H + (2 * i + a)) * W + (2 * j + b)] = packed[((size_t)k * h + i) * w + j] * sd + m;
            }
    DevBuf pq((size_t)0);
    if (!conv_named(st, "post_quant_conv", x.get(), 32, H, W, pq, true)) return nullptr;
    if (!conv_named(st, "decoder.conv_in", pq.get(), 32, H, W, s.x, true)) return nullptr;
    s.C = 512;
    s.H = H;
    s.W = W;
    /* the stages: the mid block, then diffusers' up_blocks in order (the lowest resolution first), three resnets each and an
     * upsampling after the first three */
    State* p = &s;
    auto res = [p](const std::string& name) {
        return [p, name]() { return resnet(p->st, name, p->x, p->C, p->H, p->W, "conv_shortcut", true); };
    };
    s.stages.push_back(res("decoder.mid_block.resnets.0"));
    s.stages.push_back([p]() { return mid_attn_linear(p->st, "decoder.mid_block.attentions.0", p->x, p->C, p->H, p->W); });
    s.stages.push_back(res("decoder.mid_block.resnets.1"));
    for (int up = 0; up < 4; ++up) {
        const std::string pre = "decoder.up_blocks." + std::to_string(up);
        for (int b = 0; b < 3; ++b) s.stages.push_back(res(pre + ".resnets." + std::to_string(b)));
        if (up != 3) s.stages.push_back(upsample_stage(p, pre + ".upsamplers.0.conv"));
    }
    return d;
}

bool VaeDecode::run(int n) {
    State& s = *s_;
    for (; n > 0 && s.at < s.stages.size(); --n, ++s.at)
        if (!s.stages[s.at]()) return false;
    return true;
}

bool VaeDecode::finish(float* out) {
    State& s = *s_;
    if (!out || s.finished || s.at < s.stages.size()) return false;
    s.finished = true;
    DevBuf g((size_t)0);
    if (!norm_named(s.st, s.norm_out, s.x.get(), s.C, s.H * s.W, g)) return false;
    sddev::silu(g.get(), (size_t)s.C * s.H * s.W);
    DevBuf o((size_t)0);
    if (!conv_named(s.st, "decoder.conv_out", g.get(), s.C, s.H, s.W, o, s.exact)) return false;
    std::memcpy(out, o.get(), sizeof(float) * (size_t)3 * s.H * s.W);
    return true;
}

bool dev_vae_decode(const SafeTensors& st, const float* latent, float* out, int H0, int W0) {
    if (!out) return false;
    std::unique_ptr<VaeDecode> d = VaeDecode::begin(st, latent, H0, W0);
    return d && d->run(d->stages()) && d->finish(out);
}

bool dev_vae2_decode(const SafeTensors& st, const float* packed, int h, int w, float* out) {
    if (!out) return false;
    std::unique_ptr<VaeDecode> d = VaeDecode::begin2(st, packed, h, w);
    return d && d->run(d->stages()) && d->finish(out);
}

/* ---- FLUX.2's encoder ---- */

struct VaeEncode::State {
    explicit State(const SafeTensors& s) : st(s) {}
    const SafeTensors& st;
    DevBuf x{(size_t)0};
    int C = 0, H = 0, W = 0;
    std::vector<std::function<bool()>> stages;
    size_t at = 0;
    bool finished = false;
};

namespace {

/* y = conv(x) with stride st and pad p (the named weight [cout][cin][k][k] and bias), exact: the decoder's convolution */
bool conv_strided(const SafeTensors& st, const std::string& name, const float* x, int cin, int H, int W, int stride, int pad,
                  DevBuf& y, int& Ho, int& Wo) {
    const float *w = nullptr, *b = nullptr;
    std::vector<size_t> sw, sb;
    if (!weight(st, name + ".weight", w, sw) || !weight(st, name + ".bias", b, sb)) return false;
    if (sw.size() != 4 || (int)sw[1] != cin) {
        fprintf(stderr, "flux2 vae encoder: %s has the wrong input channels\n", name.c_str());
        return false;
    }
    const int cout = (int)sw[0], k = (int)sw[2];
    Ho = (H + 2 * pad - k) / stride + 1;
    Wo = (W + 2 * pad - k) / stride + 1;
    y = DevBuf((size_t)cout * Ho * Wo);
    sddev::conv2d_f32_exact(x, cin, H, W, w, cout, b, k, pad, stride, y.get(), Ho, Wo);
    return true;
}

/* the encoder's stages on the state: the input, the down blocks, the mid block */
std::function<bool()> enc_resnet(VaeEncode::State* p, const std::string& name) {
    return [p, name]() { return resnet(p->st, name, p->x, p->C, p->H, p->W, "conv_shortcut", true); };
}

}  // namespace

VaeEncode::VaeEncode() = default;
VaeEncode::~VaeEncode() = default;
int VaeEncode::stages() const { return (int)s_->stages.size(); }
int VaeEncode::done() const { return (int)s_->at; }

std::unique_ptr<VaeEncode> VaeEncode::begin(const SafeTensors& st, const float* img, int H, int W) {
    if (!sddev::enabled()) { fprintf(stderr, "flux2 vae encoder: no device\n"); return nullptr; }
    if (!img || H < 16 || W < 16 || H % 16 || W % 16) {
        fprintf(stderr, "flux2 vae encoder: the picture's sides must be multiples of 16\n");
        return nullptr;
    }
    std::unique_ptr<VaeEncode> e(new VaeEncode());
    e->s_.reset(new State(st));
    State& s = *e->s_;
    s.x = DevBuf((size_t)3 * H * W);
    std::memcpy(s.x.get(), img, sizeof(float) * (size_t)3 * H * W);
    s.C = 3;
    s.H = H;
    s.W = W;
    State* p = &s;
    /* conv_in, then the four down blocks (two ResNets each, a stride-2 convolution after the first three), then the mid block */
    s.stages.push_back([p]() {
        DevBuf y((size_t)0);
        if (!conv_named(p->st, "encoder.conv_in", p->x.get(), p->C, p->H, p->W, y, true)) return false;
        p->x = std::move(y);
        p->C = 128;
        return true;
    });
    for (int i = 0; i < 4; ++i) {
        const std::string pre = "encoder.down_blocks." + std::to_string(i);
        s.stages.push_back(enc_resnet(p, pre + ".resnets.0"));
        s.stages.push_back(enc_resnet(p, pre + ".resnets.1"));
        if (i < 3)
            s.stages.push_back([p, pre]() {
                /* diffusers' Downsample2D without padding: the pad (0, 1, 0, 1), then the 3 x 3 stride-2 convolution */
                DevBuf padded((size_t)p->C * (p->H + 1) * (p->W + 1));
                sddev::pad_br(p->x.get(), p->C, p->H, p->W, padded.get());
                DevBuf y((size_t)0);
                int Ho = 0, Wo = 0;
                if (!conv_strided(p->st, pre + ".downsamplers.0.conv", padded.get(), p->C, p->H + 1, p->W + 1, 2, 0, y, Ho, Wo))
                    return false;
                p->x = std::move(y);
                p->H = Ho;
                p->W = Wo;
                return true;
            });
    }
    s.stages.push_back(enc_resnet(p, "encoder.mid_block.resnets.0"));
    s.stages.push_back([p]() { return mid_attn_linear(p->st, "encoder.mid_block.attentions.0", p->x, p->C, p->H, p->W); });
    s.stages.push_back(enc_resnet(p, "encoder.mid_block.resnets.1"));
    return e;
}

bool VaeEncode::run(int n) {
    State& s = *s_;
    for (; n > 0 && s.at < s.stages.size(); --n, ++s.at)
        if (!s.stages[s.at]()) return false;
    return true;
}

bool VaeEncode::activation(std::vector<float>& out, int* C, int* H, int* W) const {
    const State& s = *s_;
    if (s.at == 0 || !C || !H || !W) return false;
    out.resize((size_t)s.C * s.H * s.W);
    std::memcpy(out.data(), s.x.get(), sizeof(float) * out.size());
    *C = s.C;
    *H = s.H;
    *W = s.W;
    return true;
}

bool VaeEncode::finish(float* packed) {
    State& s = *s_;
    if (!packed || s.finished || s.at < s.stages.size()) return false;
    s.finished = true;
    const int HW = s.H * s.W;
    /* the output: GroupNorm, SiLU, conv_out (the 64 moments), quant_conv, then the mean (the first 32 channels) */
    DevBuf g((size_t)0);
    if (!norm_named(s.st, "encoder.conv_norm_out", s.x.get(), s.C, HW, g)) return false;
    sddev::silu(g.get(), (size_t)s.C * HW);
    DevBuf mo((size_t)0), q((size_t)0);
    if (!conv_named(s.st, "encoder.conv_out", g.get(), s.C, s.H, s.W, mo, true)) return false;
    if (!conv_named(s.st, "quant_conv", mo.get(), 64, s.H, s.W, q, true)) return false;
    /* the mean [32][H][W] -> the pipeline's packed channels [128][H/16][W/16] (c * 4 + a * 2 + b at the pixel (2i + a, 2j + b) of the
     * 2 x 2 patch), each normalised by the batch-norm's running statistics. On the host: the copy is the packing */
    const float *mean = nullptr, *var = nullptr;
    std::vector<size_t> sm, sv;
    if (!weight(s.st, "bn.running_mean", mean, sm) || !weight(s.st, "bn.running_var", var, sv)) return false;
    if (sm.size() != 1 || sm[0] != 128 || sv.size() != 1 || sv[0] != 128) {
        fprintf(stderr, "flux2 vae encoder: the batch-norm statistics are not [128]\n");
        return false;
    }
    const float bn_eps = 1e-4f;  /* the config's batch_norm_eps */
    const float* lat = q.get();  /* the mean: the first 32 channels of quant_conv's 64 */
    const int Hl = s.H, Wl = s.W, ph = s.H / 2, pw = s.W / 2;
    for (int c = 0; c < 32; ++c)
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                const int k = c * 4 + a * 2 + b;
                const float sd = std::sqrt(var[k] + bn_eps), m = mean[k];
                for (int i = 0; i < ph; ++i)
                    for (int j = 0; j < pw; ++j)
                        packed[((size_t)k * ph + i) * pw + j] = (lat[((size_t)c * Hl + (2 * i + a)) * Wl + (2 * j + b)] - m) / sd;
            }
    return true;
}

bool dev_vae2_encode(const SafeTensors& st, const float* img, int H, int W, float* packed) {
    if (!packed) return false;
    std::unique_ptr<VaeEncode> e = VaeEncode::begin(st, img, H, W);
    return e && e->run(e->stages()) && e->finish(packed);
}

}  // namespace zimage
