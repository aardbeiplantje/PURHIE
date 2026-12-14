/* Qwen-Image 2.1's VAE decoder and encoder on the device: see qwenimage21_vae.h. Token-major activations [h][w][c]: the residual
 * stream in FP32, the convolutions' inputs in BF16 (the RMS norm and SiLU rounded once, qv_rms16), the 3 x 3 convolutions the patches
 * (mode 1) of the single frame (their temporal kernel is 1) times the weights read in place, the 1 x 1 ones linears; the products
 * are hipBLASLt's BF16 products with BF16 outputs, widened with the bias (and the residual, where one follows). The upsampler's
 * nearest 2x is read through by its convolution's patches; the residual up blocks add the duplicate-upsample shortcut of their block
 * input. */
#include "qwenimage21_vae.h"

#include "sd_device.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwenimage21 {

namespace {

const float kMean[64] = {0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304};
const float kStd[64] = {3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467, 3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161};
/* the patch values per product (128 MB of BF16): at most about 10 ms of product */
const size_t kChunk16 = (size_t)64 << 20;

/* a device buffer of n elements (FP32 from sddev::alloc; BF16 from device memory, sddev::dalloc: never read by the host) */
template <typename T>
class Buf {
public:
    Buf() = default;
    explicit Buf(size_t count, bool zero = false) : n_(count) {
        p_ = static_cast<T*>(dev() ? sddev::dalloc(sizeof(T) * count) : sddev::alloc(sizeof(T) * count, zero));
    }
    Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            free_();
            p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0;
        }
        return *this;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { free_(); }
    T* get() const { return p_; }

private:
    static constexpr bool dev() { return sizeof(T) == 2; }
    void free_() {
        if (!p_) return;
        if (dev()) sddev::drelease(p_, sizeof(T) * n_);
        else sddev::release(p_, sizeof(T) * n_);
        p_ = nullptr;
    }
    T* p_ = nullptr;
    size_t n_ = 0;
};
using DevBuf = Buf<float>;
using Buf16 = Buf<uint16_t>;

bool bf(const zimage::SafeTensors& st, const std::string& name, size_t count, const uint16_t*& p) {
    std::vector<size_t> s;
    size_t n = 1;
    if (!st.bf16_in_place(name, p, s)) {
        fprintf(stderr, "qwenimage21 vae: %s missing or not BF16\n", name.c_str());
        return false;
    }
    for (size_t d : s) n *= d;
    if (n != count) {
        fprintf(stderr, "qwenimage21 vae: %s has %zu elements, want %zu\n", name.c_str(), n, count);
        return false;
    }
    return true;
}

/* a convolution: mode 0 (a 1 x 1 or 1 x 1 x 1 kernel: a per-pixel linear) or 1 (a 3 x 3 kernel of the single frame: patches); BF16 */
struct Conv {
    const uint16_t* W = nullptr;
    const uint16_t* b = nullptr;
    int cin = 0, cout = 0, mode = 0;
};

bool load_conv(const zimage::SafeTensors& st, const std::string& prefix, int cin, int cout, int mode, Conv& c) {
    const int k = mode == 0 ? 1 : 9;
    c.cin = cin;
    c.cout = cout;
    c.mode = mode;
    if (cin % 16 != 0 || cin > 1152) {  /* (the rows 16-byte aligned, linear_bf16_f32's width; the patch kernel's shared memory) */
        fprintf(stderr, "qwenimage21 vae: %s: %d input channels\n", prefix.c_str(), cin);
        return false;
    }
    return bf(st, prefix + ".weight", (size_t)cout * cin * k, c.W) && bf(st, prefix + ".bias", (size_t)cout, c.b);
}

/* y [H W][cout] = conv(x16) + b (+ res: another buffer than y) for the BF16 input x16 ([H W][cin]; pm 1: [(H / 2) (W / 2)][cin], read
 * through the nearest 2x upsampling; pm 2: [2H 2W][cin], the encoder's stride-2 downsampler). The rows per product are fixed by the patch width (kChunk16 values, a multiple of 64 rows), the
 * last product ending at the last row (it overlaps its neighbour, whose rows it writes again with the same values: one shape per
 * layer, tuned once, and the same shape at every image size for the larger layers). A product hipBLASLt does not take is the
 * qi21_linear_bf16 kernel's on the widened patches, rounded as hipBLASLt's. */
void conv(const uint16_t* x16, int H, int W, int pm, const Conv& c, const float* res, float* y) {
    const int HW = H * W;
    const int K = c.mode == 0 ? c.cin : 9 * c.cin;
    const int rows = std::min(HW, std::max(64, (int)(kChunk16 / (size_t)K) / 64 * 64));
    Buf16 P(c.mode == 0 ? 0 : (size_t)rows * K), Y((size_t)rows * c.cout);
    for (int p0 = 0; p0 < HW; p0 += rows) {
        const int s = std::min(p0, HW - rows);
        const uint16_t* in = x16 + (size_t)s * c.cin;
        if (c.mode != 0) {
            sddev::patches_bf16(x16, H, W, c.cin, pm, s, rows, P.get());
            in = P.get();
        }
        if (!sddev::linear_blt16(in, rows, c.W, K, c.cout, Y.get())) {
            DevBuf xf((size_t)rows * K), yf((size_t)rows * c.cout);
            sddev::from_bf16(in, xf.get(), (size_t)rows * K);
            sddev::linear_bf16_f32(xf.get(), rows, c.W, K, c.cout, yf.get());
            sddev::to_bf16(yf.get(), Y.get(), (size_t)rows * c.cout);
        }
        sddev::from16_bias_tok(Y.get(), rows, c.cout, c.b, res ? res + (size_t)s * c.cout : nullptr, y + (size_t)s * c.cout);
    }
}

/* the residual block: norm, SiLU, 3 x 3, norm, SiLU, 3 x 3, plus the shortcut (a 1 x 1 when the channels change) */
bool resnet(const zimage::SafeTensors& st, const std::string& p, const float* x, int H, int W, int cin, int cout, DevBuf& out) {
    const int HW = H * W;
    const uint16_t *g1 = nullptr, *g2 = nullptr;
    Conv c1, c2, sc;
    if (!bf(st, p + ".residual.0.gamma", cin, g1) || !bf(st, p + ".residual.3.gamma", cout, g2) ||
        !load_conv(st, p + ".residual.2", cin, cout, 1, c1) || !load_conv(st, p + ".residual.6", cout, cout, 1, c2))
        return false;
    if (cin != cout && !load_conv(st, p + ".shortcut", cin, cout, 0, sc)) return false;
    Buf16 a16((size_t)HW * cout);
    {
        Buf16 h16((size_t)HW * cin);
        sddev::rms_tok_bf16(x, HW, cin, g1, true, h16.get());
        DevBuf a((size_t)HW * cout);
        conv(h16.get(), H, W, 0, c1, nullptr, a.get());
        sddev::rms_tok_bf16(a.get(), HW, cout, g2, true, a16.get());
    }
    out = DevBuf((size_t)HW * cout);
    if (cin != cout) {
        DevBuf s((size_t)HW * cout);
        {
            Buf16 x16((size_t)HW * cin);
            sddev::to_bf16(x, x16.get(), (size_t)HW * cin);
            conv(x16.get(), H, W, 0, sc, nullptr, s.get());
        }
        conv(a16.get(), H, W, 0, c2, s.get(), out.get());
    } else {
        conv(a16.get(), H, W, 0, c2, x, out.get());
    }
    return true;
}

/* the single-head attention over the pixels: norm, the 1 x 1 qkv, the scaled dot product, proj, residual */
bool attention_block(const zimage::SafeTensors& st, const std::string& p, const float* x, int H, int W, int C, DevBuf& out) {
    const int HW = H * W;
    const uint16_t *g = nullptr, *wq = nullptr, *bq = nullptr, *wp = nullptr, *bp = nullptr;
    if (!bf(st, p + ".norm.gamma", C, g) || !bf(st, p + ".to_qkv.weight", (size_t)3 * C * C, wq) ||
        !bf(st, p + ".to_qkv.bias", (size_t)3 * C, bq) || !bf(st, p + ".proj.weight", (size_t)C * C, wp) ||
        !bf(st, p + ".proj.bias", (size_t)C, bp))
        return false;
    /* q, k, v: the three row blocks of to_qkv as 1 x 1 convolutions of the normalised input */
    DevBuf q((size_t)HW * C), k((size_t)HW * C), v((size_t)HW * C);
    {
        Buf16 n16((size_t)HW * C);
        sddev::rms_tok_bf16(x, HW, C, g, false, n16.get());
        float* qkv[3] = {q.get(), k.get(), v.get()};
        for (int i = 0; i < 3; ++i) {
            Conv ci;
            ci.W = wq + (size_t)i * C * C;
            ci.b = bq + (size_t)i * C;
            ci.cin = C;
            ci.cout = C;
            conv(n16.get(), H, W, 0, ci, nullptr, qkv[i]);
        }
    }
    DevBuf o((size_t)HW * C);
    sddev::attention_f32(q.get(), HW, k.get(), v.get(), HW, C, 1, o.get());
    Conv pj;
    pj.W = wp;
    pj.b = bp;
    pj.cin = C;
    pj.cout = C;
    Buf16 o16((size_t)HW * C);
    sddev::to_bf16(o.get(), o16.get(), (size_t)HW * C);
    out = DevBuf((size_t)HW * C);
    conv(o16.get(), H, W, 0, pj, x, out.get());
    return true;
}

}  // namespace

/* a decode between its pieces: the activation x and its size, the up block's input (its shortcut's source), the stages still to run */
struct Vae21Decode::State {
    explicit State(const zimage::SafeTensors& s) : st(s) {}
    const zimage::SafeTensors& st;
    DevBuf x, xin;
    int H = 0, W = 0, H0 = 0, W0 = 0;
    std::vector<std::function<bool()>> stages;
    size_t at = 0;
    bool finished = false;
};

Vae21Decode::Vae21Decode() = default;
Vae21Decode::~Vae21Decode() = default;
int Vae21Decode::stages() const { return (int)s_->stages.size(); }
int Vae21Decode::done() const { return (int)s_->at; }

std::unique_ptr<Vae21Decode> Vae21Decode::begin(const zimage::SafeTensors& st, const float* latent, int gh, int gw) {
    if (!sddev::enabled()) { fprintf(stderr, "qwenimage21 vae: no device\n"); return nullptr; }
    if (!latent || gh < 1 || gw < 1) { fprintf(stderr, "qwenimage21 vae: bad latent size\n"); return nullptr; }
    const int C0 = 64, H0 = gh, W0 = gw;
    std::unique_ptr<Vae21Decode> d(new Vae21Decode());
    d->s_.reset(new State(st));
    State& s = *d->s_;
    s.H0 = H0;
    s.W0 = W0;

    /* the input: the latent normalised (z * std + mean) and written token-major (the small host step: 64 x gh x gw values) */
    DevBuf z((size_t)H0 * W0 * C0);
    for (int c = 0; c < C0; ++c)
        for (int p = 0; p < H0 * W0; ++p) z.get()[(size_t)p * C0 + c] = latent[(size_t)c * H0 * W0 + p] * kStd[c] + kMean[c];

    /* post_quant_conv (the file's conv2, 1 x 1 x 1), then the decoder's conv_in (decoder.conv1, 3 x 3 of the frame, 64 -> 1152) */
    Conv pq, cin_conv;
    if (!load_conv(st, "conv2", C0, C0, 0, pq) || !load_conv(st, "decoder.conv1", C0, 1152, 1, cin_conv)) return nullptr;
    s.H = H0;
    s.W = W0;
    s.x = DevBuf((size_t)s.H * s.W * 1152);
    {
        Buf16 z16((size_t)H0 * W0 * C0), y16((size_t)H0 * W0 * C0);
        DevBuf y((size_t)H0 * W0 * C0);
        sddev::to_bf16(z.get(), z16.get(), (size_t)H0 * W0 * C0);
        conv(z16.get(), H0, W0, 0, pq, nullptr, y.get());
        sddev::to_bf16(y.get(), y16.get(), (size_t)H0 * W0 * C0);
        conv(y16.get(), s.H, s.W, 0, cin_conv, nullptr, s.x.get());
    }

    /* the middle: resnet, attention, resnet (gh x gw, 1152 channels) */
    State* p = &s;
    s.stages.push_back([p]() {
        DevBuf r;
        if (!resnet(p->st, "decoder.middle.0", p->x.get(), p->H, p->W, 1152, 1152, r)) return false;
        p->x = std::move(r);
        return true;
    });
    s.stages.push_back([p]() {
        DevBuf a;
        if (!attention_block(p->st, "decoder.middle.1", p->x.get(), p->H, p->W, 1152, a)) return false;
        p->x = std::move(a);
        return true;
    });
    s.stages.push_back([p]() {
        DevBuf r;
        if (!resnet(p->st, "decoder.middle.2", p->x.get(), p->H, p->W, 1152, 1152, r)) return false;
        p->x = std::move(r);
        return true;
    });

    /* the up blocks: (in, out, factor_t of the upsample: 2 temporal, 1 spatial, 0 none); each: three resnets, then (nearest 2x, 3 x 3
     * conv) plus the duplicate-upsample shortcut of the block's input */
    static const int blk_in[5] = {1152, 1152, 1152, 576, 288}, blk_out[5] = {1152, 1152, 576, 288, 144}, factor_t[5] = {2, 2, 2, 1, 0};
    for (int b = 0; b < 5; ++b) {
        const std::string base = "decoder.upsamples." + std::to_string(b) + ".upsamples.";
        for (int j = 0; j < 3; ++j)
            s.stages.push_back([p, base, b, j]() {
                if (j == 0) p->xin = std::move(p->x);  /* the block input (the shortcut's source) */
                DevBuf r;
                const int cin = j == 0 ? blk_in[b] : blk_out[b];
                if (!resnet(p->st, base + std::to_string(j), j == 0 ? p->xin.get() : p->x.get(), p->H, p->W, cin, blk_out[b], r)) return false;
                p->x = std::move(r);
                if (j == 2 && factor_t[b] == 0) p->xin = DevBuf();
                return true;
            });
        if (factor_t[b] == 0) continue;
        /* nearest 2x (read through by the patches), then the 3 x 3 conv of the upsampler (out -> out), plus the shortcut from the
         * block input */
        s.stages.push_back([p, base, b]() {
            const int oc = blk_out[b];
            Conv uc;
            if (!load_conv(p->st, base + "3.resample.1", oc, oc, 1, uc)) return false;
            Buf16 cur16((size_t)p->H * p->W * oc);
            sddev::to_bf16(p->x.get(), cur16.get(), (size_t)p->H * p->W * oc);
            p->x = DevBuf();
            DevBuf sc((size_t)4 * p->H * p->W * oc);
            sddev::dupup(p->xin.get(), p->H, p->W, blk_in[b], oc, factor_t[b], sc.get());
            p->xin = DevBuf();
            p->H *= 2;
            p->W *= 2;
            p->x = DevBuf((size_t)p->H * p->W * oc);
            conv(cur16.get(), p->H, p->W, 1, uc, sc.get(), p->x.get());
            return true;
        });
    }
    return d;
}

bool Vae21Decode::run(int n) {
    State& s = *s_;
    for (; n > 0 && s.at < s.stages.size(); --n, ++s.at)
        if (!s.stages[s.at]()) return false;
    return true;
}

bool Vae21Decode::finish(float* out) {
    State& s = *s_;
    if (!out || s.finished || s.at < s.stages.size()) return false;
    s.finished = true;
    const int H = s.H, W = s.W;
    /* the head: RMS norm (144), SiLU, the 3 x 3 conv to 4 channels */
    const uint16_t* gamma = nullptr;
    Conv head;
    if (!bf(s.st, "decoder.head.0.gamma", 144, gamma) || !load_conv(s.st, "decoder.head.2", 144, 4, 1, head)) return false;
    DevBuf o((size_t)H * W * 4);
    {
        Buf16 hn16((size_t)H * W * 144);
        sddev::rms_tok_bf16(s.x.get(), H * W, 144, gamma, true, hn16.get());
        s.x = DevBuf();
        conv(hn16.get(), H, W, 0, head, nullptr, o.get());
    }

    /* token-major [h][w][4] to channel-major [4][H][W], clamped */
    std::vector<float> tok((size_t)H * W * 4);
    std::memcpy(tok.data(), o.get(), sizeof(float) * tok.size());
    for (int c = 0; c < 4; ++c)
        for (int p = 0; p < H * W; ++p) out[(size_t)c * H * W + p] = std::min(1.0f, std::max(-1.0f, tok[(size_t)p * 4 + c]));
    return H == 16 * s.H0 && W == 16 * s.W0;
}

bool dev_vae21_decode(const zimage::SafeTensors& st, const float* latent, int gh, int gw, float* out) {
    if (!out) return false;
    std::unique_ptr<Vae21Decode> d = Vae21Decode::begin(st, latent, gh, gw);
    return d && d->run(d->stages()) && d->finish(out);
}

struct Vae21Encode::State {
    explicit State(const zimage::SafeTensors& s) : st(s) {}
    const zimage::SafeTensors& st;
    DevBuf x, xin, cur;
    int H = 0, W = 0;
    std::vector<std::function<bool()>> stages;
    size_t at = 0;
    bool finished = false;
};

Vae21Encode::Vae21Encode() = default;
Vae21Encode::~Vae21Encode() = default;
int Vae21Encode::stages() { return 17; }  /* (begin checks its list against it) */
int Vae21Encode::done() const { return (int)s_->at; }

std::unique_ptr<Vae21Encode> Vae21Encode::begin(const zimage::SafeTensors& st, const float* image, int H, int W) {
    if (!sddev::enabled()) { fprintf(stderr, "qwenimage21 vae: no device\n"); return nullptr; }
    if (!image || H < 16 || W < 16 || H % 16 || W % 16) {
        fprintf(stderr, "qwenimage21 vae: the image must be a multiple of 16\n");
        return nullptr;
    }
    std::unique_ptr<Vae21Encode> e(new Vae21Encode());
    e->s_.reset(new State(st));
    State& s = *e->s_;
    s.H = H;
    s.W = W;
    /* conv_in (encoder.conv1, 3 x 3 of the frame, 4 -> 96): the four input channels are too few for the patch route, so the
     * channel-major convolution of the image, then token-major */
    const uint16_t *w_in = nullptr, *b_in = nullptr;
    if (!bf(st, "encoder.conv1.weight", (size_t)96 * 4 * 9, w_in) || !bf(st, "encoder.conv1.bias", 96, b_in)) return nullptr;
    s.x = DevBuf((size_t)H * W * 96);
    {
        DevBuf img((size_t)4 * H * W);
        std::memcpy(img.get(), image, sizeof(float) * (size_t)4 * H * W);
        sddev::conv_in4_tok(img.get(), H, W, w_in, b_in, s.x.get());
    }
    /* the down blocks (in, out, factor_t of the shortcut; the last keeps the size): two resnets, then (blocks 0 to 3) the stride-2
     * convolution, plus the average-down shortcut of the block's input (the last block: its input itself). The temporal
     * downsamplers' time_conv does not run on the first (only) frame. */
    static const int blk_in[5] = {96, 96, 192, 384, 768}, blk_out[5] = {96, 192, 384, 768, 768}, factor_t[5] = {1, 2, 2, 2, 1};
    State* p = &s;
    for (int b = 0; b < 5; ++b) {
        const std::string base = "encoder.downsamples." + std::to_string(b) + ".downsamples.";
        for (int j = 0; j < 2; ++j)
            s.stages.push_back([p, base, b, j]() {
                if (j == 0) p->xin = std::move(p->x);  /* the block input (the shortcut's source) */
                DevBuf r;
                if (!resnet(p->st, base + std::to_string(j), j == 0 ? p->xin.get() : p->cur.get(), p->H, p->W,
                            j == 0 ? blk_in[b] : blk_out[b], blk_out[b], r))
                    return false;
                p->cur = std::move(r);
                if (j == 0 || b < 4) return true;
                /* the last block: its input itself (averaged down by 1) plus the resnets */
                const int oc = blk_out[b];
                p->x = DevBuf((size_t)p->H * p->W * oc);
                sddev::avgdown_tok(p->xin.get(), p->H, p->W, blk_in[b], oc, 1, 1, p->x.get());
                sddev::add(p->x.get(), p->cur.get(), (size_t)p->H * p->W * oc);
                p->xin = DevBuf();
                p->cur = DevBuf();
                return true;
            });
        if (b == 4) continue;
        /* the stride-2 convolution, plus the shortcut from the block input averaged down */
        s.stages.push_back([p, base, b]() {
            const int oc = blk_out[b];
            Conv dc;
            if (!load_conv(p->st, base + "2.resample.1", oc, oc, 1, dc)) return false;
            const int Ho = p->H / 2, Wo = p->W / 2;
            DevBuf sc((size_t)Ho * Wo * oc);
            sddev::avgdown_tok(p->xin.get(), Ho, Wo, blk_in[b], oc, factor_t[b], 2, sc.get());
            p->xin = DevBuf();
            Buf16 cur16((size_t)p->H * p->W * oc);
            sddev::to_bf16(p->cur.get(), cur16.get(), (size_t)p->H * p->W * oc);
            p->cur = DevBuf();
            p->H = Ho;
            p->W = Wo;
            p->x = DevBuf((size_t)p->H * p->W * oc);
            conv(cur16.get(), p->H, p->W, 2, dc, sc.get(), p->x.get());
            return true;
        });
    }
    /* the middle: resnet, attention, resnet (768 channels) */
    s.stages.push_back([p]() {
        DevBuf r;
        if (!resnet(p->st, "encoder.middle.0", p->x.get(), p->H, p->W, 768, 768, r)) return false;
        p->x = std::move(r);
        return true;
    });
    s.stages.push_back([p]() {
        DevBuf a;
        if (!attention_block(p->st, "encoder.middle.1", p->x.get(), p->H, p->W, 768, a)) return false;
        p->x = std::move(a);
        return true;
    });
    s.stages.push_back([p]() {
        DevBuf r;
        if (!resnet(p->st, "encoder.middle.2", p->x.get(), p->H, p->W, 768, 768, r)) return false;
        p->x = std::move(r);
        return true;
    });
    if ((int)s.stages.size() != stages()) {
        fprintf(stderr, "qwenimage21 vae: %zu encoder stages, want %d\n", s.stages.size(), stages());
        return nullptr;
    }
    return e;
}

bool Vae21Encode::run(int n) {
    State& s = *s_;
    for (; n > 0 && s.at < s.stages.size(); --n, ++s.at)
        if (!s.stages[s.at]()) return false;
    return true;
}

bool Vae21Encode::finish(float* latent) {
    State& s = *s_;
    if (!latent || s.finished || s.at < s.stages.size()) return false;
    s.finished = true;
    const int H = s.H, W = s.W;
    /* the head: RMS norm, SiLU, the 3 x 3 conv to 128 (the mean and the log-variance), then quant_conv (the file's conv1, 1 x 1) */
    const uint16_t* gamma = nullptr;
    Conv head, qc;
    if (!bf(s.st, "encoder.head.0.gamma", 768, gamma) || !load_conv(s.st, "encoder.head.2", 768, 128, 1, head) ||
        !load_conv(s.st, "conv1", 128, 128, 0, qc))
        return false;
    DevBuf h((size_t)H * W * 128), q((size_t)H * W * 128);
    {
        Buf16 n16((size_t)H * W * 768), h16((size_t)H * W * 128);
        sddev::rms_tok_bf16(s.x.get(), H * W, 768, gamma, true, n16.get());
        s.x = DevBuf();
        conv(n16.get(), H, W, 0, head, nullptr, h.get());
        sddev::to_bf16(h.get(), h16.get(), (size_t)H * W * 128);
        conv(h16.get(), H, W, 0, qc, nullptr, q.get());
    }
    /* the mean (the first 64 channels: the distribution's mode), normalised ((z - mean) / std), token-major: the packed latent */
    for (int p = 0; p < H * W; ++p)
        for (int c = 0; c < 64; ++c) latent[(size_t)p * 64 + c] = (q.get()[(size_t)p * 128 + c] - kMean[c]) / kStd[c];
    return true;
}

bool dev_vae21_encode(const zimage::SafeTensors& st, const float* image, int H, int W, float* latent) {
    if (!latent) return false;
    std::unique_ptr<Vae21Encode> e = Vae21Encode::begin(st, image, H, W);
    return e && e->run(e->stages()) && e->finish(latent);
}

}  // namespace qwenimage21
