/* FLUX.2 klein 4B's transformer on the device: see flux2_dit.h. The formulas are diffusers' Flux2Transformer2DModel (transformer_flux2.py):
 * the timestep embedding and the modulations (linear of silu(temb)), the joint double-stream blocks (LayerNorm and AdaLN, joint
 * attention over [text; image] with per-head RMS norms and RoPE, SwiGLU feed-forwards, gated residuals), the single-stream blocks on
 * the joint stream (one projection of q, k, v and the SwiGLU's input, one output projection of [attention | SwiGLU]), and the output's
 * AdaLN and projection. The klein checkpoint has no biases. The streams of the text and the image are two parts of one buffer (the
 * text rows first), so the joint attention and the single blocks work on it in place. */
#include "flux2_dit.h"

#include "sd_device.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace flux2 {

namespace {

const int D = 3072, H = 24, HD = 128, MLP = 9216, NDB = 5, NSB = 20, CTX = 7680, IN = 128, TEMB = 256, PAIRS = 64;
const float EPS = 1e-6f;       /* the blocks' and the attention's (diffusers' eps = 1e-6) */
const double THETA = 2000.0;   /* rope_theta */

/* a device buffer of floats (shared memory), released at its end; movable */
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
    size_t size() const { return n_; }

private:
    void reset() { if (p_) sddev::release(p_, sizeof(float) * n_); p_ = nullptr; n_ = 0; }
    float* p_ = nullptr;
    size_t n_ = 0;
};

/* a BF16 tensor by name (in place), of the expected shape */
bool bf16(const zimage::SafeTensors& st, const std::string& name, std::vector<size_t> shape, const uint16_t*& p) {
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, p, s) || s != shape) {
        fprintf(stderr, "flux2 dit: %s is missing or not the expected shape\n", name.c_str());
        return false;
    }
    return true;
}

/* the double-stream block's weights: the joint attention's (text: the add_ projections), the feed-forwards' (the linear_in is one
 * [2 * MLP][D] tensor: its first MLP rows are the SwiGLU gate, the rest the value) */
struct Double {
    const uint16_t *wq, *wk, *wv, *waq, *wak, *wav, *wo, *woadd, *nq, *nk, *naq, *nak, *ffin, *ffo, *cffin, *cffo;
};
/* the single-stream block's: the fused projection [3 D + 2 MLP][D] (q, k, v, then the SwiGLU's gate and value) and the output
 * [D][D + MLP] */
struct Single {
    const uint16_t *wqkvm, *wo, *nq, *nk;
};
struct Weights {
    const uint16_t *x_emb, *ctx_emb, *t1, *t2, *mod_img, *mod_txt, *mod_single, *norm_out, *proj_out;
    Double dbl[NDB];
    Single sgl[NSB];
};

bool load(const zimage::SafeTensors& st, Weights& W) {
    if (!bf16(st, "x_embedder.weight", {(size_t)D, (size_t)IN}, W.x_emb) ||
        !bf16(st, "context_embedder.weight", {(size_t)D, (size_t)CTX}, W.ctx_emb) ||
        !bf16(st, "time_guidance_embed.timestep_embedder.linear_1.weight", {(size_t)D, (size_t)TEMB}, W.t1) ||
        !bf16(st, "time_guidance_embed.timestep_embedder.linear_2.weight", {(size_t)D, (size_t)D}, W.t2) ||
        !bf16(st, "double_stream_modulation_img.linear.weight", {(size_t)6 * D, (size_t)D}, W.mod_img) ||
        !bf16(st, "double_stream_modulation_txt.linear.weight", {(size_t)6 * D, (size_t)D}, W.mod_txt) ||
        !bf16(st, "single_stream_modulation.linear.weight", {(size_t)3 * D, (size_t)D}, W.mod_single) ||
        !bf16(st, "norm_out.linear.weight", {(size_t)2 * D, (size_t)D}, W.norm_out) ||
        !bf16(st, "proj_out.weight", {(size_t)IN, (size_t)D}, W.proj_out))
        return false;
    for (int i = 0; i < NDB; ++i) {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        Double& b = W.dbl[i];
        const std::vector<size_t> dd = {(size_t)D, (size_t)D};
        if (!bf16(st, p + "attn.to_q.weight", dd, b.wq) || !bf16(st, p + "attn.to_k.weight", dd, b.wk) ||
            !bf16(st, p + "attn.to_v.weight", dd, b.wv) || !bf16(st, p + "attn.add_q_proj.weight", dd, b.waq) ||
            !bf16(st, p + "attn.add_k_proj.weight", dd, b.wak) || !bf16(st, p + "attn.add_v_proj.weight", dd, b.wav) ||
            !bf16(st, p + "attn.to_out.0.weight", dd, b.wo) || !bf16(st, p + "attn.to_add_out.weight", dd, b.woadd) ||
            !bf16(st, p + "attn.norm_q.weight", {(size_t)HD}, b.nq) || !bf16(st, p + "attn.norm_k.weight", {(size_t)HD}, b.nk) ||
            !bf16(st, p + "attn.norm_added_q.weight", {(size_t)HD}, b.naq) ||
            !bf16(st, p + "attn.norm_added_k.weight", {(size_t)HD}, b.nak) ||
            !bf16(st, p + "ff.linear_in.weight", {(size_t)2 * MLP, (size_t)D}, b.ffin) ||
            !bf16(st, p + "ff.linear_out.weight", {(size_t)D, (size_t)MLP}, b.ffo) ||
            !bf16(st, p + "ff_context.linear_in.weight", {(size_t)2 * MLP, (size_t)D}, b.cffin) ||
            !bf16(st, p + "ff_context.linear_out.weight", {(size_t)D, (size_t)MLP}, b.cffo))
            return false;
    }
    for (int i = 0; i < NSB; ++i) {
        const std::string p = "single_transformer_blocks." + std::to_string(i) + ".";
        Single& s = W.sgl[i];
        if (!bf16(st, p + "attn.to_qkv_mlp_proj.weight", {(size_t)(3 * D + 2 * MLP), (size_t)D}, s.wqkvm) ||
            !bf16(st, p + "attn.to_out.weight", {(size_t)D, (size_t)(D + MLP)}, s.wo) ||
            !bf16(st, p + "attn.norm_q.weight", {(size_t)HD}, s.nq) || !bf16(st, p + "attn.norm_k.weight", {(size_t)HD}, s.nk))
            return false;
    }
    return true;
}

/* y[T][out] = x[T][in] W^T on the BF16 weight W [out][in] (the tensor-core products; the input rounded to BF16) */
void lin(const float* x, int T, const uint16_t* W, int in, int out, const float* zeros, float* y) {
    sddev::linear_bf16(x, T, W, in, out, zeros, y);
}

void copy_out(const float* src, size_t n, std::vector<float>* dst) {
    if (dst) dst->assign(src, src + n);
}

/* the feed-forward of one stream: x += gate * linear_out(SwiGLU(linear_in(affine(LayerNorm(x))))) over n rows */
void feed_forward(float* x, int n, const float* sc, const float* sh, const float* gate, const uint16_t* win, const uint16_t* wout,
                  const float* zeros, std::vector<float>* tap = nullptr) {
    DevBuf xn((size_t)n * D);
    sddev::layer_norm_plain(x, n, D, EPS, xn.get());
    sddev::affine(xn.get(), n, D, sc, sh);
    DevBuf ha((size_t)n * MLP), hb((size_t)n * MLP), g((size_t)n * MLP), fo((size_t)n * D);
    lin(xn.get(), n, win, D, MLP, zeros, ha.get());                                  /* the gate: the first MLP rows */
    lin(xn.get(), n, win + (size_t)MLP * D, D, MLP, zeros, hb.get());               /* the value: the rest */
    sddev::swiglu(ha.get(), hb.get(), g.get(), (size_t)n * MLP);
    lin(g.get(), n, wout, MLP, D, zeros, fo.get());
    if (tap) copy_out(fo.get(), (size_t)n * D, tap);
    sddev::gate_add(x, n, D, gate, fo.get());
}

/* the RoPE table [S][64][2] = (cos, sin) per token and pair: the four 32-dimensional axes of the position ids (the text's (0, 0, 0,
 * l), the image's (0, i, j, 0)) with 16 frequencies theta^(-2k/32) each */
void rope_table(int T, int h, int w, float* fr) {
    const int S = T + h * w;
    for (int s = 0; s < S; ++s) {
        double pos[4] = {0, 0, 0, 0};
        if (s < T) {
            pos[3] = s;
        } else {
            pos[1] = (s - T) / w;
            pos[2] = (s - T) % w;
        }
        for (int p = 0; p < PAIRS; ++p) {
            const int a = p / 16, k = p % 16;
            const double ang = pos[a] * std::pow(THETA, -2.0 * k / 32.0);
            fr[((size_t)s * PAIRS + p) * 2] = (float)std::cos(ang);
            fr[((size_t)s * PAIRS + p) * 2 + 1] = (float)std::sin(ang);
        }
    }
}

}  // namespace

bool dev_dit(const zimage::SafeTensors& st, const float* text, int T, const float* packed, int h, int w, float t, float* out,
             Taps* taps) {
    if (!sddev::enabled()) { fprintf(stderr, "flux2 dit: no device\n"); return false; }
    if (!text || !packed || !out || T < 1 || h < 1 || w < 1) return false;
    const int N = h * w, S = T + N;
    Weights W;
    if (!load(st, W)) return false;
    DevBuf zeros((size_t)(3 * D + 2 * MLP), true);  /* the bias of every linear layer: none (zeros) */

    /* the inputs in shared memory: the packed latent's tokens [N][128] and the conditioning [T][7680] */
    DevBuf pk((size_t)IN * N), tok((size_t)N * IN), txt_in((size_t)T * CTX);
    std::memcpy(pk.get(), packed, sizeof(float) * (size_t)IN * N);
    sddev::to_tokens(pk.get(), IN, N, tok.get());
    std::memcpy(txt_in.get(), text, sizeof(float) * (size_t)T * CTX);

    /* the timestep embedding: [cos, sin] of 1000 t times 10000^(-i / 128) (flip_sin_to_cos), then two linears with a SiLU */
    DevBuf te((size_t)TEMB);
    for (int i = 0; i < TEMB / 2; ++i) {
        const double arg = 1000.0 * (double)t * std::exp(-std::log(10000.0) * i / (TEMB / 2));
        te.get()[i] = (float)std::cos(arg);
        te.get()[TEMB / 2 + i] = (float)std::sin(arg);
    }
    DevBuf t1((size_t)D), temb((size_t)D), st_((size_t)D);
    lin(te.get(), 1, W.t1, TEMB, D, zeros.get(), t1.get());
    sddev::silu(t1.get(), D);
    lin(t1.get(), 1, W.t2, D, D, zeros.get(), temb.get());
    std::memcpy(st_.get(), temb.get(), sizeof(float) * D);
    sddev::silu(st_.get(), D);  /* the modulations are linear layers of silu(temb) */
    DevBuf mod_i((size_t)6 * D), mod_t((size_t)6 * D), mod_s((size_t)3 * D), mod_o((size_t)2 * D);
    lin(st_.get(), 1, W.mod_img, D, 6 * D, zeros.get(), mod_i.get());
    lin(st_.get(), 1, W.mod_txt, D, 6 * D, zeros.get(), mod_t.get());
    lin(st_.get(), 1, W.mod_single, D, 3 * D, zeros.get(), mod_s.get());
    lin(st_.get(), 1, W.norm_out, D, 2 * D, zeros.get(), mod_o.get());

    /* the joint stream: the text rows, then the image rows, in one buffer */
    DevBuf joint((size_t)S * D);
    float* txt = joint.get();
    float* img = joint.get() + (size_t)T * D;
    lin(txt_in.get(), T, W.ctx_emb, CTX, D, zeros.get(), txt);
    lin(tok.get(), N, W.x_emb, IN, D, zeros.get(), img);
    DevBuf fr((size_t)S * PAIRS * 2);
    rope_table(T, h, w, fr.get());
    if (taps) {
        copy_out(img, (size_t)N * D, &taps->img_embed);
        copy_out(txt, (size_t)T * D, &taps->txt_embed);
        copy_out(temb.get(), D, &taps->temb);
    }

    /* the double-stream blocks */
    const float *mi = mod_i.get(), *mt = mod_t.get();
    for (int l = 0; l < NDB; ++l) {
        const Double& b = W.dbl[l];
        /* the chunks: (shift, scale, gate) of the attention, then of the feed-forward */
        const float *sh_a = mi, *sc_a = mi + D, *g_a = mi + 2 * D, *sh_f = mi + 3 * D, *sc_f = mi + 4 * D, *g_f = mi + 5 * D;
        const float *csh_a = mt, *csc_a = mt + D, *cg_a = mt + 2 * D, *csh_f = mt + 3 * D, *csc_f = mt + 4 * D, *cg_f = mt + 5 * D;
        DevBuf xn((size_t)N * D), cn((size_t)T * D);
        sddev::layer_norm_plain(img, N, D, EPS, xn.get());
        sddev::affine(xn.get(), N, D, sc_a, sh_a);
        sddev::layer_norm_plain(txt, T, D, EPS, cn.get());
        sddev::affine(cn.get(), T, D, csc_a, csh_a);
        DevBuf Q((size_t)S * D), K((size_t)S * D), V((size_t)S * D);
        lin(cn.get(), T, b.waq, D, D, zeros.get(), Q.get());
        lin(xn.get(), N, b.wq, D, D, zeros.get(), Q.get() + (size_t)T * D);
        lin(cn.get(), T, b.wak, D, D, zeros.get(), K.get());
        lin(xn.get(), N, b.wk, D, D, zeros.get(), K.get() + (size_t)T * D);
        lin(cn.get(), T, b.wav, D, D, zeros.get(), V.get());
        lin(xn.get(), N, b.wv, D, D, zeros.get(), V.get() + (size_t)T * D);
        sddev::rms_norm(Q.get(), T * H, HD, b.naq, EPS, Q.get());
        sddev::rms_norm(Q.get() + (size_t)T * D, N * H, HD, b.nq, EPS, Q.get() + (size_t)T * D);
        sddev::rms_norm(K.get(), T * H, HD, b.nak, EPS, K.get());
        sddev::rms_norm(K.get() + (size_t)T * D, N * H, HD, b.nk, EPS, K.get() + (size_t)T * D);
        sddev::rope(Q.get(), S, H, fr.get());
        sddev::rope(K.get(), S, H, fr.get());
        DevBuf A((size_t)S * D);
        sddev::attention_f32(Q.get(), S, K.get(), V.get(), S, D, H, A.get());
        DevBuf ao((size_t)N * D), at((size_t)T * D);
        lin(A.get() + (size_t)T * D, N, b.wo, D, D, zeros.get(), ao.get());
        if (taps && l == 0) copy_out(ao.get(), (size_t)N * D, &taps->dbl0_attn);
        lin(A.get(), T, b.woadd, D, D, zeros.get(), at.get());
        sddev::gate_add(img, N, D, g_a, ao.get());
        sddev::gate_add(txt, T, D, cg_a, at.get());
        feed_forward(img, N, sc_f, sh_f, g_f, b.ffin, b.ffo, zeros.get(), taps && l == 0 ? &taps->dbl0_ff : nullptr);
        feed_forward(txt, T, csc_f, csh_f, cg_f, b.cffin, b.cffo, zeros.get());
        if (taps && l == 0) {
            copy_out(img, (size_t)N * D, &taps->dbl0_img);
            copy_out(txt, (size_t)T * D, &taps->dbl0_txt);
        }
    }
    if (taps) {
        copy_out(img, (size_t)N * D, &taps->dblN_img);
        copy_out(txt, (size_t)T * D, &taps->dblN_txt);
    }

    /* the single-stream blocks on the joint stream */
    for (int l = 0; l < NSB; ++l) {
        const Single& s = W.sgl[l];
        const float *sh = mod_s.get(), *sc = mod_s.get() + D, *g = mod_s.get() + 2 * D;
        DevBuf xn((size_t)S * D);
        sddev::layer_norm_plain(joint.get(), S, D, EPS, xn.get());
        sddev::affine(xn.get(), S, D, sc, sh);
        /* the fused projection's rows: q [0, D), k [D, 2D), v [2D, 3D), the SwiGLU's gate [3D, 3D + MLP), its value after */
        const uint16_t* wq = s.wqkvm;
        const uint16_t* wk = s.wqkvm + (size_t)D * D;
        const uint16_t* wv = s.wqkvm + (size_t)2 * D * D;
        const uint16_t* wga = s.wqkvm + (size_t)3 * D * D;
        const uint16_t* wgu = s.wqkvm + (size_t)(3 * D + MLP) * D;
        DevBuf Q((size_t)S * D), K((size_t)S * D), V((size_t)S * D), ga((size_t)S * MLP), gu((size_t)S * MLP), g2((size_t)S * MLP);
        lin(xn.get(), S, wq, D, D, zeros.get(), Q.get());
        lin(xn.get(), S, wk, D, D, zeros.get(), K.get());
        lin(xn.get(), S, wv, D, D, zeros.get(), V.get());
        lin(xn.get(), S, wga, D, MLP, zeros.get(), ga.get());
        lin(xn.get(), S, wgu, D, MLP, zeros.get(), gu.get());
        sddev::swiglu(ga.get(), gu.get(), g2.get(), (size_t)S * MLP);
        sddev::rms_norm(Q.get(), S * H, HD, s.nq, EPS, Q.get());
        sddev::rms_norm(K.get(), S * H, HD, s.nk, EPS, K.get());
        sddev::rope(Q.get(), S, H, fr.get());
        sddev::rope(K.get(), S, H, fr.get());
        DevBuf A((size_t)S * D);
        sddev::attention_f32(Q.get(), S, K.get(), V.get(), S, D, H, A.get());
        DevBuf cat((size_t)S * (D + MLP)), o((size_t)S * D);
        sddev::concat2_rows(cat.get(), A.get(), D, g2.get(), MLP, S);
        lin(cat.get(), S, s.wo, D + MLP, D, zeros.get(), o.get());
        sddev::gate_add(joint.get(), S, D, g, o.get());
        if (taps && l == 0) copy_out(joint.get(), (size_t)S * D, &taps->sgl0);
    }
    if (taps) copy_out(joint.get(), (size_t)S * D, &taps->sglN);

    /* the output: AdaLN (scale, shift = the two halves of the linear of silu(temb)), then the projection to the 128 channels */
    const float *sc_o = mod_o.get(), *sh_o = mod_o.get() + D;
    DevBuf nf((size_t)N * D), pr((size_t)N * IN), outd((size_t)IN * N);
    sddev::layer_norm_plain(img, N, D, EPS, nf.get());
    sddev::affine(nf.get(), N, D, sc_o, sh_o);
    if (taps) copy_out(nf.get(), (size_t)N * D, &taps->norm_out);
    lin(nf.get(), N, W.proj_out, D, IN, zeros.get(), pr.get());
    sddev::to_chw(pr.get(), IN, N, outd.get());
    std::memcpy(out, outd.get(), sizeof(float) * (size_t)IN * N);
    return true;
}

}  // namespace flux2
