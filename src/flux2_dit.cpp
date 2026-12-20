/* FLUX.2's transformer on the device: see flux2_dit.h. The formulas are diffusers' Flux2Transformer2DModel (transformer_flux2.py):
 * the timestep (and guidance) embedding and the modulations (linear of silu(temb)), the joint double-stream blocks (LayerNorm and
 * AdaLN, joint attention over [text; image] with per-head RMS norms and RoPE, SwiGLU feed-forwards, gated residuals), the
 * single-stream blocks on the joint stream (one projection of q, k, v and the SwiGLU's input, one output projection of [attention |
 * SwiGLU]), and the output's AdaLN and projection. The BFL layout (dev, klein 9B; diffusers' converter maps it to the same blocks):
 * the fused qkv rows are q, k, v; the output AdaLN's halves are (shift, scale). Each linear is read as its file stores it, by its
 * tensor's dtype: BF16, E4M3 with a per-tensor scale, or NVFP4 (packed codes, E4M3 block scales, a per-tensor scale). The streams of
 * the text and the image are two parts of one buffer (the text rows first), so the joint attention and the single blocks work on it
 * in place. */
#include "flux2_dit.h"
#include "flux2_lora.h"

#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace flux2 {

namespace {

const int IN = 128, TEMB = 256, PAIRS = 64, HDIM = 128;
const float EPS = 1e-6f;       /* the blocks' and the attention's (diffusers' eps = 1e-6) */
const double THETA = 2000.0;   /* rope_theta */

/* a device buffer of floats (shared memory), released at its end; movable */
class DevBuf {
public:
    DevBuf() = default;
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

/* the dimensions of a checkpoint, read from its tensors' names and shapes. bfl: BFL's names (the fused qkv, single_blocks, the
 * SwiGLU feed-forwards: dev and klein 9B); guidance: the file has the guidance embedding (dev; klein is distilled without it) */
struct Cfg {
    int D = 0, H = 0, MLP = 0, CTX = 0, NDB = 0, NSB = 0;
    bool bfl = false, guidance = false;
};

/* how a linear's weight is stored: BF16 bits, E4M3 bytes with a per-tensor scale, or NVFP4 (packed E2M1 codes, E4M3 block scales, an
 * F32 per-tensor scale) */
enum class Q { BF16, F8, FP4 };

/* a linear layer's weight [out][in] in place (see Q) */
struct Lin {
    Q q = Q::BF16;
    const void* w = nullptr;      /* BF16 bits [out][in], E4M3 bytes [out][in], or the packed E2M1 codes [out][in / 2] */
    const uint8_t* bs = nullptr;  /* NVFP4: the E4M3 block scales [out][in / 16], in the checkpoint's blocked order (see sd_gpu.hip) */
    float scale = 1.f;            /* E4M3: the per-tensor scale (value = fp8 * scale); NVFP4: the F32 per-tensor scale (weight_scale_2) */
    bool split = false;           /* BF16: the input in two BF16 parts (sddev::linear_bf16_split), set by load for an all-BF16 model */
    LoraAdapter ad;               /* a LoRA on this layer (A null: none); its piece's rows of the adapter's B (see attach_lora) */
};

/* the layer's rows from row0 on, each with `in` columns (a slice of a fused tensor: q, k, v; the SwiGLU's gate and value). An NVFP4
 * slice starts on a 128-row band (every fused tensor's slices do: the widths are multiples of 128): the block scales are stored in
 * 128-row bands of 512-byte tiles (sd_gpu.hip), so the band's offset is whole tiles */
Lin rows(const Lin& L, size_t row0, size_t in) {
    Lin r = L;
    switch (L.q) {
        case Q::BF16: r.w = static_cast<const uint16_t*>(L.w) + row0 * in; break;
        case Q::F8: r.w = static_cast<const uint8_t*>(L.w) + row0 * in; break;
        case Q::FP4: {
            r.w = static_cast<const uint8_t*>(L.w) + row0 * (in / 2);
            const size_t tile_cols = (in / 16 + 3) / 4;
            r.bs = L.bs + (row0 / 128) * tile_cols * 512;
            break;
        }
    }
    return r;
}

/* the joint and single attention: the flash kernel with K, V and P in two BF16 parts (sddev::attention_split) for a model whose linears
 * are all BF16 (Weights::split), else the flash kernel with one part each (sddev::attention) */
void attend(bool split, const float* q, int S, const float* k, const float* v, int D, int H, float* out) {
    if (split && D / H == 128) sddev::attention_split(q, S, k, v, S, D, H, out);
    else sddev::attention(q, S, k, v, S, D, H, out);
}

/* y[T][out] = x[T][in] W^T: the BF16 product (the input rounded to BF16: the tensor cores; in two parts when the layer's model is
 * all BF16, see Lin::split), or the E4M3 or NVFP4 product with the scale (the activations in FP32); zeros: at least out zeros (the
 * bias of the BF16 product) */
void apply_product(const float* x, int T, const Lin& L, int in, int out, const float* zeros, float* y) {
    switch (L.q) {
        case Q::BF16:
            if (L.split)
                sddev::linear_bf16_split(x, T, static_cast<const uint16_t*>(L.w), in, out, zeros, y);
            else
                sddev::linear_bf16(x, T, static_cast<const uint16_t*>(L.w), in, out, zeros, y);
            break;
        case Q::F8: sddev::linear_f8_mx(x, T, static_cast<const uint8_t*>(L.w), L.scale, in, out, nullptr, 0, y); break;
        case Q::FP4: sddev::linear_fp4_mx(x, T, static_cast<const uint8_t*>(L.w), L.bs, L.scale, in, out, nullptr, 0, y); break;
    }
}

/* y = the layer's product, then its LoRA's delta (if any: the scratch is per call) */
void apply(const float* x, int T, const Lin& L, int in, int out, const float* zeros, float* y) {
    apply_product(x, T, L, in, out, zeros, y);
    if (!L.ad.A) return;
    DevBuf ta((size_t)T * L.ad.r), tb((size_t)T * out);
    lora_delta(x, T, in, L.ad, zeros, ta.get(), tb.get(), y);
}

/* a BF16 tensor by name (in place), of the expected shape */
bool bf16(const zimage::SafeTensors& st, const std::string& name, std::vector<size_t> shape, const uint16_t*& p) {
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, p, s) || s != shape) {
        fprintf(stderr, "flux2 dit: %s is missing or not the expected shape\n", name.c_str());
        return false;
    }
    return true;
}

/* an F32 scalar tensor by name */
bool f32_scalar(const zimage::SafeTensors& st, const std::string& name, float& v) {
    const float* p = nullptr;
    std::vector<size_t> s;
    if (!st.f32_in_place(name, p, s) || !(s.empty() || (s.size() == 1 && s[0] == 1))) {
        fprintf(stderr, "flux2 dit: %s is missing or not a scalar\n", name.c_str());
        return false;
    }
    v = p[0];
    return true;
}

/* a linear layer by its weight's tensor name (base + ".weight"): the dtype decides the layout, the shape must be [out][in] (NVFP4:
 * [out][in / 2] packed, with base.weight_scale [out][in / 16] and base.weight_scale_2) */
bool lin(const zimage::SafeTensors& st, const std::string& wname, size_t out, size_t in, Lin& L) {
    std::string dt;
    std::vector<size_t> s;
    if (!st.info(wname, dt, s)) { fprintf(stderr, "flux2 dit: %s is missing\n", wname.c_str()); return false; }
    const std::string base = wname.substr(0, wname.size() - std::string(".weight").size());
    if (dt == "BF16") {
        const uint16_t* p = nullptr;
        if (!bf16(st, wname, {out, in}, p)) return false;
        L = Lin();
        L.q = Q::BF16;
        L.w = p;
        return true;
    }
    if (dt == "F8_E4M3") {
        const uint8_t* p = nullptr;
        if (!st.fp8_in_place(wname, p, s) || s != std::vector<size_t>{out, in}) {
            fprintf(stderr, "flux2 dit: %s is not the expected E4M3 shape\n", wname.c_str());
            return false;
        }
        float sc = 1.f;
        if (!f32_scalar(st, base + ".weight_scale", sc)) return false;
        L = Lin();
        L.q = Q::F8;
        L.w = p;
        L.scale = sc;
        return true;
    }
    if (dt == "U8") {
        const uint8_t* p = nullptr;
        if (in % 16 != 0 || !st.u8_in_place(wname, p, s) || s != std::vector<size_t>{out, in / 2}) {
            fprintf(stderr, "flux2 dit: %s is not the expected NVFP4 shape\n", wname.c_str());
            return false;
        }
        const uint8_t* bs = nullptr;
        std::vector<size_t> bss;
        if (!st.fp8_in_place(base + ".weight_scale", bs, bss) || bss != std::vector<size_t>{out, in / 16}) {
            fprintf(stderr, "flux2 dit: %s.weight_scale is missing or not [out][in / 16]\n", base.c_str());
            return false;
        }
        float s2 = 1.f;
        if (!f32_scalar(st, base + ".weight_scale_2", s2)) return false;
        L = Lin();
        L.q = Q::FP4;
        L.w = p;
        L.bs = bs;
        L.scale = s2;
        return true;
    }
    fprintf(stderr, "flux2 dit: %s is %s, not a BF16, E4M3 or NVFP4 linear\n", wname.c_str(), dt.c_str());
    return false;
}

/* the double-stream block's weights: the joint attention's (text: the add_ projections), the feed-forwards' (linear_in is [2 MLP][D]:
 * its first MLP rows are the SwiGLU gate, the rest the value) */
struct DoubleW {
    Lin wq, wk, wv, waq, wak, wav, wo, woadd, ffin, ffo, cffin, cffo;
    const uint16_t *nq = nullptr, *nk = nullptr, *naq = nullptr, *nak = nullptr;
};
/* the single-stream block's: the projections of q, k, v and the SwiGLU's gate and value (rows of the fused [3 D + 2 MLP][D]), and the
 * output [D][D + MLP] */
struct SingleW {
    Lin wq, wk, wv, wga, wgu, wo;
    const uint16_t *nq = nullptr, *nk = nullptr;
};
struct Weights {
    Lin x_emb, ctx_emb, t1, t2, g1, g2, mod_img, mod_txt, mod_single, norm_out, proj_out;
    std::vector<DoubleW> dbl;
    std::vector<SingleW> sgl;
    bool split = false;  /* every linear is BF16: the BF16 products in two parts, and the attention's (load) */
};

/* the checkpoint's dimensions: klein (diffusers' names) or the BFL layout (dev, klein 9B); false if the file is neither */
bool read_cfg(const zimage::SafeTensors& st, Cfg& c) {
    c = Cfg();
    c.bfl = st.has("single_blocks.0.linear1.weight");
    c.guidance = st.has("guidance_in.in_layer.weight");
    std::string dt;
    std::vector<size_t> s;
    if (c.bfl) {
        if (!st.info("img_in.weight", dt, s) || s.size() != 2) return false;
        c.D = (int)s[0];
        if (!st.info("txt_in.weight", dt, s) || s.size() != 2) return false;
        c.CTX = (int)s[1] * (dt == "U8" ? 2 : 1);  /* packed NVFP4 stores two inputs per byte */
        if (!st.info("double_blocks.0.img_mlp.0.weight", dt, s) || s.size() != 2) return false;
        c.MLP = (int)(s[0] / 2);
        for (int i = 0; st.has("double_blocks." + std::to_string(i) + ".img_attn.qkv.weight"); ++i) c.NDB = i + 1;
        for (int i = 0; st.has("single_blocks." + std::to_string(i) + ".linear1.weight"); ++i) c.NSB = i + 1;
    } else {
        if (!st.info("x_embedder.weight", dt, s) || s.size() != 2) return false;
        c.D = (int)s[0];
        if (!st.info("context_embedder.weight", dt, s) || s.size() != 2) return false;
        c.CTX = (int)s[1];
        if (!st.info("transformer_blocks.0.ff.linear_in.weight", dt, s) || s.size() != 2) return false;
        c.MLP = (int)(s[0] / 2);
        for (int i = 0; st.has("transformer_blocks." + std::to_string(i) + ".attn.to_q.weight"); ++i) c.NDB = i + 1;
        for (int i = 0; st.has("single_transformer_blocks." + std::to_string(i) + ".attn.to_qkv_mlp_proj.weight"); ++i) c.NSB = i + 1;
    }
    if (c.D <= 0 || c.D % HDIM != 0 || c.MLP <= 0 || c.CTX <= 0 || c.NDB < 1 || c.NSB < 1) return false;
    c.H = c.D / HDIM;
    return true;
}

/* a single block's fused [3 D + 2 MLP][D] linear, split into its rows (q, k, v, the gate, the value) */
void split_single(const Lin& qkvm, int D, int MLP, SingleW& s) {
    const size_t d = (size_t)D, m = (size_t)MLP;
    s.wq = rows(qkvm, 0, d);
    s.wk = rows(qkvm, d, d);
    s.wv = rows(qkvm, 2 * d, d);
    s.wga = rows(qkvm, 3 * d, d);
    s.wgu = rows(qkvm, 3 * d + m, d);
}

bool load_klein(const zimage::SafeTensors& st, const Cfg& c, Weights& W) {
    const size_t D = c.D, MLP = c.MLP, CTX = c.CTX;
    if (!lin(st, "x_embedder.weight", D, IN, W.x_emb) || !lin(st, "context_embedder.weight", D, CTX, W.ctx_emb) ||
        !lin(st, "time_guidance_embed.timestep_embedder.linear_1.weight", D, TEMB, W.t1) ||
        !lin(st, "time_guidance_embed.timestep_embedder.linear_2.weight", D, D, W.t2) ||
        !lin(st, "double_stream_modulation_img.linear.weight", 6 * D, D, W.mod_img) ||
        !lin(st, "double_stream_modulation_txt.linear.weight", 6 * D, D, W.mod_txt) ||
        !lin(st, "single_stream_modulation.linear.weight", 3 * D, D, W.mod_single) ||
        !lin(st, "norm_out.linear.weight", 2 * D, D, W.norm_out) || !lin(st, "proj_out.weight", IN, D, W.proj_out))
        return false;
    W.dbl.resize(c.NDB);
    W.sgl.resize(c.NSB);
    for (int i = 0; i < c.NDB; ++i) {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        DoubleW& b = W.dbl[i];
        if (!lin(st, p + "attn.to_q.weight", D, D, b.wq) || !lin(st, p + "attn.to_k.weight", D, D, b.wk) ||
            !lin(st, p + "attn.to_v.weight", D, D, b.wv) || !lin(st, p + "attn.add_q_proj.weight", D, D, b.waq) ||
            !lin(st, p + "attn.add_k_proj.weight", D, D, b.wak) || !lin(st, p + "attn.add_v_proj.weight", D, D, b.wav) ||
            !lin(st, p + "attn.to_out.0.weight", D, D, b.wo) || !lin(st, p + "attn.to_add_out.weight", D, D, b.woadd) ||
            !lin(st, p + "ff.linear_in.weight", 2 * MLP, D, b.ffin) || !lin(st, p + "ff.linear_out.weight", D, MLP, b.ffo) ||
            !lin(st, p + "ff_context.linear_in.weight", 2 * MLP, D, b.cffin) ||
            !lin(st, p + "ff_context.linear_out.weight", D, MLP, b.cffo))
            return false;
        if (!bf16(st, p + "attn.norm_q.weight", {(size_t)HDIM}, b.nq) || !bf16(st, p + "attn.norm_k.weight", {(size_t)HDIM}, b.nk) ||
            !bf16(st, p + "attn.norm_added_q.weight", {(size_t)HDIM}, b.naq) ||
            !bf16(st, p + "attn.norm_added_k.weight", {(size_t)HDIM}, b.nak))
            return false;
    }
    for (int i = 0; i < c.NSB; ++i) {
        const std::string p = "single_transformer_blocks." + std::to_string(i) + ".";
        SingleW& s = W.sgl[i];
        Lin qkvm;
        if (!lin(st, p + "attn.to_qkv_mlp_proj.weight", 3 * D + 2 * MLP, D, qkvm) ||
            !lin(st, p + "attn.to_out.weight", D, D + MLP, s.wo) ||
            !bf16(st, p + "attn.norm_q.weight", {(size_t)HDIM}, s.nq) || !bf16(st, p + "attn.norm_k.weight", {(size_t)HDIM}, s.nk))
            return false;
        split_single(qkvm, c.D, c.MLP, s);
    }
    return true;
}

bool load_bfl(const zimage::SafeTensors& st, const Cfg& c, Weights& W) {
    const size_t D = c.D, MLP = c.MLP, CTX = c.CTX;
    if (!lin(st, "img_in.weight", D, IN, W.x_emb) || !lin(st, "txt_in.weight", D, CTX, W.ctx_emb) ||
        !lin(st, "time_in.in_layer.weight", D, TEMB, W.t1) || !lin(st, "time_in.out_layer.weight", D, D, W.t2) ||
        !lin(st, "double_stream_modulation_img.lin.weight", 6 * D, D, W.mod_img) ||
        !lin(st, "double_stream_modulation_txt.lin.weight", 6 * D, D, W.mod_txt) ||
        !lin(st, "single_stream_modulation.lin.weight", 3 * D, D, W.mod_single) ||
        !lin(st, "final_layer.adaLN_modulation.1.weight", 2 * D, D, W.norm_out) ||
        !lin(st, "final_layer.linear.weight", IN, D, W.proj_out))
        return false;
    if (c.guidance && (!lin(st, "guidance_in.in_layer.weight", D, TEMB, W.g1) || !lin(st, "guidance_in.out_layer.weight", D, D, W.g2)))
        return false;
    W.dbl.resize(c.NDB);
    W.sgl.resize(c.NSB);
    for (int i = 0; i < c.NDB; ++i) {
        const std::string p = "double_blocks." + std::to_string(i) + ".";
        DoubleW& b = W.dbl[i];
        Lin qkv, tqkv;
        if (!lin(st, p + "img_attn.qkv.weight", 3 * D, D, qkv) || !lin(st, p + "txt_attn.qkv.weight", 3 * D, D, tqkv) ||
            !lin(st, p + "img_attn.proj.weight", D, D, b.wo) || !lin(st, p + "txt_attn.proj.weight", D, D, b.woadd) ||
            !lin(st, p + "img_mlp.0.weight", 2 * MLP, D, b.ffin) || !lin(st, p + "img_mlp.2.weight", D, MLP, b.ffo) ||
            !lin(st, p + "txt_mlp.0.weight", 2 * MLP, D, b.cffin) || !lin(st, p + "txt_mlp.2.weight", D, MLP, b.cffo))
            return false;
        b.wq = rows(qkv, 0, D);
        b.wk = rows(qkv, D, D);
        b.wv = rows(qkv, 2 * D, D);
        b.waq = rows(tqkv, 0, D);
        b.wak = rows(tqkv, D, D);
        b.wav = rows(tqkv, 2 * D, D);
        if (!bf16(st, p + "img_attn.norm.query_norm.scale", {(size_t)HDIM}, b.nq) ||
            !bf16(st, p + "img_attn.norm.key_norm.scale", {(size_t)HDIM}, b.nk) ||
            !bf16(st, p + "txt_attn.norm.query_norm.scale", {(size_t)HDIM}, b.naq) ||
            !bf16(st, p + "txt_attn.norm.key_norm.scale", {(size_t)HDIM}, b.nak))
            return false;
    }
    for (int i = 0; i < c.NSB; ++i) {
        const std::string p = "single_blocks." + std::to_string(i) + ".";
        SingleW& s = W.sgl[i];
        Lin qkvm;
        if (!lin(st, p + "linear1.weight", 3 * D + 2 * MLP, D, qkvm) || !lin(st, p + "linear2.weight", D, D + MLP, s.wo) ||
            !bf16(st, p + "norm.query_norm.scale", {(size_t)HDIM}, s.nq) || !bf16(st, p + "norm.key_norm.scale", {(size_t)HDIM}, s.nk))
            return false;
        split_single(qkvm, c.D, c.MLP, s);
    }
    return true;
}

/* the LoRA's tensors (A and B of each module) for one part: prefix "transformer.transformer_blocks.N." (a double block), "diffusion_model.
 * single_blocks.N." (a single block) or "" (every module that is neither: the embedders and the modulations, the output projection) */
void lora_names(const zimage::SafeTensors& lora, const std::string& prefix, std::vector<std::string>& n) {
    const std::string dbl = "transformer.transformer_blocks.", sgl = "diffusion_model.single_blocks.";
    for (const std::string& name : lora.names()) {
        const size_t dot = name.rfind(".lora_");
        if (dot == std::string::npos) continue;
        const std::string module = name.substr(0, dot);
        if (prefix.empty()) {
            if (module.compare(0, dbl.size(), dbl) == 0 || module.compare(0, sgl.size(), sgl) == 0) continue;
        } else if (module.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        n.push_back(name);
    }
}

/* every linear of a model (the views into W; the fields a checkpoint does not load stay BF16 and unused) */
std::vector<Lin*> all_lins(Weights& W) {
    std::vector<Lin*> v = {&W.x_emb, &W.ctx_emb, &W.t1, &W.t2, &W.g1, &W.g2, &W.mod_img, &W.mod_txt, &W.mod_single, &W.norm_out, &W.proj_out};
    for (DoubleW& b : W.dbl)
        for (Lin* l : {&b.wq, &b.wk, &b.wv, &b.waq, &b.wak, &b.wav, &b.wo, &b.woadd, &b.ffin, &b.ffo, &b.cffin, &b.cffo}) v.push_back(l);
    for (SingleW& b : W.sgl)
        for (Lin* l : {&b.wq, &b.wk, &b.wv, &b.wga, &b.wgu, &b.wo}) v.push_back(l);
    return v;
}

/* the BF16 products in two parts (sddev::linear_bf16_split) and the attention in two parts (sddev::attention_split) for a model whose
 * linears are all BF16 (klein 4B; klein 9B's BF16 file). Those are the checkpoints whose f32 gates the one-part products fail (PLAN.md
 * item 18). A model with an FP8 or NVFP4 linear keeps its one-part products (dev, klein 9B's NVFP4 file): its results do not change.
 * FLUX2_BF16_SPLIT=0 turns the split off, for the comparison with the one-part products. */
/* the LoRA's adapters on the layers of dev (BFL layout): a diffusers q, k, v or add_ module is its own piece of a fused qkv (its
 * own A and B: the layer is the slice), the output projections and the single blocks' linear2 are whole layers, the single blocks'
 * linear1 is split into q, k, v, the gate and the value (each piece's rows of the module's B), the embedders and modulations whole */
bool attach_lora(const zimage::SafeTensors& lora, const zimage::SafeTensors& dit, const Cfg& c, Weights& W) {
    std::vector<LoraTarget> plan;
    std::string err;
    if (!lora_plan(lora, dit, plan, err)) {
        fprintf(stderr, "flux2 dit: LoRA: %s\n", err.c_str());
        return false;
    }
    const size_t D = c.D, MLP = c.MLP;
    for (const LoraTarget& t : plan) {
        const uint16_t *A = nullptr, *B = nullptr;
        std::vector<size_t> sa, sb;
        if (!lora.bf16_in_place(t.module + ".lora_A.weight", A, sa) || !lora.bf16_in_place(t.module + ".lora_B.weight", B, sb)) {
            fprintf(stderr, "flux2 dit: LoRA %s is not BF16\n", t.module.c_str());
            return false;
        }
        LoraAdapter a;
        a.A = A;
        a.B = B;
        a.r = (int)t.rank;
        /* the layer that takes the adapter: its name's parts */
        Lin* L = nullptr;
        size_t rows = t.rows;  /* the layer's output rows */
        int n = -1;
        const std::string& wn = t.weight;
        if (t.slice) {
            if (sscanf(wn.c_str(), "double_blocks.%d.", &n) != 1 || n < 0 || n >= (int)W.dbl.size()) return false;
            DoubleW& b = W.dbl[n];
            const bool img = wn.find("img_attn") != std::string::npos;
            const size_t k = t.row0 / D;  /* 0 q, 1 k, 2 v */
            Lin* qkv[3] = {img ? &b.wq : &b.waq, img ? &b.wk : &b.wak, img ? &b.wv : &b.wav};
            L = qkv[k];
            rows = D;
        } else if (sscanf(wn.c_str(), "double_blocks.%d.", &n) == 1) {
            if (n < 0 || n >= (int)W.dbl.size()) return false;
            DoubleW& b = W.dbl[n];
            if (wn.find("img_attn.proj") != std::string::npos) L = &b.wo;
            else if (wn.find("txt_attn.proj") != std::string::npos) L = &b.woadd;
            else return false;
        } else if (sscanf(wn.c_str(), "single_blocks.%d.", &n) == 1) {
            if (n < 0 || n >= (int)W.sgl.size()) return false;
            SingleW& s = W.sgl[n];
            if (wn.find("linear2") != std::string::npos) {
                L = &s.wo;
            } else {
                /* linear1: the fused [3 D + 2 MLP][D]: q, k, v, gate, value */
                struct Piece { Lin* lin; size_t off; size_t rows; };
                const Piece pieces[5] = {{&s.wq, 0, D}, {&s.wk, D, D}, {&s.wv, 2 * D, D}, {&s.wga, 3 * D, MLP}, {&s.wgu, 3 * D + MLP, MLP}};
                for (const Piece& p : pieces) {
                    if (!p.lin->w || p.lin->ad.A) return false;
                    LoraAdapter pa = a;
                    pa.B = B + p.off * (size_t)a.r;
                    pa.rows = (int)p.rows;
                    p.lin->ad = pa;
                }
                continue;
            }
        } else {
            static const struct { const char* name; int which; } top[] = {
                {"img_in.weight", 0}, {"txt_in.weight", 1}, {"time_in.in_layer.weight", 2}, {"time_in.out_layer.weight", 3},
                {"guidance_in.in_layer.weight", 4}, {"guidance_in.out_layer.weight", 5},
                {"double_stream_modulation_img.lin.weight", 6}, {"double_stream_modulation_txt.lin.weight", 7},
                {"single_stream_modulation.lin.weight", 8}, {"final_layer.linear.weight", 9},
            };
            Lin* tops[10] = {&W.x_emb, &W.ctx_emb, &W.t1, &W.t2, &W.g1, &W.g2, &W.mod_img, &W.mod_txt, &W.mod_single, &W.proj_out};
            for (const auto& e : top)
                if (wn == e.name) L = tops[e.which];
            if (!L) return false;
        }
        if (!L || !L->w || L->ad.A) {
            fprintf(stderr, "flux2 dit: LoRA %s has no free layer for %s\n", t.module.c_str(), wn.c_str());
            return false;
        }
        a.rows = (int)rows;
        L->ad = a;
    }
    return true;
}

bool load(const zimage::SafeTensors& st, const Cfg& c, Weights& W) {
    if (!(c.bfl ? load_bfl(st, c, W) : load_klein(st, c, W))) return false;
    const char* off = std::getenv("FLUX2_BF16_SPLIT");
    bool all_bf16 = true;
    const std::vector<Lin*> lins = all_lins(W);
    for (const Lin* l : lins) all_bf16 = all_bf16 && l->q == Q::BF16;
    W.split = all_bf16 && !(off && std::strcmp(off, "0") == 0);
    for (Lin* l : lins) l->split = W.split;
    return true;
}

void copy_out(const float* src, size_t n, std::vector<float>* dst) {
    if (dst) dst->assign(src, src + n);
}

/* the feed-forward of one stream: x += gate * linear_out(SwiGLU(linear_in(affine(LayerNorm(x))))) over n rows */
void feed_forward(float* x, int n, int D, int MLP, const float* sc, const float* sh, const float* gate, const Lin& win, const Lin& wout,
                  const float* zeros, std::vector<float>* tap = nullptr) {
    DevBuf xn((size_t)n * D);
    sddev::layer_norm_plain(x, n, D, EPS, xn.get());
    sddev::affine(xn.get(), n, D, sc, sh);
    DevBuf ha((size_t)n * MLP), hb((size_t)n * MLP), g((size_t)n * MLP), fo((size_t)n * D);
    apply(xn.get(), n, rows(win, 0, D), D, MLP, zeros, ha.get());   /* the gate: the first MLP rows */
    apply(xn.get(), n, rows(win, (size_t)MLP, D), D, MLP, zeros, hb.get());  /* the value: the rest */
    sddev::swiglu(ha.get(), hb.get(), g.get(), (size_t)n * MLP);
    apply(g.get(), n, wout, MLP, D, zeros, fo.get());
    if (tap) copy_out(fo.get(), (size_t)n * D, tap);
    sddev::gate_add(x, n, D, gate, fo.get());
}

/* the RoPE table [S][64][2] = (cos, sin) per token and pair: the four 32-dimensional axes of the position ids (the text's (0, 0, 0,
 * l), the image's (0, i, j, 0), a reference image's (10 * (k + 1), i, j, 0) after the noise's tokens) with 16 frequencies
 * theta^(-2k/32) each */
void rope_table(int T, int h, int w, const std::vector<RefLatent>& refs, float* fr) {
    const int S = T + h * w;  /* (the references' tokens follow, counted here) */
    int S_all = S;
    for (const RefLatent& r : refs) S_all += r.h * r.w;
    for (int s = 0; s < S_all; ++s) {
        double pos[4] = {0, 0, 0, 0};
        if (s < T) {
            pos[3] = s;
        } else if (s < S) {
            pos[1] = (s - T) / w;
            pos[2] = (s - T) % w;
        } else {
            int q = s - S;
            for (size_t k = 0; k < refs.size(); ++k) {
                const int n = refs[k].h * refs[k].w;
                if (q >= n) {
                    q -= n;
                    continue;
                }
                pos[0] = 10.0 * (double)(k + 1);
                pos[1] = q / refs[k].w;
                pos[2] = q % refs[k].w;
                break;
            }
        }
        for (int p = 0; p < PAIRS; ++p) {
            const int a = p / 16, k = p % 16;
            const double ang = pos[a] * std::pow(THETA, -2.0 * k / 32.0);
            fr[((size_t)s * PAIRS + p) * 2] = (float)std::cos(ang);
            fr[((size_t)s * PAIRS + p) * 2 + 1] = (float)std::sin(ang);
        }
    }
}

/* the timestep (or guidance) embedding: [cos, sin] of 1000 v times 10000^(-i / 128) (flip_sin_to_cos), TEMB values */
void sinusoid(double v, float* dst) {
    for (int i = 0; i < TEMB / 2; ++i) {
        const double arg = 1000.0 * v * std::exp(-std::log(10000.0) * i / (TEMB / 2));
        dst[i] = (float)std::cos(arg);
        dst[TEMB / 2 + i] = (float)std::sin(arg);
    }
}

/* a linear's tensors for registration: its weight, and its scales (E4M3: weight_scale; NVFP4: weight_scale and weight_scale_2) */
void linear_names(const zimage::SafeTensors& st, const std::string& wname, std::vector<std::string>& n) {
    n.push_back(wname);
    std::string dt;
    std::vector<size_t> s;
    if (!st.info(wname, dt, s)) return;
    const std::string base = wname.substr(0, wname.size() - std::string(".weight").size());
    if (dt == "F8_E4M3") n.push_back(base + ".weight_scale");
    if (dt == "U8") {
        n.push_back(base + ".weight_scale");
        n.push_back(base + ".weight_scale_2");
    }
}

/* the BFL layout's tensor names by part: the embedders and the modulations (read at the start of a run), the output projection (read
 * at its end), and each block's (read when it runs). Each block's list is the tensors its kernels read. */
void bfl_top_names(const zimage::SafeTensors& st, bool guidance, std::vector<std::string>& n) {
    std::vector<std::string> names = {"img_in.weight", "txt_in.weight", "time_in.in_layer.weight", "time_in.out_layer.weight",
                                      "double_stream_modulation_img.lin.weight", "double_stream_modulation_txt.lin.weight",
                                      "single_stream_modulation.lin.weight", "final_layer.adaLN_modulation.1.weight"};
    if (guidance) {
        names.push_back("guidance_in.in_layer.weight");
        names.push_back("guidance_in.out_layer.weight");
    }
    for (const std::string& s : names) linear_names(st, s, n);
}

void bfl_double_names(const zimage::SafeTensors& st, int i, std::vector<std::string>& n) {
    const std::string p = "double_blocks." + std::to_string(i) + ".";
    for (const char* s : {"img", "txt"}) {
        linear_names(st, p + s + "_attn.qkv.weight", n);
        linear_names(st, p + s + "_attn.proj.weight", n);
        n.push_back(p + s + "_attn.norm.query_norm.scale");
        n.push_back(p + s + "_attn.norm.key_norm.scale");
    }
    for (const char* f : {"img_mlp", "txt_mlp"})
        for (const char* k : {".0", ".2"}) linear_names(st, p + f + k + ".weight", n);
}

void bfl_single_names(const zimage::SafeTensors& st, int i, std::vector<std::string>& n) {
    const std::string p = "single_blocks." + std::to_string(i) + ".";
    for (const char* l : {"linear1", "linear2"}) linear_names(st, p + l + ".weight", n);
    n.push_back(p + "norm.query_norm.scale");
    n.push_back(p + "norm.key_norm.scale");
}

/* the registration windows of a windowed run (Options::window): a window registers the tensors that follow, and releases the one
 * before it once the device is idle (a kernel must not read an unregistered mapping). The last window is released when the run
 * ends, also on an error return. Off: the caller registered the whole file, and this does nothing. */
class Windows {
public:
    Windows(const zimage::SafeTensors& st, bool on) : st_(st), on_(on) {}
    ~Windows() { release(); }
    Windows(const Windows&) = delete;
    Windows& operator=(const Windows&) = delete;
    bool open(const std::vector<std::string>& names) {
        if (!on_) return true;
        release();
        return st_.register_tensors(names);
    }

private:
    void release() {
        if (!on_) return;
        sddev::wait_device();
        st_.release_registered();
    }
    const zimage::SafeTensors& st_;
    bool on_;
};

}  // namespace

std::vector<std::string> dit_tensor_names(const zimage::SafeTensors& st, const Options& opt) {
    Cfg c;
    std::vector<std::string> names;
    if (!read_cfg(st, c)) return names;
    const int NDB = opt.double_blocks > 0 ? std::min(opt.double_blocks, c.NDB) : c.NDB;
    const int NSB = opt.single_blocks > 0 ? std::min(opt.single_blocks, c.NSB) : c.NSB;
    if (c.bfl) {
        bfl_top_names(st, c.guidance, names);
        linear_names(st, "final_layer.linear.weight", names);
        for (int i = 0; i < NDB; ++i) bfl_double_names(st, i, names);
        for (int i = 0; i < NSB; ++i) bfl_single_names(st, i, names);
    } else {
        for (const char* n : {"x_embedder.weight", "context_embedder.weight", "time_guidance_embed.timestep_embedder.linear_1.weight",
                              "time_guidance_embed.timestep_embedder.linear_2.weight", "double_stream_modulation_img.linear.weight",
                              "double_stream_modulation_txt.linear.weight", "single_stream_modulation.linear.weight",
                              "norm_out.linear.weight", "proj_out.weight"})
            names.push_back(n);
        for (int i = 0; i < NDB; ++i) {
            const std::string p = "transformer_blocks." + std::to_string(i) + ".";
            for (const char* a : {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.add_q_proj.weight",
                                  "attn.add_k_proj.weight", "attn.add_v_proj.weight", "attn.to_out.0.weight", "attn.to_add_out.weight",
                                  "attn.norm_q.weight", "attn.norm_k.weight", "attn.norm_added_q.weight", "attn.norm_added_k.weight",
                                  "ff.linear_in.weight", "ff.linear_out.weight", "ff_context.linear_in.weight",
                                  "ff_context.linear_out.weight"})
                names.push_back(p + a);
        }
        for (int i = 0; i < NSB; ++i) {
            const std::string p = "single_transformer_blocks." + std::to_string(i) + ".";
            for (const char* a : {"attn.to_qkv_mlp_proj.weight", "attn.to_out.weight", "attn.norm_q.weight", "attn.norm_k.weight"})
                names.push_back(p + a);
        }
    }
    return names;
}

/* a pass's state between its pieces: the dimensions, the weights' views, the windows (declared before the buffers, so the buffers go
 * first at the end, as in one call), and the device buffers the blocks read: the modulations, the joint stream, the RoPE table */
struct DitPass::State {
    State(const zimage::SafeTensors& s, const Options& o) : st(s), opt(o), win(s, o.window), lwin(o.lora ? *o.lora : s, o.lora != nullptr && !o.lora->device_registered()) {}
    const zimage::SafeTensors& st;
    Options opt;
    Taps* taps = nullptr;
    Cfg c;
    Weights W;
    int T = 0, h = 0, w = 0, N = 0, Nn = 0, S = 0, NDB = 0, NSB = 0, at = 0;  /* Nn: the noise's tokens (the first of the N) */
    bool finished = false;
    Windows win;
    Windows lwin;  /* the LoRA's tensors, registered for the blocks that use them; off when the file is registered whole (f2dev_lora_load) */
    std::vector<std::string> names;
    DevBuf zeros, mod_i, mod_t, mod_s, mod_o, joint, fr;
};

DitPass::DitPass() = default;
DitPass::~DitPass() = default;
int DitPass::blocks() const { return s_->NDB + s_->NSB; }
int DitPass::done() const { return s_->at; }

std::unique_ptr<DitPass> DitPass::begin(const zimage::SafeTensors& st, const float* text, int T, const float* packed, int h, int w,
                                        float t, Taps* taps, const Options& opt) {
    if (!sddev::enabled()) { fprintf(stderr, "flux2 dit: no device\n"); return nullptr; }
    if (!text || !packed || T < 1 || h < 1 || w < 1) return nullptr;
    std::unique_ptr<DitPass> p(new DitPass());
    p->s_.reset(new State(st, opt));
    State& s = *p->s_;
    Cfg& c = s.c;
    if (!read_cfg(st, c)) { fprintf(stderr, "flux2 dit: the file is neither FLUX.2 klein (diffusers' names) nor BFL's layout\n"); return nullptr; }
    if (opt.window && !c.bfl) { fprintf(stderr, "flux2 dit: windowed residency is for the BFL layout\n"); return nullptr; }
    const int D = c.D, MLP = c.MLP, CTX = c.CTX;
    s.taps = taps;
    s.T = T;
    s.h = h;
    s.w = w;
    s.NDB = opt.double_blocks > 0 ? std::min(opt.double_blocks, c.NDB) : c.NDB;
    s.NSB = opt.single_blocks > 0 ? std::min(opt.single_blocks, c.NSB) : c.NSB;
    /* the image tokens: the noise's h * w, then each reference image's (an edit's), and the joint stream's T + N */
    const int Nn = s.Nn = h * w;
    int Nr = 0;
    for (const RefLatent& r : opt.refs) {
        if (!r.packed || r.h < 1 || r.w < 1) {
            fprintf(stderr, "flux2 dit: a reference image is empty\n");
            return nullptr;
        }
        Nr += r.h * r.w;
    }
    const int N = s.N = Nn + Nr, S = s.S = T + N;
    Weights& W = s.W;
    if (!load(st, c, W)) return nullptr;
    if (opt.lora && (!c.bfl || !attach_lora(*opt.lora, st, c, W))) {
        if (!c.bfl) fprintf(stderr, "flux2 dit: a LoRA is for the BFL layout (dev)\n");
        return nullptr;
    }
    bfl_top_names(st, c.guidance, s.names);
    if (!s.win.open(s.names)) {  /* the embedders and the modulations: used before the blocks */
        fprintf(stderr, "flux2 dit: the embedder tensors (%zu) do not register\n", s.names.size());
        return nullptr;
    }
    if (opt.lora) {
        std::vector<std::string> ln;
        lora_names(*opt.lora, "", ln);
        if (!s.lwin.open(ln)) {
            fprintf(stderr, "flux2 dit: the LoRA's embedder tensors (%zu) do not register\n", ln.size());
            return nullptr;
        }
    }
    s.zeros = DevBuf((size_t)(3 * D + 2 * MLP), true);  /* the bias of every BF16 linear: none (zeros) */
    const float* zeros = s.zeros.get();

    /* the inputs in shared memory: the packed latent's tokens [N][128] and the conditioning [T][CTX] */
    DevBuf pk((size_t)IN * Nn), tok((size_t)N * IN), txt_in((size_t)T * CTX);
    std::memcpy(pk.get(), packed, sizeof(float) * (size_t)IN * Nn);
    sddev::to_tokens(pk.get(), IN, Nn, tok.get());
    int at_tok = Nn;
    for (const RefLatent& r : opt.refs) {
        const int Nk = r.h * r.w;
        DevBuf pr((size_t)IN * Nk);  /* (to_tokens synchronises: the buffer may go after it) */
        std::memcpy(pr.get(), r.packed, sizeof(float) * (size_t)IN * Nk);
        sddev::to_tokens(pr.get(), IN, Nk, tok.get() + (size_t)at_tok * IN);
        at_tok += Nk;
    }
    std::memcpy(txt_in.get(), text, sizeof(float) * (size_t)T * CTX);

    /* the timestep embedding, then two linears with a SiLU; dev adds the guidance embedding (the same shape, its own linears) */
    DevBuf te((size_t)TEMB);
    sinusoid(t, te.get());
    DevBuf t1((size_t)D), temb((size_t)D), st_((size_t)D);
    apply(te.get(), 1, W.t1, TEMB, D, zeros, t1.get());
    sddev::silu(t1.get(), D);
    apply(t1.get(), 1, W.t2, D, D, zeros, temb.get());
    if (c.guidance) {
        DevBuf ge((size_t)TEMB), g1((size_t)D), gemb((size_t)D);
        sinusoid(opt.guidance, ge.get());
        apply(ge.get(), 1, W.g1, TEMB, D, zeros, g1.get());
        sddev::silu(g1.get(), D);
        apply(g1.get(), 1, W.g2, D, D, zeros, gemb.get());
        for (int i = 0; i < D; ++i) temb.get()[i] += gemb.get()[i];
    }
    std::memcpy(st_.get(), temb.get(), sizeof(float) * D);
    sddev::silu(st_.get(), D);  /* the modulations are linear layers of silu(temb) */
    s.mod_i = DevBuf((size_t)6 * D);
    s.mod_t = DevBuf((size_t)6 * D);
    s.mod_s = DevBuf((size_t)3 * D);
    s.mod_o = DevBuf((size_t)2 * D);
    apply(st_.get(), 1, W.mod_img, D, 6 * D, zeros, s.mod_i.get());
    apply(st_.get(), 1, W.mod_txt, D, 6 * D, zeros, s.mod_t.get());
    apply(st_.get(), 1, W.mod_single, D, 3 * D, zeros, s.mod_s.get());
    apply(st_.get(), 1, W.norm_out, D, 2 * D, zeros, s.mod_o.get());

    /* the joint stream: the text rows, then the image rows, in one buffer */
    s.joint = DevBuf((size_t)S * D);
    float* txt = s.joint.get();
    float* img = s.joint.get() + (size_t)T * D;
    apply(txt_in.get(), T, W.ctx_emb, CTX, D, zeros, txt);
    apply(tok.get(), N, W.x_emb, IN, D, zeros, img);
    s.fr = DevBuf((size_t)S * PAIRS * 2);
    rope_table(T, h, w, opt.refs, s.fr.get());
    if (taps) {
        copy_out(img, (size_t)N * D, &taps->img_embed);
        copy_out(txt, (size_t)T * D, &taps->txt_embed);
        copy_out(temb.get(), D, &taps->temb);
    }
    return p;
}

namespace {

/* double-stream block l of the pass (its windows opened first when windowed) */
bool double_block(DitPass::State& s, int l) {
    const Cfg& c = s.c;
    const int D = c.D, MLP = c.MLP, H = c.H, T = s.T, N = s.N, S = s.S;
    Taps* taps = s.taps;
    if (s.opt.window) {
        s.names.clear();
        bfl_double_names(s.st, l, s.names);
        if (!s.win.open(s.names)) return false;
    }
    if (s.opt.lora) {
        std::vector<std::string> ln;
        lora_names(*s.opt.lora, "transformer.transformer_blocks." + std::to_string(l) + ".", ln);
        if (!s.lwin.open(ln)) {
            fprintf(stderr, "flux2 dit: double block %d's LoRA tensors (%zu) do not register\n", l, ln.size());
            return false;
        }
    }
    const float* zeros = s.zeros.get();
    float* txt = s.joint.get();
    float* img = s.joint.get() + (size_t)T * D;
    const float* fr = s.fr.get();
    const DoubleW& b = s.W.dbl[l];
    const float *mi = s.mod_i.get(), *mt = s.mod_t.get();
    /* the chunks: (shift, scale, gate) of the attention, then of the feed-forward */
    const float *sh_a = mi, *sc_a = mi + D, *g_a = mi + 2 * D, *sh_f = mi + 3 * D, *sc_f = mi + 4 * D, *g_f = mi + 5 * D;
    const float *csh_a = mt, *csc_a = mt + D, *cg_a = mt + 2 * D, *csh_f = mt + 3 * D, *csc_f = mt + 4 * D, *cg_f = mt + 5 * D;
    DevBuf xn((size_t)N * D), cn((size_t)T * D);
    sddev::layer_norm_plain(img, N, D, EPS, xn.get());
    sddev::affine(xn.get(), N, D, sc_a, sh_a);
    sddev::layer_norm_plain(txt, T, D, EPS, cn.get());
    sddev::affine(cn.get(), T, D, csc_a, csh_a);
    DevBuf Q((size_t)S * D), K((size_t)S * D), V((size_t)S * D);
    apply(cn.get(), T, b.waq, D, D, zeros, Q.get());
    apply(xn.get(), N, b.wq, D, D, zeros, Q.get() + (size_t)T * D);
    apply(cn.get(), T, b.wak, D, D, zeros, K.get());
    apply(xn.get(), N, b.wk, D, D, zeros, K.get() + (size_t)T * D);
    apply(cn.get(), T, b.wav, D, D, zeros, V.get());
    apply(xn.get(), N, b.wv, D, D, zeros, V.get() + (size_t)T * D);
    sddev::rms_norm(Q.get(), T * H, HDIM, b.naq, EPS, Q.get());
    sddev::rms_norm(Q.get() + (size_t)T * D, N * H, HDIM, b.nq, EPS, Q.get() + (size_t)T * D);
    sddev::rms_norm(K.get(), T * H, HDIM, b.nak, EPS, K.get());
    sddev::rms_norm(K.get() + (size_t)T * D, N * H, HDIM, b.nk, EPS, K.get() + (size_t)T * D);
    sddev::rope(Q.get(), S, H, fr);
    sddev::rope(K.get(), S, H, fr);
    DevBuf A((size_t)S * D);
    attend(s.W.split, Q.get(), S, K.get(), V.get(), D, H, A.get());  // head 128: the flash kernel (sd_flash_attn, two-part for BF16 models)
    DevBuf ao((size_t)N * D), at((size_t)T * D);
    apply(A.get() + (size_t)T * D, N, b.wo, D, D, zeros, ao.get());
    if (taps && l == 0) copy_out(ao.get(), (size_t)N * D, &taps->dbl0_attn);
    apply(A.get(), T, b.woadd, D, D, zeros, at.get());
    sddev::gate_add(img, N, D, g_a, ao.get());
    sddev::gate_add(txt, T, D, cg_a, at.get());
    feed_forward(img, N, D, MLP, sc_f, sh_f, g_f, b.ffin, b.ffo, zeros, taps && l == 0 ? &taps->dbl0_ff : nullptr);
    feed_forward(txt, T, D, MLP, csc_f, csh_f, cg_f, b.cffin, b.cffo, zeros);
    if (taps && l == 0) {
        copy_out(img, (size_t)N * D, &taps->dbl0_img);
        copy_out(txt, (size_t)T * D, &taps->dbl0_txt);
    }
    return true;
}

/* single-stream block l of the pass, on the joint stream */
bool single_block(DitPass::State& s, int l) {
    const Cfg& c = s.c;
    const int D = c.D, MLP = c.MLP, H = c.H, S = s.S;
    if (s.opt.window) {
        s.names.clear();
        bfl_single_names(s.st, l, s.names);
        if (!s.win.open(s.names)) return false;
    }
    if (s.opt.lora) {
        std::vector<std::string> ln;
        lora_names(*s.opt.lora, "diffusion_model.single_blocks." + std::to_string(l) + ".", ln);
        if (!s.lwin.open(ln)) {
            fprintf(stderr, "flux2 dit: single block %d's LoRA tensors (%zu) do not register\n", l, ln.size());
            return false;
        }
    }
    const float* zeros = s.zeros.get();
    const float* fr = s.fr.get();
    const SingleW& b = s.W.sgl[l];
    const float *sh = s.mod_s.get(), *sc = s.mod_s.get() + D, *g = s.mod_s.get() + 2 * D;
    DevBuf xn((size_t)S * D);
    sddev::layer_norm_plain(s.joint.get(), S, D, EPS, xn.get());
    sddev::affine(xn.get(), S, D, sc, sh);
    DevBuf Q((size_t)S * D), K((size_t)S * D), V((size_t)S * D), ga((size_t)S * MLP), gu((size_t)S * MLP), g2((size_t)S * MLP);
    apply(xn.get(), S, b.wq, D, D, zeros, Q.get());
    apply(xn.get(), S, b.wk, D, D, zeros, K.get());
    apply(xn.get(), S, b.wv, D, D, zeros, V.get());
    apply(xn.get(), S, b.wga, D, MLP, zeros, ga.get());
    apply(xn.get(), S, b.wgu, D, MLP, zeros, gu.get());
    sddev::swiglu(ga.get(), gu.get(), g2.get(), (size_t)S * MLP);
    sddev::rms_norm(Q.get(), S * H, HDIM, b.nq, EPS, Q.get());
    sddev::rms_norm(K.get(), S * H, HDIM, b.nk, EPS, K.get());
    sddev::rope(Q.get(), S, H, fr);
    sddev::rope(K.get(), S, H, fr);
    DevBuf A((size_t)S * D);
    attend(s.W.split, Q.get(), S, K.get(), V.get(), D, H, A.get());  // head 128: the flash kernel (sd_flash_attn, two-part for BF16 models)
    DevBuf cat((size_t)S * (D + MLP)), o((size_t)S * D);
    sddev::concat2_rows(cat.get(), A.get(), D, g2.get(), MLP, S);
    apply(cat.get(), S, b.wo, D + MLP, D, zeros, o.get());
    sddev::gate_add(s.joint.get(), S, D, g, o.get());
    if (s.taps && l == 0) copy_out(s.joint.get(), (size_t)S * D, &s.taps->sgl0);
    return true;
}

}  // namespace

bool DitPass::run(int n) {
    State& s = *s_;
    const int D = s.c.D, T = s.T, N = s.N, S = s.S;
    for (; n > 0 && s.at < s.NDB + s.NSB; --n) {
        const int l = s.at;
        if (l < s.NDB ? !double_block(s, l) : !single_block(s, l - s.NDB)) return false;
        ++s.at;
        if (s.taps && s.at == s.NDB && s.NDB > 0) {  /* the streams after the last double-stream block */
            copy_out(s.joint.get() + (size_t)T * D, (size_t)N * D, &s.taps->dblN_img);
            copy_out(s.joint.get(), (size_t)T * D, &s.taps->dblN_txt);
        }
        if (s.taps && s.at == s.NDB + s.NSB && s.NSB > 0) copy_out(s.joint.get(), (size_t)S * D, &s.taps->sglN);
    }
    return true;
}

bool DitPass::finish(float* out) {
    State& s = *s_;
    if (!out || s.finished || s.at < s.NDB + s.NSB) return false;
    s.finished = true;
    const Cfg& c = s.c;
    const int D = c.D, N = s.Nn;  /* the velocity: the noise's rows (the references' are not output) */
    const float* img = s.joint.get() + (size_t)s.T * D;
    /* the output: AdaLN, then the projection to the 128 channels. The linear's halves are (scale, shift) in klein, (shift, scale) in BFL's */
    const float *sc_o = c.bfl ? s.mod_o.get() + D : s.mod_o.get(), *sh_o = c.bfl ? s.mod_o.get() : s.mod_o.get() + D;
    DevBuf nf((size_t)N * D), pr((size_t)N * IN), outd((size_t)IN * N);
    sddev::layer_norm_plain(img, N, D, EPS, nf.get());
    sddev::affine(nf.get(), N, D, sc_o, sh_o);
    if (s.taps) copy_out(nf.get(), (size_t)N * D, &s.taps->norm_out);
    if (s.opt.window) {
        s.names.clear();
        linear_names(s.st, "final_layer.linear.weight", s.names);
        if (!s.win.open(s.names)) return false;
    }
    if (s.opt.lora) {
        std::vector<std::string> ln;
        lora_names(*s.opt.lora, "", ln);
        if (!s.lwin.open(ln)) return false;
    }
    apply(nf.get(), N, s.W.proj_out, D, IN, s.zeros.get(), pr.get());
    sddev::to_chw(pr.get(), IN, N, outd.get());
    std::memcpy(out, outd.get(), sizeof(float) * (size_t)IN * N);
    return true;
}

bool dev_dit(const zimage::SafeTensors& st, const float* text, int T, const float* packed, int h, int w, float t, float* out,
             Taps* taps, const Options& opt) {
    if (!out) return false;
    std::unique_ptr<DitPass> p = DitPass::begin(st, text, T, packed, h, w, t, taps, opt);
    return p && p->run(p->blocks()) && p->finish(out);
}

}  // namespace flux2
