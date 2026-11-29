/* Qwen2.5-VL's vision tower on the device: see qwen25vl_vision.h. The steps of transformers' forward (one image):
 *  - the patch embedding: a linear of the pixel rows (the Conv3d of stride = kernel, no bias);
 *  - the tokens in window order (get_window_index): a unit is the 2 x 2 patches of one block (4 consecutive rows), the units of each
 *    window of 4 x 4 units in raster order, the windows in raster order (the last row and column of windows partial). The pixel rows
 *    are permuted on the host before the embedding: the embedding acts per token, so this is the same computation;
 *  - the rotary angles of each token (rot_pos_emb: its row and column, 20 frequencies each, theta 10000; emb = cat(rot, rot), so the
 *    pairs (d, d + 40) take the same angle, and the rotation pairs them as rotate_half does);
 *  - 32 blocks: x += proj(attention(rms(x))), then x += down(silu(gate) * up) of rms(x). The attention is over the whole image in
 *    blocks 7, 15, 23 and 31, and within each window elsewhere. Biases on all linears; the norms are RMS with a weight only (eps 1e-6);
 *  - the merger: rms over each patch's 1280; the 4 patches of a unit (5120) through fc1, the exact (erf) GELU and fc2 to 2048;
 *  - the output rows back in the processor's order (argsort of the window index).
 * Activations FP32 throughout; the BF16 weights are read in place (AGENTS.md: no conversion copies of the weights). */
#include "qwen25vl_vision.h"

#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qwen25vl {

namespace {

const int C = VISION_HIDDEN, HEADS = 16, HD = 80, FF = 3420, DEPTH = 32, IN = 1176, MC = 4 * C;
const int WIN = 4;  /* a window in merged units (112 pixels: 112 / 2 / 14) */
const int FULL_BLOCKS[4] = {7, 15, 23, 31};
const float EPS = 1e-6f;

/* a device buffer of n floats (host-visible registered memory: sddev::alloc, read and written by the host as well) */
class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t count) : n_(count), p_(static_cast<float*>(sddev::alloc(sizeof(float) * count, false))) {}
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p_) sddev::release(p_, sizeof(float) * n_);
    }
    float* get() const { return p_; }

private:
    size_t n_ = 0;
    float* p_ = nullptr;
};

bool bf(const zimage::SafeTensors& st, const std::string& name, size_t count, const uint16_t*& p) {
    std::vector<size_t> s;
    size_t n = 1;
    if (!st.bf16_in_place(name, p, s)) {
        fprintf(stderr, "qwen25vl vision: %s missing or not BF16\n", name.c_str());
        return false;
    }
    for (size_t d : s) n *= d;
    if (n != count) {
        fprintf(stderr, "qwen25vl vision: %s has %zu elements, want %zu\n", name.c_str(), n, count);
        return false;
    }
    return true;
}

/* a linear: W [out][in] (BF16, in place), b [out] (BF16, in place) or none */
struct Lin {
    const uint16_t* W = nullptr;
    const uint16_t* b = nullptr;
    int in = 0, out = 0;
};

bool load_lin(const zimage::SafeTensors& st, const std::string& base, int in, int out, bool bias, Lin& L) {
    if (!bf(st, base + ".weight", (size_t)out * in, L.W)) return false;
    if (bias && !bf(st, base + ".bias", (size_t)out, L.b)) return false;
    L.in = in;
    L.out = out;
    return true;
}

/* y [T][out] = x [T][in] W^T (+ b) (+ res, which may be y): FP32 activations, FP32 accumulation */
void lin(const Lin& L, const float* x, int T, const float* res, float* y) {
    const size_t n = (size_t)T * L.out;
    if (!res) {
        sddev::linear_bf16_f32(x, T, L.W, L.in, L.out, y);
        if (L.b) sddev::bias_tok(y, T, L.out, L.b);
        return;
    }
    DevBuf t(n);
    sddev::linear_bf16_f32(x, T, L.W, L.in, L.out, t.get());
    if (L.b) sddev::bias_tok(t.get(), T, L.out, L.b);
    if (res != y) sddev::audio_copy(y, res, n);
    sddev::add(y, t.get(), n);
}

/* the window order of one image of mh x mw units (get_window_index): unit[i] is the i-th unit's old index (raster over the units),
 * cu the windows' token boundaries in that order (cu[0] = 0; a token is a patch: 4 per unit) */
struct Layout {
    std::vector<int> unit, cu;
};

Layout window_layout(int mh, int mw) {
    Layout L;
    L.cu.push_back(0);
    const int nh = (mh + WIN - 1) / WIN, nw = (mw + WIN - 1) / WIN;
    for (int wh = 0; wh < nh; ++wh)
        for (int ww = 0; ww < nw; ++ww) {
            int units = 0;
            for (int r = 0; r < WIN; ++r)
                for (int c = 0; c < WIN; ++c) {
                    const int br = wh * WIN + r, bc = ww * WIN + c;
                    if (br < mh && bc < mw) {
                        L.unit.push_back(br * mw + bc);
                        ++units;
                    }
                }
            L.cu.push_back(L.cu.back() + 4 * units);
        }
    return L;
}

/* the rotary angles of the tokens in window order: cs, sn [T][HD] (cos and sin of each pair's angle; rot_pos_emb's frequencies:
 * the row's 20 then the column's 20, theta 10000 over 40 dims, each float32 as torch's outer product) */
void rotary(const Layout& L, int mw, float* cs, float* sn) {
    float inv[20];
    for (int k = 0; k < 20; ++k) inv[k] = (float)(1.0 / std::pow(10000.0, (2.0 * k) / 40.0));
    const int units = (int)L.unit.size();
    for (int i = 0; i < units; ++i) {
        const int u = L.unit[i], br = u / mw, bc = u % mw;
        for (int j = 0; j < 4; ++j) {
            const int t = 4 * i + j;
            const int h = 2 * br + j / 2, w = 2 * bc + j % 2;
            for (int d = 0; d < HD; ++d) {
                const int r = d % 40, k = r % 20;
                const float ang = (float)(r < 20 ? h : w) * inv[k];
                cs[(size_t)t * HD + d] = (float)std::cos((double)ang);
                sn[(size_t)t * HD + d] = (float)std::sin((double)ang);
            }
        }
    }
}

}  // namespace

bool dev_vision_encode(const zimage::SafeTensors& st, const float* pixels, int gh, int gw, float* merged) {
    if (!sddev::enabled()) {
        fprintf(stderr, "qwen25vl vision: no device\n");
        return false;
    }
    if (gh < 2 || gw < 2 || gh % 2 || gw % 2 || gh > 256 || gw > 256) {
        fprintf(stderr, "qwen25vl vision: a grid of %d x %d patches (even, 2 to 256)\n", gh, gw);
        return false;
    }
    const int T = gh * gw, M = T / 4, mh = gh / 2, mw = gw / 2;
    const std::string p = "visual.";

    /* the weights (BF16, in place) */
    Lin patch;
    if (!load_lin(st, p + "patch_embed.proj", IN, C, false, patch)) return false;
    struct Block {
        const uint16_t *n1 = nullptr, *n2 = nullptr;
        Lin qkv, proj, gate, up, down;
    };
    std::vector<Block> blocks(DEPTH);
    for (int l = 0; l < DEPTH; ++l) {
        const std::string b = p + "blocks." + std::to_string(l) + ".";
        Block& B = blocks[l];
        if (!bf(st, b + "norm1.weight", C, B.n1) || !bf(st, b + "norm2.weight", C, B.n2) ||
            !load_lin(st, b + "attn.qkv", C, 3 * C, true, B.qkv) || !load_lin(st, b + "attn.proj", C, C, true, B.proj) ||
            !load_lin(st, b + "mlp.gate_proj", C, FF, true, B.gate) || !load_lin(st, b + "mlp.up_proj", C, FF, true, B.up) ||
            !load_lin(st, b + "mlp.down_proj", FF, C, true, B.down))
            return false;
    }
    const uint16_t* ln_q = nullptr;
    Lin fc1, fc2;
    if (!bf(st, p + "merger.ln_q.weight", C, ln_q) || !load_lin(st, p + "merger.mlp.0", MC, MC, true, fc1) ||
        !load_lin(st, p + "merger.mlp.2", MC, VISION_OUT, true, fc2))
        return false;

    /* the window order, the pixel rows in that order, and the rotary angles */
    const Layout L = window_layout(mh, mw);
    DevBuf px((size_t)T * IN), cs((size_t)T * HD), sn((size_t)T * HD);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < 4; ++j) std::memcpy(px.get() + (size_t)(4 * i + j) * IN, pixels + (size_t)(4 * L.unit[i] + j) * IN, sizeof(float) * IN);
    rotary(L, mw, cs.get(), sn.get());

    /* the patch embedding, then the blocks */
    DevBuf X((size_t)T * C), att((size_t)T * C), qkv((size_t)T * 3 * C), gate((size_t)T * FF), up((size_t)T * FF);
    lin(patch, px.get(), T, nullptr, X.get());
    for (int l = 0; l < DEPTH; ++l) {
        const Block& B = blocks[l];
        sddev::rms_norm(X.get(), T, C, B.n1, EPS, att.get());
        lin(B.qkv, att.get(), T, nullptr, qkv.get());
        sddev::dino_rope(qkv.get(), T, 0, 3 * C, HEADS, HD, cs.get(), sn.get());
        sddev::dino_rope(qkv.get() + C, T, 0, 3 * C, HEADS, HD, cs.get(), sn.get());
        const bool full = std::find(FULL_BLOCKS, FULL_BLOCKS + 4, l) != FULL_BLOCKS + 4;
        if (full) {
            sddev::attention_f32_strided(qkv.get(), 3 * C, T, qkv.get() + C, 3 * C, qkv.get() + 2 * C, 3 * C, T, C, HEADS, att.get());
        } else {
            for (size_t s = 0; s + 1 < L.cu.size(); ++s) {
                const int a = L.cu[s], n = L.cu[s + 1] - a;
                if (n <= 0) continue;
                const float* q = qkv.get() + (size_t)a * 3 * C;
                sddev::attention_f32_strided(q, 3 * C, n, q + C, 3 * C, q + 2 * C, 3 * C, n, C, HEADS, att.get() + (size_t)a * C);
            }
        }
        lin(B.proj, att.get(), T, X.get(), X.get());
        sddev::rms_norm(X.get(), T, C, B.n2, EPS, att.get());
        lin(B.gate, att.get(), T, nullptr, gate.get());
        lin(B.up, att.get(), T, nullptr, up.get());
        sddev::swiglu(gate.get(), up.get(), gate.get(), (size_t)T * FF);
        lin(B.down, gate.get(), T, X.get(), X.get());
    }

    /* the merger: the norm per patch, the 4 patches of a unit (consecutive rows) as one row of 5120, fc1, the exact GELU, fc2 */
    DevBuf nx((size_t)T * C), mh1((size_t)M * MC), mo((size_t)M * VISION_OUT);
    sddev::rms_norm(X.get(), T, C, ln_q, EPS, nx.get());
    lin(fc1, nx.get(), M, nullptr, mh1.get());
    sddev::audio_gelu_erf(mh1.get(), (size_t)M * MC);
    lin(fc2, mh1.get(), M, nullptr, mo.get());
    /* back to the processor's order: window position i is unit L.unit[i] */
    for (int i = 0; i < M; ++i)
        std::memcpy(merged + (size_t)L.unit[i] * VISION_OUT, mo.get() + (size_t)i * VISION_OUT, sizeof(float) * VISION_OUT);
    return true;
}

}  // namespace qwen25vl
