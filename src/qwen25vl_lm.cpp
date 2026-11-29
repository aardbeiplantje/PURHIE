/* Nanonets-OCR2-3B's language model on the device: see qwen25vl_lm.h. The steps of transformers' Qwen2 decoder with M-RoPE:
 *  - per layer: x = rms(h) (weight only, eps 1e-6); q, k, v = linears with biases (k and v 256 wide: 2 heads of 128, grouped); the
 *    rotary on q and k at the M-RoPE angles (apply_multimodal_rotary_pos_emb: the 64 frequencies of a head's half take their position
 *    from the temporal, height or width axis by the section [16, 24, 24]; the pairs (d, d + 64) rotate as rotate_half does); the keys
 *    and values expanded to the 16 query heads (query head h reads key head h / 8: repeat_kv), kept in the cache; causal attention over
 *    the cache; h += o(att) (no bias); x = rms(h); h += down(silu(gate(x)) * up(x)) (no biases);
 *  - the output: rms, then the logits of the last row through the embedding table (tie_word_embeddings).
 * FP32 activations, the BF16 weights read in place. The embedding lookup is on the host (a gather of rows). */
#include "qwen25vl_lm.h"

#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace qwen25vl {

namespace {

const int D = LM_HIDDEN, NH = 16, NKV = 2, HD = 128, KVD = NKV * HD, FF = 11008, LAYERS = 36, VOCAB = LM_VOCAB;
const int REP = NH / NKV;  /* query heads per key head */
const float EPS = 1e-6f;
const int TOKENS_PER_SECOND = 2;  /* the vision config's: the image's temporal position is the start times this (the oracle's version) */

/* a device buffer of n floats (host-visible registered memory: sddev::alloc, which the host reads and writes as well) */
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

float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* the checkpoint's tensors: each name in whichever of the two files holds it */
struct Shards {
    const zimage::SafeTensors* a = nullptr;
    const zimage::SafeTensors* b = nullptr;
};

bool bfw(const Shards& s, const std::string& name, size_t count, const uint16_t*& p) {
    const zimage::SafeTensors* st = s.a->has(name) ? s.a : s.b;
    std::vector<size_t> sh;
    size_t n = 1;
    if (!st->bf16_in_place(name, p, sh)) {
        fprintf(stderr, "qwen25vl lm: %s missing or not BF16\n", name.c_str());
        return false;
    }
    for (size_t d : sh) n *= d;
    if (n != count) {
        fprintf(stderr, "qwen25vl lm: %s has %zu elements, want %zu\n", name.c_str(), n, count);
        return false;
    }
    return true;
}

/* a linear: W [out][in] (BF16, in place) and b [out] (BF16, in place) or none */
struct Lin {
    const uint16_t* W = nullptr;
    const uint16_t* b = nullptr;
    int in = 0, out = 0;
};

bool load_lin(const Shards& s, const std::string& base, int in, int out, bool bias, Lin& L) {
    if (!bfw(s, base + ".weight", (size_t)out * in, L.W)) return false;
    if (bias && !bfw(s, base + ".bias", (size_t)out, L.b)) return false;
    L.in = in;
    L.out = out;
    return true;
}

/* y [T][out] = x [T][in] W^T (+ b) (+ res, which may be y): FP32 activations, FP32 accumulation */
void lin(const Lin& L, const float* x, int T, const float* res, float* y) {
    const size_t n = (size_t)T * L.out;
    const auto product = [](const float* a, int rows, const uint16_t* w, int in_, int out_, float* o) {
        if (rows <= 8) sddev::linear_bf16_rows(a, rows, w, in_, out_, o);
        else sddev::linear_bf16_f32(a, rows, w, in_, out_, o);
    };
    if (!res) {
        product(x, T, L.W, L.in, L.out, y);
        if (L.b) sddev::bias_tok(y, T, L.out, L.b);
        return;
    }
    DevBuf t(n);
    product(x, T, L.W, L.in, L.out, t.get());
    if (L.b) sddev::bias_tok(t.get(), T, L.out, L.b);
    if (res != y) sddev::audio_copy(y, res, n);
    sddev::add(y, t.get(), n);
}

/* the cos and sin [n][HD] of the M-RoPE angles of n rows: pos [3][n] (temporal, height, width). The 64 frequencies theta^(-2j / 128);
 * the frequency j takes its position from the axis of its section: j < 16 temporal, j < 40 height, else width (the sections
 * [16, 24, 24] of the head's half, and the same again for the other half: the pairs (d, d + 64) share the angle). */
void mrope_table(const int* pos, int n, float* cs, float* sn) {
    float inv[64];
    for (int j = 0; j < 64; ++j) inv[j] = (float)(1.0 / std::pow(1000000.0, (2.0 * j) / 128.0));
    for (int t = 0; t < n; ++t)
        for (int d = 0; d < HD; ++d) {
            const int j = d % 64;
            const int axis = j < 16 ? 0 : (j < 40 ? 1 : 2);
            const float ang = (float)pos[(size_t)axis * n + t] * inv[j];
            cs[(size_t)t * HD + d] = (float)std::cos((double)ang);
            sn[(size_t)t * HD + d] = (float)std::sin((double)ang);
        }
}

}  // namespace

struct Lm::Impl {
    Shards sh;
    const uint16_t* embed = nullptr;
    const uint16_t* norm = nullptr;
    struct Layer {
        const uint16_t *n1 = nullptr, *n2 = nullptr;
        Lin q, k, v, o, gate, up, down;
    };
    std::vector<Layer> layers;
    /* the cache: every layer's keys and values, expanded to the query heads: [max][NH][HD] */
    std::vector<std::unique_ptr<DevBuf>> K, V;
    int max = 0, len = 0;
    bool ok = false;
};

Lm::Lm(const zimage::SafeTensors& first, const zimage::SafeTensors& second, int max_tokens) : p_(new Impl) {
    Impl& p = *p_;
    p.sh.a = &first;
    p.sh.b = &second;
    p.max = max_tokens;
    if (!sddev::enabled()) {
        fprintf(stderr, "qwen25vl lm: no device\n");
        return;
    }
    if (max_tokens < 1) {
        fprintf(stderr, "qwen25vl lm: the cache needs at least one row\n");
        return;
    }
    if (!bfw(p.sh, "model.embed_tokens.weight", (size_t)VOCAB * D, p.embed) || !bfw(p.sh, "model.norm.weight", D, p.norm)) return;
    p.layers.resize(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        const std::string b = "model.layers." + std::to_string(l) + ".";
        Impl::Layer& L = p.layers[l];
        if (!bfw(p.sh, b + "input_layernorm.weight", D, L.n1) || !bfw(p.sh, b + "post_attention_layernorm.weight", D, L.n2) ||
            !load_lin(p.sh, b + "self_attn.q_proj", D, D, true, L.q) || !load_lin(p.sh, b + "self_attn.k_proj", D, KVD, true, L.k) ||
            !load_lin(p.sh, b + "self_attn.v_proj", D, KVD, true, L.v) || !load_lin(p.sh, b + "self_attn.o_proj", D, D, false, L.o) ||
            !load_lin(p.sh, b + "mlp.gate_proj", D, FF, false, L.gate) || !load_lin(p.sh, b + "mlp.up_proj", D, FF, false, L.up) ||
            !load_lin(p.sh, b + "mlp.down_proj", FF, D, false, L.down))
            return;
    }
    for (int l = 0; l < LAYERS; ++l) {
        p.K.emplace_back(new DevBuf((size_t)max_tokens * D));
        p.V.emplace_back(new DevBuf((size_t)max_tokens * D));
    }
    p.ok = true;
}

Lm::~Lm() = default;

bool Lm::ok() const { return p_->ok; }

int Lm::length() const { return p_->len; }

bool Lm::embed(const std::vector<int>& ids, const float* vis, int M, float* out) const {
    const Impl& p = *p_;
    if (!p.ok) return false;
    int k = 0;
    for (size_t t = 0; t < ids.size(); ++t) {
        float* row = out + t * D;
        if (ids[t] == IMAGE_PAD) {
            if (k >= M) return false;
            std::memcpy(row, vis + (size_t)k * D, sizeof(float) * D);
            ++k;
        } else {
            if (ids[t] < 0 || ids[t] >= VOCAB) return false;
            const uint16_t* e = p.embed + (size_t)ids[t] * D;
            for (int c = 0; c < D; ++c) row[c] = bf2f(e[c]);
        }
    }
    return k == M;
}

namespace {

/* the rows h0 [T][D] (host) at the positions pos [3][T] (host): appended to the cache, the last row's logits (host) */
bool run(Lm::Impl& p, const float* h0, int T, const int* pos, float* logits) {
    if (!p.ok || T < 1 || p.len + T > p.max) {
        fprintf(stderr, "qwen25vl lm: %d rows at %d (the cache holds %d)\n", T, p.len, p.max);
        return false;
    }
    const int base = p.len, rows = base + T;
    DevBuf h((size_t)T * D), x((size_t)T * D), q((size_t)rows * D), att((size_t)rows * D), k((size_t)T * KVD), v((size_t)T * KVD),
        g((size_t)T * FF), u((size_t)T * FF), cs((size_t)T * HD), sn((size_t)T * HD), lg(VOCAB);
    std::memcpy(h.get(), h0, sizeof(float) * (size_t)T * D);
    mrope_table(pos, T, cs.get(), sn.get());
    for (int l = 0; l < LAYERS; ++l) {
        const Lm::Impl::Layer& L = p.layers[l];
        sddev::rms_norm(h.get(), T, D, L.n1, EPS, x.get());
        lin(L.q, x.get(), T, nullptr, q.get() + (size_t)base * D);
        lin(L.k, x.get(), T, nullptr, k.get());
        lin(L.v, x.get(), T, nullptr, v.get());
        sddev::dino_rope(q.get() + (size_t)base * D, T, 0, D, NH, HD, cs.get(), sn.get());
        sddev::dino_rope(k.get(), T, 0, KVD, NKV, HD, cs.get(), sn.get());
        /* the cache: each query head's keys and values are its key head's */
        float* Kc = p.K[l]->get();
        float* Vc = p.V[l]->get();
        for (int t = 0; t < T; ++t)
            for (int hh = 0; hh < NH; ++hh) {
                const int kv = hh / REP;
                const size_t dst = ((size_t)(base + t) * NH + hh) * HD, src = (size_t)t * KVD + (size_t)kv * HD;
                std::memcpy(Kc + dst, k.get() + src, sizeof(float) * HD);
                std::memcpy(Vc + dst, v.get() + src, sizeof(float) * HD);
            }
        if (T == 1) sddev::attn21_row(q.get() + (size_t)base * D, Kc, Vc, base + 1, NH, att.get() + (size_t)base * D);
        else sddev::attn21_causal(q.get(), Kc, Vc, base, T, NH, att.get());
        lin(L.o, att.get() + (size_t)base * D, T, h.get(), h.get());
        sddev::rms_norm(h.get(), T, D, L.n2, EPS, x.get());
        lin(L.gate, x.get(), T, nullptr, g.get());
        lin(L.up, x.get(), T, nullptr, u.get());
        sddev::swiglu(g.get(), u.get(), g.get(), (size_t)T * FF);
        lin(L.down, g.get(), T, h.get(), h.get());
    }
    sddev::rms_norm(h.get(), T, D, p.norm, EPS, x.get());
    sddev::linear_bf16_rows(x.get() + (size_t)(T - 1) * D, 1, p.embed, D, VOCAB, lg.get());
    std::memcpy(logits, lg.get(), sizeof(float) * VOCAB);
    p.len = rows;
    return true;
}

}  // namespace

bool Lm::prefill(const float* h0, int T, const std::vector<int>& pos, float* logits) {
    if ((int)pos.size() != 3 * T) {
        fprintf(stderr, "qwen25vl lm: the positions (%zu) are not 3 x %d\n", pos.size(), T);
        return false;
    }
    return run(*p_, h0, T, pos.data(), logits);
}

bool Lm::step(const float* h0, const int pos3[3], float* logits) { return run(*p_, h0, 1, pos3, logits); }

void Lm::reset() { p_->len = 0; }

bool mrope_positions(const std::vector<int>& ids, int gh, int gw, std::vector<int>& pos) {
    if (gh < 2 || gw < 2 || gh % 2 || gw % 2) return false;
    const int T = (int)ids.size(), mh = gh / 2, mw = gw / 2, M = mh * mw;
    pos.assign((size_t)3 * T, 0);
    int st = 0;
    for (int i = 0; i < T;) {
        if (ids[i] == IMAGE_PAD) {
            if (i + M > T) return false;
            for (int k = 0; k < M; ++k) {
                if (ids[i + k] != IMAGE_PAD) return false;
                pos[i + k] = st * TOKENS_PER_SECOND;  /* transformers 5.5.1 (get_vision_position_ids): the start times time_interval */
                pos[(size_t)T + i + k] = st + k / mw;
                pos[(size_t)2 * T + i + k] = st + k % mw;
            }
            st += std::max(mh, mw);
            i += M;
        } else {
            pos[i] = pos[(size_t)T + i] = pos[(size_t)2 * T + i] = st;
            st += 1;
            i += 1;
        }
    }
    return true;
}

}  // namespace qwen25vl
