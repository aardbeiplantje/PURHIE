/* The Gemma 4 vision tower on the host, float32 (see gemma4_vision.h). The steps are transformers' (modeling_gemma4.py):
 * Gemma4VisionPatchEmbedder, Gemma4VisionEncoder (Gemma4VisionEncoderLayer, Gemma4VisionAttention with the 2-D rotary
 * embedding of apply_multidimensional_rope, Gemma4VisionMLP), Gemma4VisionPooler, the standardization, and
 * Gemma4MultimodalEmbedder. Weights are read from the checkpoint's mapping (st_open), or from the mmproj GGUF (rocm-convert --mmproj,
 * names v.*; the same weights, F32), and converted to float once. */
#include "gemma4_vision.h"
#include "safetensors_mmap.h"
#include "gguf_mmap.h"
#include "sd_device.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <omp.h>

namespace {

const char* kPrefix = "model.vision_tower.";
const char* kEmbed = "model.embed_vision.embedding_projection.weight";
const float kEps = 1e-6f;
const double kRopeBase = 100.0;   /* the vision config's rope_theta */
const int kPatchIn = 3 * 16 * 16; /* 3 channels x 16 x 16 pixels */
const int kPool = 3;              /* pooling_kernel_size */

thread_local std::string g_err;

float bf16_to_f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {  /* subnormal */
            int k = 0;
            while (!(m & 0x400)) { m <<= 1; k++; }
            m &= 0x3ff;
            u = (s << 31) | ((uint32_t)(113 - k) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        u = (s << 31) | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

struct gemma4_vision {
    st_model_t* st = nullptr;
    gguf_model_t* g = nullptr;  /* the mmproj, when the tower was opened from one */
    const void* map_base = nullptr;  /* the mmproj's mapping, registered with the device for the device path */
    bool dev_map = false;
    int hidden = 0, layers = 0, heads = 0, head_dim = 0, inter = 0, text_hidden = 0, pos_size = 0;
    int max_soft = 280;              /* the processor's soft-token budget a picture (the model's: MedGemma 2 takes 1120) */
    std::vector<float> patch_w;      /* [hidden][768] */
    std::vector<float> pos_table;    /* [2][pos_size][hidden] */
    std::vector<float> std_bias, std_scale;
    std::vector<float> emb_w;        /* [text_hidden][hidden] */
    struct Layer {
        std::vector<float> q, k, v, o;      /* [out][in] */
        std::vector<float> q_norm, k_norm;  /* [head_dim] */
        std::vector<float> gate, up, down;  /* [out][in] */
        std::vector<float> ln_in, ln_post_attn, ln_pre_ff, ln_post_ff;  /* [hidden] */
    };
    std::vector<Layer> L;
};

/* A tensor by its checkpoint name, from the checkpoint or the mmproj GGUF (which names them v.*, see vision_gname in
 * Convert.pm) */
struct Found {
    const void* data = nullptr;
    char dtype[8] = {0};
    int ndim = 0;
    int64_t shape[8] = {0};
};

static std::string gguf_name(const std::string& name) {
    std::string P = kPrefix;
    if (name == "model.vision_tower.patch_embedder.input_proj.weight") return "v.patch_embd.weight";
    if (name == "model.vision_tower.patch_embedder.position_embedding_table") return "v.position_embd.weight";
    if (name == "model.vision_tower.std_bias") return "v.std_bias";
    if (name == "model.vision_tower.std_scale") return "v.std_scale";
    if (name == kEmbed) return "mm.input_projection.weight";
    static const char* kBlk[][2] = {
        {"self_attn.q_proj.linear.weight", "attn_q.weight"}, {"self_attn.k_proj.linear.weight", "attn_k.weight"},
        {"self_attn.v_proj.linear.weight", "attn_v.weight"}, {"self_attn.o_proj.linear.weight", "attn_out.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"}, {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"mlp.gate_proj.linear.weight", "ffn_gate.weight"}, {"mlp.up_proj.linear.weight", "ffn_up.weight"},
        {"mlp.down_proj.linear.weight", "ffn_down.weight"}, {"input_layernorm.weight", "ln1.weight"},
        {"post_attention_layernorm.weight", "attn_post_norm.weight"},
        {"pre_feedforward_layernorm.weight", "ffn_norm.weight"},
        {"post_feedforward_layernorm.weight", "ffn_post_norm.weight"},
    };
    std::string E = P + "encoder.layers.";
    if (name.compare(0, E.size(), E) == 0) {
        size_t dot = name.find('.', E.size());
        if (dot == std::string::npos) return "";
        std::string blk = name.substr(E.size(), dot - E.size());
        std::string rest = name.substr(dot + 1);
        for (auto& k : kBlk)
            if (rest == k[0]) return "v.blk." + blk + "." + k[1];
    }
    return "";
}

static bool find_t(const gemma4_vision* m, const std::string& name, Found& f) {
    if (m->g) {
        std::string gn = gguf_name(name);
        if (gn.empty()) return false;
        size_t bytes = 0;
        const void* p = gguf_mmap_get_tensor(m->g, gn.c_str(), &bytes);
        if (!p) return false;
        for (int64_t i = 0; i < gguf_n_tensors(m->g); i++) {
            if (gn != gguf_tensor_name(m->g, i)) continue;
            int nd = gguf_tensor_dims(m->g, i);
            int64_t* ne = gguf_tensor_ne(m->g, i);
            f.ndim = nd;
            for (int d = 0; d < nd; d++) f.shape[d] = ne[nd - 1 - d];  /* GGUF lists the fastest axis first */
            break;
        }
        f.data = p;
        std::strcpy(f.dtype, "F32");
        return f.ndim > 0;
    }
    const st_tensor_t* t = st_find(m->st, name.c_str());
    if (!t) return false;
    f.data = t->data;
    std::strncpy(f.dtype, t->dtype, sizeof f.dtype - 1);
    f.ndim = t->ndim;
    for (int d = 0; d < t->ndim && d < 8; d++) f.shape[d] = t->shape[d];
    return true;
}

static std::vector<float> load(const gemma4_vision* m, const std::string& name) {
    Found t;
    if (!find_t(m, name, t)) {
        g_err = "missing tensor " + name;
        return {};
    }
    int64_t n = 1;
    for (int i = 0; i < t.ndim; i++) n *= t.shape[i];
    std::vector<float> out((size_t)n);
    const uint8_t* p = (const uint8_t*)t.data;
    const char* dt = t.dtype;
    if (!std::strcmp(dt, "BF16")) {
        for (int64_t i = 0; i < n; i++) out[i] = bf16_to_f(((const uint16_t*)p)[i]);
    } else if (!std::strcmp(dt, "F16")) {
        for (int64_t i = 0; i < n; i++) out[i] = f16_to_f(((const uint16_t*)p)[i]);
    } else if (!std::strcmp(dt, "F32")) {
        std::memcpy(out.data(), p, (size_t)n * 4);
    } else {
        g_err = std::string("tensor ") + name + ": dtype " + dt + " is not BF16, F16 or F32";
        return {};
    }
    return out;
}

static int64_t dim0(const gemma4_vision* m, const std::string& name, int axis) {
    Found t;
    if (!find_t(m, name, t) || axis >= t.ndim) return -1;
    return t.shape[axis];
}

/* y[r][o] = sum_i x[r][i] * W[o][i] */
static void linear(const float* x, int64_t rows, int64_t in, const float* W, int64_t out, float* y) {
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r++) {
        const float* xr = x + r * in;
        float* yr = y + r * out;
        for (int64_t o = 0; o < out; o++) {
            const float* w = W + o * in;
            float acc = 0.f;
            for (int64_t i = 0; i < in; i++) acc += xr[i] * w[i];
            yr[o] = acc;
        }
    }
}

/* RMSNorm over the last dim: x * rsqrt(mean(x^2) + eps) * w (w may be NULL: no scale) */
static void rms(const float* x, int64_t rows, int64_t d, const float* w, float* y) {
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r++) {
        const float* xr = x + r * d;
        float* yr = y + r * d;
        double ss = 0.0;
        for (int64_t i = 0; i < d; i++) ss += (double)xr[i] * xr[i];
        float inv = (float)(1.0 / std::sqrt(ss / (double)d + kEps));
        for (int64_t i = 0; i < d; i++) yr[i] = xr[i] * inv * (w ? w[i] : 1.f);
    }
}

static float gelu_tanh(float x) {
    const float c = 0.7978845608028654f;  /* sqrt(2 / pi) */
    return 0.5f * x * (1.f + std::tanh(c * (x + 0.044715f * x * x * x)));
}

gemma4_vision_t* g4v_open(const char* dir) {
    gemma4_vision_t* m = new gemma4_vision_t();
    std::string path = dir;
    bool from_gguf = path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0;
    if (from_gguf) {
        m->g = gguf_mmap_open(dir);
        if (!m->g) {
            g_err = std::string("cannot open ") + dir;
            delete m;
            return nullptr;
        }
    } else {
        m->st = st_open(dir);
        if (!m->st) {
            g_err = std::string("cannot open ") + dir + ": " + st_last_error();
            delete m;
            return nullptr;
        }
    }
    std::string P = kPrefix;
    m->hidden = (int)dim0(m, P + "encoder.layers.0.input_layernorm.weight", 0);
    m->head_dim = (int)dim0(m, P + "encoder.layers.0.self_attn.q_norm.weight", 0);
    m->heads = (int)(dim0(m, P + "encoder.layers.0.self_attn.q_proj.linear.weight", 0) / m->head_dim);
    m->inter = (int)dim0(m, P + "encoder.layers.0.mlp.gate_proj.linear.weight", 0);
    m->pos_size = (int)dim0(m, P + "patch_embedder.position_embedding_table", 1);
    m->text_hidden = (int)dim0(m, kEmbed, 0);
    m->layers = 0;
    while (true) {
        Found f;
        if (!find_t(m, P + "encoder.layers." + std::to_string(m->layers) + ".input_layernorm.weight", f)) break;
        m->layers++;
    }
    if (m->hidden <= 0 || m->head_dim <= 0 || m->heads <= 0 || m->layers <= 0 || m->text_hidden <= 0) {
        g_err = "the checkpoint has no Gemma 4 vision tower (no " + P + "encoder.layers.*)";
        g4v_close(m);
        return nullptr;
    }
    m->patch_w = load(m, P + "patch_embedder.input_proj.weight");
    m->pos_table = load(m, P + "patch_embedder.position_embedding_table");
    m->std_bias = load(m, P + "std_bias");
    m->std_scale = load(m, P + "std_scale");
    m->emb_w = load(m, kEmbed);
    /* the soft-token budget: the mmproj's gemma4_vision.max_soft_tokens, or the checkpoint config's
     * vision_soft_tokens_per_image; the processor's 280 when neither says */
    if (m->g) {
        for (int64_t i = 0; i < gguf_n_kv(m->g); i++) {
            if (std::strcmp(gguf_kv_key(m->g, i), "gemma4_vision.max_soft_tokens") != 0) continue;
            uint32_t v = 0;
            if (gguf_kv_get_u32(m->g, i, &v) == 0 && v > 0) m->max_soft = (int)v;
            else fprintf(stderr, "gemma4 vision: %s: gemma4_vision.max_soft_tokens is not a positive u32; 280 is used\n", dir);
        }
    } else {
        const std::string cfg = path + "/config.json";
        if (FILE* f = std::fopen(cfg.c_str(), "rb")) {
            std::string text;
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
            if (std::ferror(f)) fprintf(stderr, "gemma4 vision: reading %s: %s\n", cfg.c_str(), std::strerror(errno));
            std::fclose(f);
            const size_t at = text.find("\"vision_soft_tokens_per_image\"");
            if (at != std::string::npos) {
                const size_t colon = text.find(':', at);
                const int v = colon == std::string::npos ? 0 : std::atoi(text.c_str() + colon + 1);
                if (v > 0) m->max_soft = v;
            }
        } else {
            fprintf(stderr, "gemma4 vision: cannot open %s (%s); the soft-token budget is 280\n", cfg.c_str(), std::strerror(errno));
        }
    }
    if ((int64_t)m->max_soft * kPool * kPool > (int64_t)m->pos_size * m->pos_size) {
        g_err = "the soft-token budget " + std::to_string(m->max_soft) + " does not fit the position table";
        g4v_close(m);
        return nullptr;
    }
    m->L.resize(m->layers);
    for (int i = 0; i < m->layers; i++) {
        std::string b = P + "encoder.layers." + std::to_string(i) + ".";
        auto& L = m->L[i];
        L.q = load(m, b + "self_attn.q_proj.linear.weight");
        L.k = load(m, b + "self_attn.k_proj.linear.weight");
        L.v = load(m, b + "self_attn.v_proj.linear.weight");
        L.o = load(m, b + "self_attn.o_proj.linear.weight");
        L.q_norm = load(m, b + "self_attn.q_norm.weight");
        L.k_norm = load(m, b + "self_attn.k_norm.weight");
        L.gate = load(m, b + "mlp.gate_proj.linear.weight");
        L.up = load(m, b + "mlp.up_proj.linear.weight");
        L.down = load(m, b + "mlp.down_proj.linear.weight");
        L.ln_in = load(m, b + "input_layernorm.weight");
        L.ln_post_attn = load(m, b + "post_attention_layernorm.weight");
        L.ln_pre_ff = load(m, b + "pre_feedforward_layernorm.weight");
        L.ln_post_ff = load(m, b + "post_feedforward_layernorm.weight");
        if (L.q.empty() || L.down.empty() || L.ln_post_ff.empty()) {
            g4v_close(m);
            return nullptr;
        }
    }
    if (m->patch_w.empty() || m->pos_table.empty() || m->std_bias.empty() || m->std_scale.empty() || m->emb_w.empty()) {
        g4v_close(m);
        return nullptr;
    }
    return m;
}

void g4v_close(gemma4_vision_t* m) {
    if (!m) return;
    if (m->dev_map) sddev::unregister_weights(m->map_base);
    if (m->st) st_close(m->st);
    if (m->g) gguf_mmap_close(m->g);
    delete m;
}

const char* g4v_last_error(void) { return g_err.c_str(); }
int g4v_hidden(const gemma4_vision_t* m) { return m->hidden; }
int g4v_layers(const gemma4_vision_t* m) { return m->layers; }
int g4v_text_hidden(const gemma4_vision_t* m) { return m->text_hidden; }
int g4v_max_soft(const gemma4_vision_t* m) { return m->max_soft; }

static void emit(g4v_stage_fn stage, void* ud, const char* name, const float* d, int64_t rows, int64_t cols) {
    if (stage) stage(name, d, rows, cols, ud);
}

int g4v_encode(gemma4_vision_t* m, const float* pixels, const int32_t* pos, int n_patches, int n_soft, float* out,
               g4v_stage_fn stage, void* ud) {
    if (!m || !pixels || !pos || !out || n_patches <= 0) {
        g_err = "g4v_encode: NULL argument or no patches";
        return -1;
    }
    const int N = n_patches, H = m->hidden, D = m->head_dim, NH = m->heads, HD = NH * D;
    const int64_t length = N / (kPool * kPool);  /* the pooler's slots (transformers' output_length) */
    std::vector<char> pad(N);
    for (int t = 0; t < N; t++) pad[t] = (pos[2 * t] == -1 && pos[2 * t + 1] == -1);

    /* patch embedder: input_proj of 2 * (x - 0.5), plus the position table's rows for x and y (zero for padding) */
    std::vector<float> x2((size_t)N * kPatchIn);
    for (size_t i = 0; i < x2.size(); i++) x2[i] = 2.f * (pixels[i] - 0.5f);
    std::vector<float> h((size_t)N * H);
    linear(x2.data(), N, kPatchIn, m->patch_w.data(), H, h.data());
    for (int t = 0; t < N; t++) {
        if (pad[t]) continue;  /* the position embedding is zero for padding (torch.where) */
        int px = std::max(0, std::min((int)pos[2 * t], m->pos_size - 1));
        int py = std::max(0, std::min((int)pos[2 * t + 1], m->pos_size - 1));
        const float* ex = m->pos_table.data() + (size_t)px * H;
        const float* ey = m->pos_table.data() + ((size_t)m->pos_size + py) * H;
        for (int c = 0; c < H; c++) h[(size_t)t * H + c] += ex[c] + ey[c];
    }
    emit(stage, ud, "patch_embed", h.data(), N, H);

    /* the 2-D rotary embedding: cos and sin per token, [cos_x (36), cos_y (36)]; the frequencies of each axis are
     * the 18 values 1 / base^(2k / 36), each repeated (cat(freqs, freqs)) */
    const int half = D / 2;  /* 36: the channels of each spatial axis */
    std::vector<float> cosv((size_t)N * D), sinv((size_t)N * D);
    {
        std::vector<double> inv(half / 2);
        for (int k = 0; k < half / 2; k++) inv[k] = 1.0 / std::pow(kRopeBase, (double)(2 * k) / (double)half);
        for (int t = 0; t < N; t++) {
            for (int axis = 0; axis < 2; axis++) {
                double p = (double)pos[2 * t + axis];
                for (int j = 0; j < half; j++) {
                    double f = p * inv[j % (half / 2)];
                    cosv[(size_t)t * D + axis * half + j] = (float)std::cos(f);
                    sinv[(size_t)t * D + axis * half + j] = (float)std::sin(f);
                }
            }
        }
    }
    /* apply_multidimensional_rope on one head's D channels: each axis's 36 channels rotate with rotate_half */
    auto rope = [&](float* v, const float* c, const float* s) {
        for (int p = 0; p < 2; p++) {
            float* x = v + p * half;
            const float* cc = c + p * half;
            const float* ss = s + p * half;
            float tmp[64];
            for (int j = 0; j < half / 2; j++) {
                tmp[j] = -x[half / 2 + j];
                tmp[half / 2 + j] = x[j];
            }
            for (int j = 0; j < half; j++) x[j] = x[j] * cc[j] + tmp[j] * ss[j];
        }
    };

    std::vector<float> xn((size_t)N * H), q((size_t)N * HD), k((size_t)N * HD), vv((size_t)N * HD);
    std::vector<float> att((size_t)N * HD), ao((size_t)N * H), mid((size_t)N * m->inter), mid2((size_t)N * m->inter);
    std::vector<float> mo((size_t)N * H);
    for (int li = 0; li < m->layers; li++) {
        const auto& L = m->L[li];
        /* attention */
        rms(h.data(), N, H, L.ln_in.data(), xn.data());
        linear(xn.data(), N, H, L.q.data(), HD, q.data());
        linear(xn.data(), N, H, L.k.data(), HD, k.data());
        linear(xn.data(), N, H, L.v.data(), HD, vv.data());
#pragma omp parallel for schedule(static)
        for (int t = 0; t < N; t++) {
            for (int hd = 0; hd < NH; hd++) {
                float* qh = q.data() + (size_t)t * HD + hd * D;
                float* kh = k.data() + (size_t)t * HD + hd * D;
                float* vh = vv.data() + (size_t)t * HD + hd * D;
                rms(qh, 1, D, L.q_norm.data(), qh);
                rms(kh, 1, D, L.k_norm.data(), kh);
                rms(vh, 1, D, nullptr, vh);
                rope(qh, cosv.data() + (size_t)t * D, sinv.data() + (size_t)t * D);
                rope(kh, cosv.data() + (size_t)t * D, sinv.data() + (size_t)t * D);
            }
        }
        /* softmax over the valid keys (scaling 1: the norms carry the scale), for each query and head */
#pragma omp parallel
        {
            std::vector<float> sc(N);
#pragma omp for schedule(static) collapse(2)
            for (int t = 0; t < N; t++) {
                for (int hd = 0; hd < NH; hd++) {
                    const float* qh = q.data() + (size_t)t * HD + hd * D;
                    float mx = -INFINITY;
                    for (int j = 0; j < N; j++) {
                        if (pad[j]) { sc[j] = -INFINITY; continue; }
                        const float* kh = k.data() + (size_t)j * HD + hd * D;
                        float s = 0.f;
                        for (int d = 0; d < D; d++) s += qh[d] * kh[d];
                        sc[j] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.f;
                    for (int j = 0; j < N; j++) {
                        sc[j] = pad[j] ? 0.f : std::exp(sc[j] - mx);
                        sum += sc[j];
                    }
                    float* out_h = att.data() + (size_t)t * HD + hd * D;
                    for (int d = 0; d < D; d++) out_h[d] = 0.f;
                    for (int j = 0; j < N; j++) {
                        if (pad[j]) continue;
                        float w = sc[j] / sum;
                        const float* vh = vv.data() + (size_t)j * HD + hd * D;
                        for (int d = 0; d < D; d++) out_h[d] += w * vh[d];
                    }
                }
            }
        }
        linear(att.data(), N, HD, L.o.data(), H, ao.data());
        rms(ao.data(), N, H, L.ln_post_attn.data(), ao.data());
        for (size_t i = 0; i < h.size(); i++) h[i] += ao[i];
        /* MLP */
        rms(h.data(), N, H, L.ln_pre_ff.data(), xn.data());
        linear(xn.data(), N, H, L.gate.data(), m->inter, mid.data());
        linear(xn.data(), N, H, L.up.data(), m->inter, mid2.data());
        for (size_t i = 0; i < mid.size(); i++) mid[i] = gelu_tanh(mid[i]) * mid2[i];
        linear(mid.data(), N, m->inter, L.down.data(), H, mo.data());
        rms(mo.data(), N, H, L.ln_post_ff.data(), mo.data());
        for (size_t i = 0; i < h.size(); i++) h[i] += mo[i];
        char name[32];
        std::snprintf(name, sizeof name, "layer_%02d", li);
        emit(stage, ud, name, h.data(), N, H);
    }

    /* pooler: padding zeroed; each patch goes to the kernel cell (x / k) + (max_x / k) * (y / k) with k = 3 (the
     * weights 1 / k^2); a cell with any patch is kept, scaled by sqrt(H), then standardized */
    const int64_t K = 3;
    int max_x = 0;
    for (int t = 0; t < N; t++) {
        int px = std::max(0, (int)pos[2 * t]);
        if (px > max_x) max_x = px;
    }
    max_x += 1;
    std::vector<float> cells((size_t)length * H, 0.f);
    std::vector<char> used(length, 0);
    for (int t = 0; t < N; t++) {
        int px = std::max(0, (int)pos[2 * t]), py = std::max(0, (int)pos[2 * t + 1]);
        int64_t cell = (px / K) + (int64_t)(max_x / K) * (py / K);
        if (cell < 0 || cell >= length) {
            g_err = "g4v_encode: a patch falls outside the pooler's cells";
            return -1;
        }
        used[cell] = 1;
        if (pad[t]) continue;
        const float* src = h.data() + (size_t)t * H;
        float* dst = cells.data() + (size_t)cell * H;
        for (int c = 0; c < H; c++) dst[c] += src[c] / (float)(K * K);
    }
    const float root = std::sqrt((float)H);
    std::vector<float> pooled;
    int64_t kept = 0;
    for (int64_t cidx = 0; cidx < length; cidx++) {
        if (!used[cidx]) continue;
        const float* src = cells.data() + (size_t)cidx * H;
        for (int c = 0; c < H; c++) pooled.push_back((src[c] * root - m->std_bias[c]) * m->std_scale[c]);
        kept++;
    }
    if (kept != n_soft) {
        g_err = "g4v_encode: the image gives " + std::to_string(kept) + " soft tokens, not " + std::to_string(n_soft);
        return -1;
    }
    emit(stage, ud, "pooled", pooled.data(), kept, H);

    /* embedder: RMSNorm without a scale, then the projection to the language model's width */
    std::vector<float> pn((size_t)kept * H);
    rms(pooled.data(), kept, H, nullptr, pn.data());
    linear(pn.data(), kept, H, m->emb_w.data(), m->text_hidden, out);
    emit(stage, ud, "soft_tokens", out, kept, m->text_hidden);
    return 0;
}

/* ---- the device path (g4v_encode_device): the steps of g4v_encode, one device op each (sd_gpu.hip g4v_*, the linears
 * sddev::linear_f32_tiled, the GELU sddev::audio_gelu_tanh_mul, the residual sddev::add). The activations are shared
 * device memory (sddev::alloc); the weights are read in place from the mmproj's mapping, registered with the device once.
 * The host writes the input rows and the position table only. Needs the tower opened from the mmproj GGUF (F32 weights). */
namespace {

template <typename T>
class DevBuf {
public:
    DevBuf() = default;
    DevBuf(size_t count, bool zero) : n_(count), p_(static_cast<T*>(sddev::alloc(sizeof(T) * count, zero))) {}
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p_) sddev::release(p_, sizeof(T) * n_);
    }
    T* get() const { return p_; }

private:
    size_t n_ = 0;
    T* p_ = nullptr;
};

bool dev_weight(gemma4_vision_t* m, const std::string& name, const float** p) {
    Found f;
    if (!find_t(m, name, f) || std::strcmp(f.dtype, "F32") != 0) {
        g_err = "device tower: " + name + " is not an F32 tensor of the mmproj";
        return false;
    }
    *p = (const float*)f.data;
    return true;
}

}  // namespace

int g4v_encode_device(gemma4_vision_t* m, const float* pixels, const int32_t* pos, int n_patches, int n_soft, float* out,
                      g4v_stage_fn stage, void* ud) {
    if (!m || !pixels || !pos || !out || n_patches <= 0) {
        g_err = "g4v_encode_device: NULL argument or no patches";
        return -1;
    }
    if (!m->g) {
        g_err = "g4v_encode_device: the tower must be opened from the mmproj GGUF";
        return -1;
    }
    if (!sddev::enabled()) {
        g_err = "g4v_encode_device: no device";
        return -1;
    }
    if (m->head_dim != 72) {
        g_err = "g4v_encode_device: head dim " + std::to_string(m->head_dim) + " (the device attention is for 72)";
        return -1;
    }
    std::lock_guard<std::recursive_mutex> lock(sddev::run_mutex());
    if (!m->dev_map) {
        size_t bytes = 0;
        const void* base = gguf_map_base(m->g, &bytes);
        if (!base || gguf_n_maps(m->g) != 1) {
            g_err = "g4v_encode_device: the mmproj must be one mapping";
            return -1;
        }
        if (!sddev::register_weights(base, bytes)) {
            g_err = "g4v_encode_device: cannot register the mmproj's weights with the device";
            return -1;
        }
        m->map_base = base;
        m->dev_map = true;
    }
    const int N = n_patches, H = m->hidden, D = m->head_dim, NH = m->heads, HD = NH * D, FF = m->inter, TH = m->text_hidden;
    const float eps = kEps, root = std::sqrt((float)H);
    const int64_t length = N / (kPool * kPool);
    const std::string P = kPrefix;

    /* the weights, in place */
    const float *patch_w, *pos_table, *std_bias, *std_scale, *emb_w;
    if (!dev_weight(m, P + "patch_embedder.input_proj.weight", &patch_w) ||
        !dev_weight(m, P + "patch_embedder.position_embedding_table", &pos_table) ||
        !dev_weight(m, P + "std_bias", &std_bias) || !dev_weight(m, P + "std_scale", &std_scale) ||
        !dev_weight(m, kEmbed, &emb_w))
        return -1;
    struct DevLayer {
        const float *q, *k, *v, *o, *q_norm, *k_norm, *gate, *up, *down, *ln_in, *ln_post_attn, *ln_pre_ff, *ln_post_ff;
    };
    std::vector<DevLayer> dl(m->layers);
    for (int i = 0; i < m->layers; i++) {
        const std::string b = P + "encoder.layers." + std::to_string(i) + ".";
        DevLayer& L = dl[i];
        if (!dev_weight(m, b + "self_attn.q_proj.linear.weight", &L.q) ||
            !dev_weight(m, b + "self_attn.k_proj.linear.weight", &L.k) ||
            !dev_weight(m, b + "self_attn.v_proj.linear.weight", &L.v) ||
            !dev_weight(m, b + "self_attn.o_proj.linear.weight", &L.o) ||
            !dev_weight(m, b + "self_attn.q_norm.weight", &L.q_norm) ||
            !dev_weight(m, b + "self_attn.k_norm.weight", &L.k_norm) ||
            !dev_weight(m, b + "mlp.gate_proj.linear.weight", &L.gate) ||
            !dev_weight(m, b + "mlp.up_proj.linear.weight", &L.up) ||
            !dev_weight(m, b + "mlp.down_proj.linear.weight", &L.down) ||
            !dev_weight(m, b + "input_layernorm.weight", &L.ln_in) ||
            !dev_weight(m, b + "post_attention_layernorm.weight", &L.ln_post_attn) ||
            !dev_weight(m, b + "pre_feedforward_layernorm.weight", &L.ln_pre_ff) ||
            !dev_weight(m, b + "post_feedforward_layernorm.weight", &L.ln_post_ff))
            return -1;
    }

    /* the image's rows (2 * (x - 0.5), as the host does) and its positions, written into shared memory */
    DevBuf<float> px((size_t)N * kPatchIn, false);
    for (size_t i = 0; i < (size_t)N * kPatchIn; i++) px.get()[i] = 2.f * (pixels[i] - 0.5f);
    DevBuf<int> posd((size_t)2 * N, false);
    std::memcpy(posd.get(), pos, sizeof(int32_t) * 2 * (size_t)N);

    DevBuf<float> h((size_t)N * H, false), xn((size_t)N * H, false), q((size_t)N * HD, false), k((size_t)N * HD, false),
        v((size_t)N * HD, false), att((size_t)N * HD, false), ao((size_t)N * H, false), mid((size_t)N * FF, false),
        mid2((size_t)N * FF, false), mo((size_t)N * H, false);
    sddev::linear_f32_tiled(px.get(), N, patch_w, kPatchIn, H, nullptr, h.get());
    sddev::g4v_pos_add(h.get(), N, H, pos_table, m->pos_size, posd.get());
    emit(stage, ud, "patch_embed", h.get(), N, H);

    for (int li = 0; li < m->layers; li++) {
        const DevLayer& L = dl[li];
        sddev::g4v_rms(h.get(), H, H, 1, L.ln_in, eps, xn.get(), H, N);
        sddev::linear_f32_tiled(xn.get(), N, L.q, H, HD, nullptr, q.get());
        sddev::linear_f32_tiled(xn.get(), N, L.k, H, HD, nullptr, k.get());
        sddev::linear_f32_tiled(xn.get(), N, L.v, H, HD, nullptr, v.get());
        sddev::g4v_rms(q.get(), HD, D, NH, L.q_norm, eps, q.get(), HD, N);
        sddev::g4v_rms(k.get(), HD, D, NH, L.k_norm, eps, k.get(), HD, N);
        sddev::g4v_rms(v.get(), HD, D, NH, nullptr, eps, v.get(), HD, N);
        sddev::g4v_rope(q.get(), N, NH, D, posd.get(), (float)kRopeBase);
        sddev::g4v_rope(k.get(), N, NH, D, posd.get(), (float)kRopeBase);
        sddev::g4v_attn72(q.get(), k.get(), v.get(), posd.get(), N, NH, att.get());
        sddev::linear_f32_tiled(att.get(), N, L.o, HD, H, nullptr, ao.get());
        sddev::g4v_rms(ao.get(), H, H, 1, L.ln_post_attn, eps, ao.get(), H, N);
        sddev::add(h.get(), ao.get(), (size_t)N * H);
        sddev::g4v_rms(h.get(), H, H, 1, L.ln_pre_ff, eps, xn.get(), H, N);
        sddev::linear_f32_tiled(xn.get(), N, L.gate, H, FF, nullptr, mid.get());
        sddev::linear_f32_tiled(xn.get(), N, L.up, H, FF, nullptr, mid2.get());
        sddev::audio_gelu_tanh_mul(mid.get(), mid2.get(), (size_t)N * FF);
        sddev::linear_f32_tiled(mid.get(), N, L.down, FF, H, nullptr, mo.get());
        sddev::g4v_rms(mo.get(), H, H, 1, L.ln_post_ff, eps, mo.get(), H, N);
        sddev::add(h.get(), mo.get(), (size_t)N * H);
        char name[32];
        std::snprintf(name, sizeof name, "layer_%02d", li);
        emit(stage, ud, name, h.get(), N, H);
    }

    /* the pooler's cells: as in g4v_encode (every patch marks its cell, the padding adds nothing) */
    int max_x = 0;
    for (int t = 0; t < N; t++) max_x = std::max(max_x, std::max(0, (int)pos[2 * t]));
    max_x += 1;
    std::vector<char> used(length, 0);
    for (int t = 0; t < N; t++) {
        const int px_ = std::max(0, (int)pos[2 * t]), py_ = std::max(0, (int)pos[2 * t + 1]);
        const int64_t cell = (px_ / kPool) + (int64_t)(max_x / kPool) * (py_ / kPool);
        if (cell < 0 || cell >= length) {
            g_err = "g4v_encode_device: a patch falls outside the pooler's cells";
            return -1;
        }
        used[cell] = 1;
    }
    std::vector<int> kept;
    for (int64_t c = 0; c < length; c++)
        if (used[c]) kept.push_back((int)c);
    if ((int)kept.size() != n_soft) {
        g_err = "g4v_encode_device: the image gives " + std::to_string(kept.size()) + " soft tokens, not " + std::to_string(n_soft);
        return -1;
    }
    DevBuf<float> cells((size_t)length * H, true);
    DevBuf<int> keptd(kept.size(), false);
    std::memcpy(keptd.get(), kept.data(), sizeof(int) * kept.size());
    sddev::g4v_cell_add(h.get(), N, H, posd.get(), max_x, cells.get());
    DevBuf<float> pooled((size_t)n_soft * H, false), pn((size_t)n_soft * H, false), so((size_t)n_soft * TH, false);
    sddev::g4v_pool_out(cells.get(), keptd.get(), n_soft, H, root, std_bias, std_scale, pooled.get());
    emit(stage, ud, "pooled", pooled.get(), n_soft, H);

    /* the embedder: RMSNorm without a scale, then the projection to the language model's width */
    sddev::g4v_rms(pooled.get(), H, H, 1, nullptr, eps, pn.get(), H, n_soft);
    sddev::linear_f32_tiled(pn.get(), n_soft, emb_w, H, TH, nullptr, so.get());
    std::memcpy(out, so.get(), sizeof(float) * (size_t)n_soft * TH);
    emit(stage, ud, "soft_tokens", out, n_soft, TH);
    return 0;
}
