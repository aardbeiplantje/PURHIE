/* The Gemma 3 vision tower and projector on the device (see gemma3_vision.h). One device op a step: the linears
 * sddev::linear_f32_tiled (with their biases), the LayerNorms sddev::audio_layer_norm_f32, the attention g4v_attn72 (the
 * queries scaled by 1 / sqrt(72) first: the kernel's scale is 1), the GELU sddev::gelu_tanh, the residuals sddev::add, the
 * pooling g3v_avg_pool, the soft-token norm g4v_rms (its weight stored as 1 + w). The activations are shared device memory
 * (sddev::alloc); the host writes the patch rows only. */
#include "gemma3_vision.h"
#include "gguf_mmap.h"
#include "sd_device.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

thread_local std::string g_err;

template <typename T>
class DevBuf {
public:
    explicit DevBuf(size_t count, bool zero = false) : n_(count), p_(static_cast<T*>(sddev::alloc(sizeof(T) * count, zero))) {}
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

}  // namespace

struct gemma3_vision {
    gguf_model_t* g = nullptr;
    const void* map_base = nullptr;
    bool dev_map = false;
    int hidden = 0, layers = 0, heads = 0, inter = 0, image_size = 0, patch = 0, n_soft = 0, text_hidden = 0;
    float eps = 1e-6f;
    struct Layer {
        const float *ln1_w, *ln1_b, *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b, *ln2_w, *ln2_b, *up_w, *up_b, *down_w, *down_b;
    };
    std::vector<Layer> L;
    const float *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr, *post_w = nullptr, *post_b = nullptr;
    const float *norm_w = nullptr, *proj_w = nullptr;
};

/* an F32 tensor of the mmproj with the element count it must have */
static bool tensor(gemma3_vision_t* m, const std::string& name, size_t count, const float** p) {
    size_t bytes = 0;
    const void* d = gguf_mmap_get_tensor(m->g, name.c_str(), &bytes);
    if (!d) {
        g_err = "gemma3 vision: the mmproj has no " + name;
        return false;
    }
    if (bytes != count * sizeof(float)) {
        g_err = "gemma3 vision: " + name + " has " + std::to_string(bytes) + " bytes, not " + std::to_string(count) +
                " F32 values";
        return false;
    }
    *p = (const float*)d;
    return true;
}

gemma3_vision_t* g3v_open(const char* path) {
    if (!path) {
        g_err = "g3v_open: NULL path";
        return nullptr;
    }
    gemma3_vision_t* m = new gemma3_vision_t();
    m->g = gguf_mmap_open(path);
    if (!m->g) {
        g_err = std::string("g3v_open: cannot open ") + path;
        delete m;
        return nullptr;
    }
    uint32_t tokens = 256;
    for (int64_t i = 0; i < gguf_n_kv(m->g); i++) {
        const char* k = gguf_kv_key(m->g, i);
        if (std::strncmp(k, "gemma3_vision.", 14) != 0) continue;
        const std::string key = k + 14;
        uint32_t u = 0;
        float f = 0;
        if (key == "layer_norm_epsilon") {
            if (gguf_kv_get_f32(m->g, i, &f) == 0) m->eps = f;
            continue;
        }
        if (gguf_kv_get_u32(m->g, i, &u) != 0) continue;
        if (key == "block_count") m->layers = (int)u;
        else if (key == "embedding_length") m->hidden = (int)u;
        else if (key == "feed_forward_length") m->inter = (int)u;
        else if (key == "attention.head_count") m->heads = (int)u;
        else if (key == "image_size") m->image_size = (int)u;
        else if (key == "patch_size") m->patch = (int)u;
        else if (key == "mm_tokens_per_image") tokens = u;
        else if (key == "projection_dim") m->text_hidden = (int)u;
    }
    const int side = m->patch > 0 ? m->image_size / m->patch : 0;
    const int ps = (int)std::lround(std::sqrt((double)tokens));
    if (m->layers <= 0 || m->hidden <= 0 || m->inter <= 0 || m->heads <= 0 || side <= 0 || m->text_hidden <= 0 ||
        side * m->patch != m->image_size || ps * ps != (int)tokens || side % ps != 0) {
        g_err = std::string("g3v_open: ") + path + " is not a Gemma 3 vision mmproj (gemma3_vision.* missing or inconsistent)";
        g3v_close(m);
        return nullptr;
    }
    if (m->hidden != m->heads * 72) {
        g_err = "g3v_open: head width " + std::to_string(m->hidden / m->heads) + " (the device attention is for 72)";
        g3v_close(m);
        return nullptr;
    }
    m->n_soft = (int)tokens;
    const size_t H = m->hidden, FF = m->inter, N = (size_t)side * side, PIN = (size_t)3 * m->patch * m->patch;
    bool ok = tensor(m, "v.patch_embd.weight", H * PIN, &m->patch_w) && tensor(m, "v.patch_embd.bias", H, &m->patch_b) &&
              tensor(m, "v.position_embd.weight", N * H, &m->pos) && tensor(m, "v.post_ln.weight", H, &m->post_w) &&
              tensor(m, "v.post_ln.bias", H, &m->post_b) && tensor(m, "mm.soft_emb_norm.weight", H, &m->norm_w) &&
              tensor(m, "mm.input_projection.weight", H * m->text_hidden, &m->proj_w);
    m->L.resize(m->layers);
    for (int i = 0; ok && i < m->layers; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        auto& L = m->L[i];
        ok = tensor(m, b + "ln1.weight", H, &L.ln1_w) && tensor(m, b + "ln1.bias", H, &L.ln1_b) &&
             tensor(m, b + "attn_q.weight", H * H, &L.q_w) && tensor(m, b + "attn_q.bias", H, &L.q_b) &&
             tensor(m, b + "attn_k.weight", H * H, &L.k_w) && tensor(m, b + "attn_k.bias", H, &L.k_b) &&
             tensor(m, b + "attn_v.weight", H * H, &L.v_w) && tensor(m, b + "attn_v.bias", H, &L.v_b) &&
             tensor(m, b + "attn_out.weight", H * H, &L.o_w) && tensor(m, b + "attn_out.bias", H, &L.o_b) &&
             tensor(m, b + "ln2.weight", H, &L.ln2_w) && tensor(m, b + "ln2.bias", H, &L.ln2_b) &&
             tensor(m, b + "ffn_up.weight", FF * H, &L.up_w) && tensor(m, b + "ffn_up.bias", FF, &L.up_b) &&
             tensor(m, b + "ffn_down.weight", H * FF, &L.down_w) && tensor(m, b + "ffn_down.bias", H, &L.down_b);
    }
    if (!ok) {
        g3v_close(m);
        return nullptr;
    }
    return m;
}

void g3v_close(gemma3_vision_t* m) {
    if (!m) return;
    if (m->dev_map) sddev::unregister_weights(m->map_base);
    if (m->g) gguf_mmap_close(m->g);
    delete m;
}

const char* g3v_last_error(void) { return g_err.c_str(); }
int g3v_image_size(const gemma3_vision_t* m) { return m->image_size; }
int g3v_n_soft(const gemma3_vision_t* m) { return m->n_soft; }
int g3v_text_hidden(const gemma3_vision_t* m) { return m->text_hidden; }

int g3v_encode_device(gemma3_vision_t* m, const float* pixels, float* out, g3v_stage_fn stage, void* ud) {
    if (!m || !pixels || !out) {
        g_err = "g3v_encode_device: NULL argument";
        return -1;
    }
    if (!sddev::enabled()) {
        g_err = "g3v_encode_device: no device";
        return -1;
    }
    std::lock_guard<std::recursive_mutex> lock(sddev::run_mutex());
    if (!m->dev_map) {
        size_t bytes = 0;
        const void* base = gguf_map_base(m->g, &bytes);
        if (!base || gguf_n_maps(m->g) != 1) {
            g_err = "g3v_encode_device: the mmproj must be one mapping";
            return -1;
        }
        if (!sddev::register_weights(base, bytes)) {
            g_err = "g3v_encode_device: cannot register the mmproj's weights with the device";
            return -1;
        }
        m->map_base = base;
        m->dev_map = true;
    }
    const int P = m->patch, S = m->image_size, side = S / P, N = side * side, H = m->hidden, FF = m->inter, NH = m->heads;
    const int PIN = 3 * P * P, TH = m->text_hidden, NS = m->n_soft, k = side / (int)std::lround(std::sqrt((double)NS));
    auto emit = [&](const char* name, const float* d, int64_t rows, int64_t cols) {
        if (stage) stage(name, d, rows, cols, ud);
    };

    /* the patch rows: patch (py, px) as the convolution reads it, channel, then row, then column (the weight's
     * [out][3][P][P] order) */
    DevBuf<float> rows((size_t)N * PIN);
    for (int py = 0; py < side; py++)
        for (int px = 0; px < side; px++) {
            float* r = rows.get() + ((size_t)py * side + px) * PIN;
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < P; y++)
                    std::memcpy(r + (c * P + y) * P, pixels + ((size_t)c * S + py * P + y) * S + px * P, sizeof(float) * P);
        }
    /* every position is a real patch: the attention's padding test (x, y both -1) never holds */
    DevBuf<int> pos((size_t)2 * N, true);

    DevBuf<float> h((size_t)N * H), xn((size_t)N * H), q((size_t)N * H), kk((size_t)N * H), v((size_t)N * H),
        att((size_t)N * H), ao((size_t)N * H), mid((size_t)N * FF);
    sddev::linear_f32_tiled(rows.get(), N, m->patch_w, PIN, H, m->patch_b, h.get());
    sddev::add(h.get(), m->pos, (size_t)N * H);
    emit("patch_embed", h.get(), N, H);
    const float qs = 1.0f / std::sqrt(72.0f);
    for (int li = 0; li < m->layers; li++) {
        const auto& L = m->L[li];
        sddev::audio_layer_norm_f32(h.get(), N, H, L.ln1_w, L.ln1_b, m->eps, xn.get());
        sddev::linear_f32_tiled(xn.get(), N, L.q_w, H, H, L.q_b, q.get());
        sddev::linear_f32_tiled(xn.get(), N, L.k_w, H, H, L.k_b, kk.get());
        sddev::linear_f32_tiled(xn.get(), N, L.v_w, H, H, L.v_b, v.get());
        sddev::audio_scale(q.get(), qs, (size_t)N * H);
        sddev::g4v_attn72(q.get(), kk.get(), v.get(), pos.get(), N, NH, att.get());
        sddev::linear_f32_tiled(att.get(), N, L.o_w, H, H, L.o_b, ao.get());
        sddev::add(h.get(), ao.get(), (size_t)N * H);
        sddev::audio_layer_norm_f32(h.get(), N, H, L.ln2_w, L.ln2_b, m->eps, xn.get());
        sddev::linear_f32_tiled(xn.get(), N, L.up_w, H, FF, L.up_b, mid.get());
        sddev::gelu_tanh(mid.get(), (size_t)N * FF);
        sddev::linear_f32_tiled(mid.get(), N, L.down_w, FF, H, L.down_b, ao.get());
        sddev::add(h.get(), ao.get(), (size_t)N * H);
        char name[32];
        std::snprintf(name, sizeof name, "layer_%02d", li);
        emit(name, h.get(), N, H);
    }
    sddev::audio_layer_norm_f32(h.get(), N, H, m->post_w, m->post_b, m->eps, xn.get());
    emit("post_ln", xn.get(), N, H);

    /* the projector: the average over k x k patches, the RMS norm (its weight 1 + w), the projection */
    DevBuf<float> pooled((size_t)NS * H), pn((size_t)NS * H), so((size_t)NS * TH);
    sddev::g3v_avg_pool(xn.get(), side, k, H, pooled.get());
    sddev::g4v_rms(pooled.get(), H, H, 1, m->norm_w, m->eps, pn.get(), H, NS);
    sddev::linear_f32_tiled(pn.get(), NS, m->proj_w, H, TH, nullptr, so.get());
    std::memcpy(out, so.get(), sizeof(float) * (size_t)NS * TH);
    emit("soft_tokens", out, NS, TH);
    return 0;
}
