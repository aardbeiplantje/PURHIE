/* The vision tower on the device (vision.h's vision_encode_device): the steps and the order of vision.cpp's vision_encode, with the
 * activations in shared device memory (sddev::alloc) and the F32 weights read in place from the mmproj's mapping, registered once
 * with the device (AGENTS.md: no copies of the weights). The host builds only the per-image tables: the pixel rows' copy in, the
 * position embedding's four corners and weights, the rotary angles. The blocks are device ops: linear_f32; LayerNorm as
 * layer_norm_plain then ss_affine; dino_rope on q and k (rotate_half); attention_wmma_f32 (full attention within the image, FP16
 * operands with FP32 accumulation on the tensor cores; SD_ATTN_WMMA=0 gives the FP32 attention_f32_strided); the GELU and the
 * residual adds. */
#include "vision.h"
#include "vision_internal.h"
#include "gguf_mmap.h"
#include "sd_device.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <vector>

namespace {

/* a device buffer of count elements of T: shared memory that the device and the host both reach (sddev::alloc). Every element
 * is written before it is read, so it is not zeroed. */
template <typename T>
class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t count) : n_(count), p_(static_cast<T*>(sddev::alloc(sizeof(T) * count, false))) {}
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

/* the mmproj's mapping, registered with the device once per model; it is unregistered when the model closes */
bool register_map(vision_model* vm) {
    if (vm->dev_map) return true;
    size_t bytes = 0;
    const void* base = gguf_map_base(vm->g, &bytes);
    if (!base || gguf_n_maps(vm->g) != 1) {
        vision_set_error("vision device: the mmproj must be one mapping");
        return false;
    }
    if (!sddev::register_weights(base, bytes)) {
        vision_set_error("vision device: cannot register the mmproj's weights with the device");
        return false;
    }
    vm->dev_map = std::shared_ptr<const void>(base, [](const void* p) { sddev::unregister_weights(p); });
    return true;
}

}  // namespace

extern "C" int vision_encode_device(vision_model_t* vmh, const float* pixels, int h, int w, float* out, vision_stage_fn stage,
                                    void* ud) {
    vision_model* vm = vmh;
    if (!vm || !pixels || !out) {
        vision_set_error("vision_encode_device: NULL argument");
        return -1;
    }
    const int m = vm->merge, D = vm->n_embd, H = vm->n_head, hd = D / H, FF = vm->n_ff;
    if (h <= 0 || w <= 0 || h % m || w % m) {
        vision_set_error("vision_encode_device: the grid must be a positive multiple of the merge");
        return -1;
    }
    if (hd % 4 != 0) {
        vision_set_error("vision_encode_device: the head width must be a multiple of 4 (the rotary's 2-D split)");
        return -1;
    }
    if (!sddev::enabled()) {
        vision_set_error("vision_encode_device: no device");
        return -1;
    }
    std::lock_guard<std::recursive_mutex> lock(sddev::run_mutex());
    try {
        if (!register_map(vm)) return -1;
        const int N = h * w, G = N / (m * m), M = D * m * m, O = vm->n_out, S = vm->n_side, in_dim = vm->in_dim;

        /* the tables of the image, as vision.cpp builds them: the rows in the merger's order (merged blocks, then the m x m patches
         * inside each), the position embedding's corners and weights (fast_pos_embed_interpolate), the rotary cos / sin */
        std::vector<int> row_of(N), col_of(N);
        for (int hb = 0; hb < h / m; ++hb)
            for (int wb = 0; wb < w / m; ++wb)
                for (int ir = 0; ir < m; ++ir)
                    for (int ic = 0; ic < m; ++ic) {
                        const int t = ((hb * (w / m) + wb) * m + ir) * m + ic;
                        row_of[t] = hb * m + ir;
                        col_of[t] = wb * m + ic;
                    }
        const int half = hd / 2, nf = hd / 4;
        std::vector<float> inv(nf);
        for (int j = 0; j < nf; ++j) inv[j] = 1.f / std::pow(10000.f, (float)(2 * j) / (float)half);

        DevBuf<int> idx((size_t)N * 4);
        DevBuf<float> wts((size_t)N * 4), cs((size_t)N * hd), sn((size_t)N * hd);
        for (int t = 0; t < N; ++t) {
            const int hh = row_of[t], ww = col_of[t];
            const float hi = vision_linspace(hh, h, (float)(S - 1)), wi = vision_linspace(ww, w, (float)(S - 1));
            const int hf = (int)hi, wf = (int)wi;
            const int hc = std::min(hf + 1, S - 1), wc = std::min(wf + 1, S - 1);
            const float dh = hi - (float)hf, dw = wi - (float)wf;
            const float wt[4] = {(1.f - dh) * (1.f - dw), (1.f - dh) * dw, dh * (1.f - dw), dh * dw};
            const int ix[4] = {hf * S + wf, hf * S + wc, hc * S + wf, hc * S + wc};
            for (int k = 0; k < 4; ++k) {
                idx.get()[4 * t + k] = ix[k];
                wts.get()[4 * t + k] = wt[k];
            }
            /* emb = [row (nf), col (nf), row (nf), col (nf)] */
            float* c = cs.get() + (size_t)t * hd;
            float* s = sn.get() + (size_t)t * hd;
            for (int j = 0; j < nf; ++j) {
                const float a = (float)row_of[t] * inv[j], b = (float)col_of[t] * inv[j];
                c[j] = std::cos(a), s[j] = std::sin(a);
                c[nf + j] = std::cos(b), s[nf + j] = std::sin(b);
                c[2 * nf + j] = c[j], s[2 * nf + j] = s[j];
                c[3 * nf + j] = c[nf + j], s[3 * nf + j] = s[nf + j];
            }
        }

        DevBuf<float> px((size_t)N * in_dim), X((size_t)N * D), h1((size_t)N * D), qkv((size_t)N * 3 * D), att((size_t)N * D),
            tmp((size_t)N * D), mlp((size_t)N * FF), f1((size_t)G * M), mo((size_t)G * O);
        std::memcpy(px.get(), pixels, sizeof(float) * (size_t)N * in_dim);

        /* the patch embedding (the image processor's merge order), the stage, then the position embedding */
        sddev::linear_f32_tiled(px.get(), N, vm->patch_w, in_dim, D, vm->patch_b, X.get());
        if (stage) stage("patch_embed", X.get(), N, D, ud);
        sddev::pos_interp_add(X.get(), N, D, vm->pos, idx.get(), wts.get());

        for (int l = 0; l < vm->depth; ++l) {
            const VBlock& k = vm->blocks[l];
            sddev::layer_norm_plain(X.get(), N, D, vm->eps, h1.get());
            sddev::ss_affine(h1.get(), N, D, k.ln1_w, k.ln1_b);
            sddev::linear_f32_tiled(h1.get(), N, k.qkv_w, D, 3 * D, k.qkv_b, qkv.get());
            /* the rotary on q and k (the rows are [q (H x hd), k, v]); v takes none */
            sddev::dino_rope(qkv.get(), N, 0, 3 * D, H, hd, cs.get(), sn.get());
            sddev::dino_rope(qkv.get() + D, N, 0, 3 * D, H, hd, cs.get(), sn.get());
            sddev::attention_wmma_f32(qkv.get(), 3 * D, N, qkv.get() + D, 3 * D, qkv.get() + 2 * D, 3 * D, N, D, H, att.get());
            sddev::linear_f32_tiled(att.get(), N, k.out_w, D, D, k.out_b, tmp.get());
            sddev::add(X.get(), tmp.get(), (size_t)N * D);

            sddev::layer_norm_plain(X.get(), N, D, vm->eps, h1.get());
            sddev::ss_affine(h1.get(), N, D, k.ln2_w, k.ln2_b);
            sddev::linear_f32_tiled(h1.get(), N, k.up_w, D, FF, k.up_b, mlp.get());
            if (vm->gelu_tanh)
                sddev::gelu_tanh(mlp.get(), (size_t)N * FF);
            else
                sddev::audio_gelu_erf(mlp.get(), (size_t)N * FF);
            sddev::linear_f32_tiled(mlp.get(), N, k.down_w, FF, D, k.down_b, tmp.get());
            sddev::add(X.get(), tmp.get(), (size_t)N * D);
            if (l == 0 && stage) stage("block0", X.get(), N, D, ud);
        }

        /* the merger: LayerNorm per patch; the m x m consecutive rows of a block are one row of M: fc1, the exact GELU, fc2 */
        sddev::layer_norm_plain(X.get(), N, D, vm->eps, h1.get());
        sddev::ss_affine(h1.get(), N, D, vm->post_w, vm->post_b);
        sddev::linear_f32_tiled(h1.get(), G, vm->fc1_w, M, M, vm->fc1_b, f1.get());
        sddev::audio_gelu_erf(f1.get(), (size_t)G * M);
        sddev::linear_f32_tiled(f1.get(), G, vm->fc2_w, M, O, vm->fc2_b, mo.get());
        if (stage) stage("merged", mo.get(), G, O, ud);
        std::memcpy(out, mo.get(), sizeof(float) * (size_t)G * O);
        return 0;
    } catch (const std::exception& e) {
        vision_set_error(e.what());
        return -1;
    }
}
