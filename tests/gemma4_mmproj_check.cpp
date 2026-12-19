/* The Gemma 4 vision mmproj (rocm-convert --mmproj, arch gemma4_vision) against its checkpoint: every tensor of the
 * mmproj GGUF must equal the checkpoint's tensor, widened to float (bfloat16 and float16 widen exactly).
 *
 *   gemma4_mmproj_check CHECKPOINT_DIR MMPROJ.gguf
 *
 * Checks all 27 blocks of the tower (13 tensors each) and the 5 top-level tensors, 356 in all. Exit 0 on pass. */
#include "gguf_mmap.h"
#include "safetensors_mmap.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

float to_f32(const char* dtype, const uint8_t* p, size_t i) {
    if (!std::strcmp(dtype, "F32")) {
        float f;
        std::memcpy(&f, p + 4 * i, 4);
        return f;
    }
    if (!std::strcmp(dtype, "BF16")) {
        uint32_t u = (uint32_t)(uint16_t)((const uint16_t*)p)[i] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    return 0.0f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s CHECKPOINT_DIR MMPROJ.gguf\n", argv[0]);
        return 2;
    }
    st_model_t* st = st_open(argv[1]);
    gguf_model_t* g = gguf_mmap_open(argv[2]);
    if (!st || !g) {
        std::fprintf(stderr, "cannot open the checkpoint or the mmproj\n");
        return 2;
    }

    struct Pair {
        std::string gguf, safet;
    };
    std::vector<Pair> pairs = {
        {"v.patch_embd.weight", "model.vision_tower.patch_embedder.input_proj.weight"},
        {"v.position_embd.weight", "model.vision_tower.patch_embedder.position_embedding_table"},
        {"v.std_bias", "model.vision_tower.std_bias"},
        {"v.std_scale", "model.vision_tower.std_scale"},
        {"mm.input_projection.weight", "model.embed_vision.embedding_projection.weight"},
    };
    static const char* kBlk[][2] = {
        {"attn_q.weight", "self_attn.q_proj.linear.weight"},
        {"attn_k.weight", "self_attn.k_proj.linear.weight"},
        {"attn_v.weight", "self_attn.v_proj.linear.weight"},
        {"attn_out.weight", "self_attn.o_proj.linear.weight"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"},
        {"attn_k_norm.weight", "self_attn.k_norm.weight"},
        {"ffn_gate.weight", "mlp.gate_proj.linear.weight"},
        {"ffn_up.weight", "mlp.up_proj.linear.weight"},
        {"ffn_down.weight", "mlp.down_proj.linear.weight"},
        {"ln1.weight", "input_layernorm.weight"},
        {"attn_post_norm.weight", "post_attention_layernorm.weight"},
        {"ffn_norm.weight", "pre_feedforward_layernorm.weight"},
        {"ffn_post_norm.weight", "post_feedforward_layernorm.weight"},
    };
    for (int b = 0; b < 27; b++)
        for (auto& k : kBlk)
            pairs.push_back({"v.blk." + std::to_string(b) + "." + k[0],
                             "model.vision_tower.encoder.layers." + std::to_string(b) + "." + k[1]});

    int bad = 0, checked = 0;
    for (auto& p : pairs) {
        const st_tensor_t* t = st_find(st, p.safet.c_str());
        size_t nbytes = 0;
        const void* data = gguf_mmap_get_tensor(g, p.gguf.c_str(), &nbytes);
        if (!t || !data) {
            std::printf("missing: %s / %s\n", p.gguf.c_str(), p.safet.c_str());
            bad++;
            continue;
        }
        size_t n = (size_t)(nbytes / 4);
        size_t elems = 1;
        for (int d = 0; d < t->ndim; d++) elems *= (size_t)t->shape[d];
        if (n != elems) {
            std::printf("size: %s has %zu values, %s has %zu\n", p.gguf.c_str(), n, p.safet.c_str(), elems);
            bad++;
            continue;
        }
        const float* got = (const float*)data;
        for (size_t i = 0; i < n; i++) {
            float want = to_f32(t->dtype, (const uint8_t*)t->data, i);
            if (std::memcmp(&got[i], &want, 4) != 0) {
                std::printf("differs: %s at %zu: %g vs %g\n", p.gguf.c_str(), i, got[i], want);
                bad++;
                break;
            }
        }
        checked++;
    }
    std::printf("%d of %zu tensors checked, %d problems\n", checked, pairs.size(), bad);
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    gguf_mmap_close(g);
    st_close(st);
    return bad == 0 ? 0 : 1;
}
