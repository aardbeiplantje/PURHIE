/* Alpamayo 2 Super's backbone text model on the device (vlm.model.language_model: Qwen3-VL text, 64 layers of width 5120, 64 query and
 * 8 KV heads of 128, SwiGLU 25600, M-RoPE with the sections [24, 20, 20] (text rows: plain rotate-half at their positions), per-head QK
 * norm, the final norm). Stage 3 of the port: the layers are checked one at a time against the reference (tools/alpamayo2/lm_layer_ref.py);
 * the prefill (causal, the whole prompt at once) takes up to 8192 tokens (the attention's shared scores). */
#ifndef ALPAMAYO_LM_H
#define ALPAMAYO_LM_H

#include "zimage_dit.h"

#include <array>
#include <vector>

namespace alpamayo {

/* The M-RoPE positions of a sequence (Qwen3-VL get_rope_index, for one sequence): types[t] is 0 for a text token, 1 for an image
 * token; grids: one {T, H, W} per image, in order (their patches, before the merge); merge: the spatial merge (2). Returns the three
 * streams pos[0..2][t] (temporal, height, width) and the rope delta (max position + 1 - length: the decode's offset). */
void mrope_positions(const std::vector<int>& types, const std::vector<std::array<int, 3>>& grids, int merge, std::vector<int> pos[3],
                     int& delta);

/* the rotary cos and sin of T rows with M-RoPE positions pos3[3][T] (interleaved sections [24, 20, 20]): cs, sn [T][64] (the first
 * half of the head's 128: the device's rotate-half uses them for both halves) */
void mrope_tables(const int* pos3, int T, float* cs, float* sn);

class Backbone {
public:
    Backbone() = default;
    ~Backbone();
    Backbone(const Backbone&) = delete;
    Backbone& operator=(const Backbone&) = delete;

    /* the first `layers` decoder layers ("vlm.model.language_model.layers.N.*") and the final norm, read from the files (their device
     * registration is the caller's). Returns false (with a message) when a tensor is missing or of the wrong shape. */
    bool load(const std::vector<const zimage::SafeTensors*>& files, int layers);

    /* the layers over T tokens (causal): hidden [T][5120] in, out [T][5120] after the final norm; T <= 8192. pos3 [3][T]: the M-RoPE
     * positions (nullptr: text positions 0..T-1). kcache, vcache (optional): [layers][T][8][128] out, the layers' keys (after the
     * RoPE and the norm) and values: the expert's cache rows */
    bool prefill(const float* hidden, int T, float* out, const int* pos3 = nullptr, float* kcache = nullptr, float* vcache = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace alpamayo

#endif /* ALPAMAYO_LM_H */
