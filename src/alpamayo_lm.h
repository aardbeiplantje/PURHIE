/* Alpamayo 2 Super's backbone text model on the device (vlm.model.language_model: Qwen3-VL text, 64 layers of width 5120, 64 query and
 * 8 KV heads of 128, SwiGLU 25600, M-RoPE with the sections [24, 20, 20] (text rows: plain rotate-half at their positions), per-head QK
 * norm, the final norm). Stage 3 of the port: the layers are checked one at a time against the reference (tools/alpamayo2/lm_layer_ref.py);
 * the prefill (causal, the whole prompt at once) is limited to 64 tokens for now (the engine's causal attention takes at most 64 rows). */
#ifndef ALPAMAYO_LM_H
#define ALPAMAYO_LM_H

#include "zimage_dit.h"

#include <vector>

namespace alpamayo {

class Backbone {
public:
    Backbone() = default;
    ~Backbone();
    Backbone(const Backbone&) = delete;
    Backbone& operator=(const Backbone&) = delete;

    /* the first `layers` decoder layers ("vlm.model.language_model.layers.N.*") and the final norm, read from the files (their device
     * registration is the caller's). Returns false (with a message) when a tensor is missing or of the wrong shape. */
    bool load(const std::vector<const zimage::SafeTensors*>& files, int layers);

    /* the layers over T tokens at text positions 0..T-1 (causal): hidden [T][5120] in, out [T][5120] after the final norm; T <= 64 */
    bool prefill(const float* hidden, int T, float* out);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace alpamayo

#endif /* ALPAMAYO_LM_H */
