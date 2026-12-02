/* The vision tower's weights and hyperparameters: vision.cpp loads them (the host reference), vision_gpu.cpp runs the device
 * path on the same pointers. Not part of the C API (vision.h). */
#ifndef VISION_INTERNAL_H
#define VISION_INTERNAL_H

#include "gguf_mmap.h"

#include <memory>
#include <string>
#include <vector>

struct VBlock {
    const float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    const float *qkv_w, *qkv_b, *out_w, *out_b;
    const float *up_w, *up_b, *down_w, *down_b;
};

struct vision_model {
    gguf_model_t* g = nullptr;
    int depth = 0, n_embd = 0, n_ff = 0, n_head = 0, patch = 0, tpatch = 0, merge = 0, n_out = 0, n_pos = 0, n_side = 0;
    int in_dim = 0;  // C * T * P * P: a pixel row
    float eps = 1e-6f;
    float img_mean = 0.5f, img_std = 0.5f;
    bool gelu_tanh = true;  // the blocks' MLP (config.hidden_act); the merger's GELU is exact
    const float *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr;
    const float *post_w = nullptr, *post_b = nullptr, *fc1_w = nullptr, *fc1_b = nullptr, *fc2_w = nullptr, *fc2_b = nullptr;
    std::vector<VBlock> blocks;
    /* the file's mapping, registered with the device by vision_gpu.cpp: unregistered when this is reset (before the close) */
    std::shared_ptr<const void> dev_map;
    ~vision_model() {
        dev_map.reset();
        if (g) gguf_mmap_close(g);
    }
};

/* vision.cpp's error state (vision_last_error), for the device path */
void vision_set_error(const std::string& s);
/* torch.linspace(0, end, steps)[i] as vision.cpp computes it (the position embedding's coordinates) */
float vision_linspace(int i, int steps, float end);

#endif /* VISION_INTERNAL_H */
