/* FLUX.2 klein 4B's transformer on the device (diffusers' Flux2Transformer2DModel with the klein config: 5 double-stream and 20
 * single-stream blocks, width 3072, 24 heads of 128, 4-axis RoPE, no guidance embedding), AGENTS.md rules: the BF16 weights read in
 * place from the mapping, the activations in shared memory, the FP32 ops of the device library. */
#ifndef FLUX2_DIT_H
#define FLUX2_DIT_H

#include "zimage_dit.h"

#include <vector>

namespace flux2 {

/* the streams a stage check compares (token-major, host memory; filled when a Taps pointer is given) */
struct Taps {
    std::vector<float> img_embed, txt_embed, temb;  /* [N][3072], [T][3072], [3072] */
    std::vector<float> dbl0_img, dbl0_txt, dblN_img, dblN_txt;  /* after double block 0 and after the last one */
    std::vector<float> sgl0, sglN;  /* [S][3072]: the joint [text; image] stream after single block 0 and after the last one */
    std::vector<float> norm_out;    /* [N][3072]: the output's AdaLN (the projection's input) */
    std::vector<float> dbl0_attn, dbl0_ff;  /* [N][3072]: double block 0, the image stream's attention output and feed-forward output */
};

/* text [T][7680] (the prompt's conditioning: the text stage's stack, host memory), packed latent [128][h][w] (host memory), t: the
 * pipeline's timestep / 1000 (the transformer multiplies it by 1000); out [128][h][w] (host memory): the velocity, channel-major.
 * Returns false on an error. */
bool dev_dit(const zimage::SafeTensors& st, const float* text, int T, const float* packed, int h, int w, float t, float* out,
             Taps* taps = nullptr);

}  // namespace flux2

#endif /* FLUX2_DIT_H */
