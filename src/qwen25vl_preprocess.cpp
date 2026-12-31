/* The Qwen2.5-VL image processor on the engine: see qwen25vl_preprocess.h. The steps of transformers' Qwen2VLImageProcessor (torchvision
 * backend): smart_resize (Python's round, half to even); the resize as torchvision's antialiased bicubic on a float image (the taps of
 * ATen's compute_indices_weights_aa: support 2 input pixels when upsampling, the cubic kernel with a = -0.5, normalised per output);
 * torchvision rounds the result to 8 bits; the fused rescale and normalise of float32 (x - mean * 255) / (std * 255); the patch rows in
 * the processor's merge order (a view and permute of the frame, the temporal pair the same frame). */
#include "qwen25vl_preprocess.h"

#include "trellis_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace qwen25vl {

namespace {

const int FACTOR = 28;               /* patch 14 x merge 2 */
const double MIN_PIXELS = 3136, MAX_PIXELS = 12845056;
const float MEAN[3] = {0.48145466f, 0.4578275f, 0.40821073f}, STD[3] = {0.26862954f, 0.26130258f, 0.27577711f};
const double RESCALE = 0.00392156862745098;  /* the rescale factor of preprocessor_config (1 / 255) */
const int PATCH = 14, TEMPORAL = 2, MERGE = 2, ROW = 3 * TEMPORAL * PATCH * PATCH;

/* smart_resize (transformers' image_processing_qwen2_vl.py) */
bool smart_resize(int height, int width, double max_pixels, int& h_bar, int& w_bar) {
    if (std::max(height, width) > 200 * std::min(height, width)) return false;
    h_bar = (int)std::nearbyint((double)height / FACTOR) * FACTOR;
    w_bar = (int)std::nearbyint((double)width / FACTOR) * FACTOR;
    if ((double)h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((double)height * width / max_pixels);
        h_bar = std::max(FACTOR, (int)std::floor(height / beta / FACTOR) * FACTOR);
        w_bar = std::max(FACTOR, (int)std::floor(width / beta / FACTOR) * FACTOR);
    } else if ((double)h_bar * w_bar < MIN_PIXELS) {
        const double beta = std::sqrt(MIN_PIXELS / ((double)height * width));
        h_bar = (int)std::ceil(height * beta / FACTOR) * FACTOR;
        w_bar = (int)std::ceil(width * beta / FACTOR) * FACTOR;
    }
    return true;
}

}  // namespace

bool preprocess_image(const unsigned char* rgba, int w, int h, std::vector<float>& pixels, int& gh, int& gw,
                      int max_patches) {
    const double max_pixels = max_patches > 0 ? std::min(MAX_PIXELS, (double)max_patches * PATCH * PATCH) : MAX_PIXELS;
    int H = 0, W = 0;
    if (!rgba || w < 1 || h < 1 || !smart_resize(h, w, max_pixels, H, W)) return false;
    gh = H / PATCH;
    gw = W / PATCH;
    /* the RGB picture (the alpha dropped), resized in 8 bits: torch's uint8 resize runs Pillow's fixed-point bicubic (trellis::resize_pillow8)
     * for the uint8 tensor the processor gets, so its rounding is the same */
    std::vector<uint8_t> rgb((size_t)h * w * 3);
    for (size_t i = 0; i < (size_t)h * w; ++i)
        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = rgba[i * 4 + c];
    const std::vector<uint8_t> small = trellis::resize_pillow8(rgb.data(), w, h, 3, W, H, trellis::PilFilter::Bicubic);
    /* the normalised values: torchvision's (x - mean) / std with the fused scale: mean * 255 and std * 255 in float32 */
    float mean255[3], std255[3];
    for (int c = 0; c < 3; ++c) {
        mean255[c] = (float)((float)MEAN[c] * (float)(1.0 / RESCALE));
        std255[c] = (float)((float)STD[c] * (float)(1.0 / RESCALE));
    }
    pixels.assign((size_t)gh * gw * ROW, 0.0f);
    for (int c = 0; c < 3; ++c) {
        /* the patch rows: row (br, bc, mh, mw) of the merge order; the features (channel, temporal, patch row, patch column) */
        for (int br = 0; br < gh / MERGE; ++br)
            for (int bc = 0; bc < gw / MERGE; ++bc)
                for (int mh = 0; mh < MERGE; ++mh)
                    for (int mw = 0; mw < MERGE; ++mw) {
                        const int row = ((br * (gw / MERGE) + bc) * MERGE + mh) * MERGE + mw;
                        for (int t = 0; t < TEMPORAL; ++t)
                            for (int ph = 0; ph < PATCH; ++ph)
                                for (int pw = 0; pw < PATCH; ++pw) {
                                    const int Y = (br * MERGE + mh) * PATCH + ph, X = (bc * MERGE + mw) * PATCH + pw;
                                    const float v = (float)small[((size_t)Y * W + X) * 3 + c];
                                    pixels[(size_t)row * ROW + ((size_t)c * TEMPORAL + t) * PATCH * PATCH + ph * PATCH + pw] =
                                        (v - mean255[c]) / std255[c];
                                }
                    }
    }
    return true;
}

}  // namespace qwen25vl
