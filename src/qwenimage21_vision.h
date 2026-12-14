/* Qwen-Image 2.1's condition-image encoder: the vision tower of its Qwen3-VL 8B text encoder (transformers' Qwen3VLVisionModel: the
 * patch embedding of 3 x 2 x 16 x 16 pixels, the learned 48 x 48 position table bilinearly interpolated to the grid, 27 blocks of
 * width 1152 with 16 heads of 72, the 2-D rotary positions and the GELU-tanh MLP of 4304; the 2 x 2 merger to the language model's
 * width 4096, and the deepstack mergers after blocks 8, 16 and 24), from the ComfyUI file's BF16 model.visual.* weights in place,
 * on the device. The products are BF16 in and out (hipBLASLt), the residual stream FP32. */
#ifndef QWENIMAGE21_VISION_H
#define QWENIMAGE21_VISION_H

#include "zimage_dit.h"

#include <memory>
#include <string>

namespace qwenimage21 {

const int VISION_OUT = 4096;   /* the merged tokens' width: the language model's */
const int VISION_DEEPSTACK = 3;  /* the deepstack features, added after the language model's layers 0, 1 and 2 */

/* pixels [gh * gw][1536]: the processor's pixel rows in merge order (image_qwen_pixels with patch 16, merge 2, temporal 2, mean and
 * std 0.5); gh and gw even, at most 256. merged [(gh / 2) (gw / 2)][4096] and ds [3][(gh / 2) (gw / 2)][4096] (host). Returns false
 * on an error. */
bool dev_vision21_encode(const zimage::SafeTensors& st, const float* pixels, int gh, int gw, float* merged, float* ds);

/* The same tower under another checkpoint's tensor names and merged width: prefix "model.visual." and out 4096 is Qwen-Image 2.1's
 * (dev_vision21_encode); Alpamayo 2 Super's Qwen3-VL vision tower is prefix "vlm.model.visual." with out 5120 (tools/alpamayo2/vision_ref.py). */
bool dev_vision_encode_as(const zimage::SafeTensors& st, const std::string& prefix, int out, const float* pixels, int gh, int gw, float* merged,
                          float* ds);

/* The same tower in pieces, for a caller that shares the device: begin the patch embedding with the positions (it reads pixels; the
 * outputs merged and ds must stay valid until finish), run(n) the next n blocks (each ends with the device idle; blocks 8, 16 and 24
 * write their deepstack feature into ds), finish the merger into merged once every block has run. dev_vision_encode_as is begin,
 * run(blocks()), finish: the same kernels in the same order. st must outlive it; begin returns null on an error, run and finish
 * false. */
class VisionEncode {
public:
    static std::unique_ptr<VisionEncode> begin(const zimage::SafeTensors& st, const std::string& prefix, int out, const float* pixels,
                                               int gh, int gw, float* merged, float* ds);
    ~VisionEncode();
    VisionEncode(const VisionEncode&) = delete;
    VisionEncode& operator=(const VisionEncode&) = delete;
    static int blocks();
    int done() const;
    bool run(int n);
    bool finish();
    struct State;  /* (qwenimage21_vision.cpp's) */

private:
    VisionEncode();
    std::unique_ptr<State> s_;
};

}  // namespace qwenimage21

#endif /* QWENIMAGE21_VISION_H */
