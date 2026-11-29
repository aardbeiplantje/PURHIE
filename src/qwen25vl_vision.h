/* Qwen2.5-VL's vision tower (the vision model of Nanonets-OCR2-3B and of the Qwen2.5-VL family; transformers'
 * Qwen2_5_VisionTransformerPretrainedModel) on the device: see qwen25vl_vision.cpp. One image, the processor's patch rows in merge
 * order; the merged tokens come back in the same order, as the language model reads them. */
#ifndef QWEN25VL_VISION_H
#define QWEN25VL_VISION_H

#include "zimage_dit.h"

namespace qwen25vl {

const int VISION_HIDDEN = 1280;  /* the tower's width */
const int VISION_OUT = 2048;     /* the merged tokens' width: the language model's */

/* pixels [gh * gw][1176]: the processor's patch rows (patch 14, temporal 2, merge 2: each row [3][2][14][14] of the 2 x 2 block's
 * patches, the blocks in raster order), gh and gw even, at most 256. merged [(gh / 2) * (gw / 2)][2048] (host): the tower's output in
 * the processor's merge order. Weights from the checkpoint's visual.* tensors (BF16, read in place). Returns false on an error. */
bool dev_vision_encode(const zimage::SafeTensors& st, const float* pixels, int gh, int gw, float* merged);

}  // namespace qwen25vl

#endif /* QWEN25VL_VISION_H */
