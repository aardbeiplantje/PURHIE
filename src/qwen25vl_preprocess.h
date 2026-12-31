/* The image processor of Qwen2.5-VL (transformers' Qwen2VLImageProcessor, the torchvision backend that the OCR model's preprocessor_config
 * selects) on the engine: a picture to the vision tower's pixel rows. */
#ifndef QWEN25VL_PREPROCESS_H
#define QWEN25VL_PREPROCESS_H

#include <vector>

namespace qwen25vl {

/* The picture rgba (w x h, RGBA as image_decode_rgba gives it; the alpha dropped, as PIL's convert('RGB') does): smart_resize to multiples
 * of 28 within 3136 to 12845056 pixels, the bicubic resize with antialias (torch's float kernel, a = -0.5), rounded to 8 bits (the
 * torchvision uint8 resize), normalised with the mean and std of preprocessor_config (the fused rescale: (x - 255 mean) / (255 std)),
 * and the patch rows: pixels [gh * gw][1176] in the processor's merge order (patch 14, temporal 2 repeating the frame, merge 2). The
 * image is resized to (gh * 14) x (gw * 14); max_patches > 0: a larger picture is made smaller, to at most so many patches. Returns false when the picture is outside the processor's limits (aspect ratio 200). */
bool preprocess_image(const unsigned char* rgba, int w, int h, std::vector<float>& pixels, int& gh, int& gw,
                      int max_patches = 0);

}  // namespace qwen25vl

#endif /* QWEN25VL_PREPROCESS_H */
