/* The Gemma 4 image processor (Gemma4ImageProcessor, transformers): a picture in, the tower's patch rows and positions out.
 * Steps as the processor does them: the aspect-ratio-preserving size (the largest multiple of pooling * patch that fits the
 * max_soft_tokens budget), the bicubic antialiased resize of uint8 pixels (Pillow's fixed-point form, which torch's uint8
 * path follows), rescale by 1 / 255, patchify (each patch's pixels row by row, the channels last), padding with zero pixels
 * and positions (-1, -1). Host reference (PLAN.md item 26). */
#ifndef GEMMA4_PREPROCESS_H
#define GEMMA4_PREPROCESS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* chw: the picture, uint8 [channels][height][width] (channels 3). patch 16, pool 3, max_soft 280 (the processor's
 * defaults). pixels: [max_soft * pool^2][3 * patch * patch] float; pos: [max_soft * pool^2][2] int32 (x, y patch
 * coordinates, -1 for padding). n_soft: the number of soft tokens (real patches / pool^2). Returns 0, or -1 (error text
 * from g4p_last_error). */
int g4p_preprocess(const uint8_t* chw, int channels, int height, int width, int patch, int pool, int max_soft,
                   float* pixels, int32_t* pos, int* n_soft);
/* Gemma 3's processor (Gemma3ImageProcessor, no pan and scan): chw uint8 [3][height][width] -> out [3][size][size] float:
 * the bilinear antialiased resize (Pillow's fixed-point form) to size x size, rescaled by 1 / 255, normalized with mean
 * 0.5 and std 0.5. Returns 0, or -1 (g4p_last_error). */
int g3p_preprocess(const uint8_t* chw, int channels, int height, int width, int size, float* out);
const char* g4p_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* GEMMA4_PREPROCESS_H */
