/* The Gemma 3 vision tower (SigLIP: 27 layers, width 1152, 16 heads of 72, 14 x 14 patches of an 896 x 896 picture) and its
 * projector (4 x 4 average pooling to 256 soft tokens, an RMS norm, the projection into the language model's width), on the
 * device. The steps are transformers' (SiglipVisionModel, Gemma3MultiModalProjector); tests/gemma3_vision_verify.cpp checks
 * every stage against tools/gemma3_vision_ref.py's dump. The weights are the mmproj GGUF's (rocm-convert --mmproj, arch
 * gemma3_vision: F32), read in place and registered with the device once. */
#ifndef GEMMA3_VISION_H
#define GEMMA3_VISION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gemma3_vision gemma3_vision_t;

/* path: the mmproj GGUF. NULL on error (g3v_last_error). */
gemma3_vision_t* g3v_open(const char* path);
void             g3v_close(gemma3_vision_t* m);
const char*      g3v_last_error(void);

int g3v_image_size(const gemma3_vision_t* m);   /* the picture's side (896) */
int g3v_n_soft(const gemma3_vision_t* m);       /* the soft tokens a picture (256) */
int g3v_text_hidden(const gemma3_vision_t* m);  /* the projection's width (the language model's) */

/* A stage's values for checks, in order: "patch_embed" [n_patches][hidden], "layer_NN" after each layer, "post_ln", then
 * "soft_tokens" [n_soft][text_hidden]. */
typedef void (*g3v_stage_fn)(const char* name, const float* data, int64_t n_rows, int64_t n_cols, void* ud);

/* pixels: [3][size][size] as g3p_preprocess gives them (normalized). out: [n_soft][text_hidden]. stage may be NULL.
 * Returns 0, or -1 (g3v_last_error). */
int g3v_encode_device(gemma3_vision_t* m, const float* pixels, float* out, g3v_stage_fn stage, void* ud);

#ifdef __cplusplus
}
#endif

#endif /* GEMMA3_VISION_H */
