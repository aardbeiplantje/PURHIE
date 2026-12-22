/* The Gemma 4 vision tower (gemma4_vision in transformers: 27 layers, 16 heads of 72, 16 x 16 patches, 3 x 3 pooling, then the
 * embedder into the language model's width). Host float32 reference (PLAN.md item 26): the order of operations is
 * transformers' (Gemma4VisionModel and Gemma4MultimodalEmbedder, modeling_gemma4.py), so the GPU path can be checked
 * against it. The weights are read in place from the official safetensors checkpoint (st_open on the directory): no copies
 * in the file. Dimensions come from the tensors' shapes. */
#ifndef GEMMA4_VISION_H
#define GEMMA4_VISION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gemma4_vision gemma4_vision_t;

/* dir: the checkpoint directory (model.safetensors.index.json or model.safetensors). NULL on error. */
gemma4_vision_t* g4v_open(const char* dir);
void             g4v_close(gemma4_vision_t* m);
const char*      g4v_last_error(void);

/* The tower's width, the number of layers, and the language model's width (the embedder's output). */
int g4v_hidden(const gemma4_vision_t* m);
int g4v_layers(const gemma4_vision_t* m);
int g4v_text_hidden(const gemma4_vision_t* m);
int g4v_max_soft(const gemma4_vision_t* m);  /* the soft-token budget a picture (280, or the model's: see g4v_open) */

/* A stage's values for checks, called in order: "patch_embed" [n_patches][hidden], "layer_NN" [n_patches][hidden] after each
 * layer, "pooled" [n_soft][hidden] (the pooler and the standardization), "soft_tokens" [n_soft][text_hidden]. */
typedef void (*g4v_stage_fn)(const char* name, const float* data, int64_t n_rows, int64_t n_cols, void* ud);

/* One image. pixels: [n_patches][768] (3 channels, 16 x 16 pixels per patch, the processor's row order, values in [0, 1]);
 * pos: [n_patches][2] (x, y patch coordinates; -1, -1 for padding). n_patches includes the padding (the processor pads to
 * max_soft_tokens * 9). n_soft: the soft tokens (the pooled grid, (grid_h / 3) * (grid_w / 3)). out: [n_soft][text_hidden].
 * stage may be NULL. Returns 0, or -1 (g4v_last_error). */
int g4v_encode(gemma4_vision_t* m, const float* pixels, const int32_t* pos, int n_patches, int n_soft, float* out,
               g4v_stage_fn stage, void* ud);
/* The same on the device (sd_gpu.hip g4v_*): the stages and the values of g4v_encode within the device's rounding. Needs the
 * tower opened from the mmproj GGUF (F32 weights, registered in place). Returns 0, or -1 (g4v_last_error). */
int g4v_encode_device(gemma4_vision_t* m, const float* pixels, const int32_t* pos, int n_patches, int n_soft, float* out,
                      g4v_stage_fn stage, void* ud);

#ifdef __cplusplus
}
#endif

#endif /* GEMMA4_VISION_H */
