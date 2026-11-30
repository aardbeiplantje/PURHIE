/* FLUX.2 klein 4B, text to image, in the engine (the C API for the Perl module): the prompt through the Qwen3 chat template with
 * thinking disabled and the tokenizer, the text stage (Qwen3-4B, layers 9/18/27: flux2_text), the sampler (flux2_pipe.h), the VAE decode
 * (zimage_vae.h's dev_vae2_decode) and the 8-bit pixels. The files: the klein transformer (diffusers names), the VAE (flux2-vae.safetensors)
 * and the Qwen3-4B text encoder (the ComfyUI safetensors, BF16, read in place); the tokenizer is the Qwen3 vocabulary and merges. */
#ifndef FLUX2_API_H
#define FLUX2_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct f2_pipe f2_pipe_t;

/* vocab: nv token strings by id; merges: nm merge rules "a b". Returns NULL on error (f2_last_error). */
f2_pipe_t* f2_open(const char* dit_path, const char* vae_path, const char* te_path, const char** vocab, size_t nv, const char** merges,
                   size_t nm);
void f2_close(f2_pipe_t* pipe);
const char* f2_last_error(void);

/* the prompt's token ids (the chat template with thinking disabled): ids gets up to cap of them; returns their count, or -1 */
int f2_prompt_ids(f2_pipe_t* pipe, const char* prompt, int* ids, int cap);

/* prompt -> rgb (height * width * 3 bytes, 8 bits), steps sampler steps. height and width: multiples of 16 from 64. The seed draws the
 * initial noise: torch.randn after manual_seed(seed) (the CPU generator). Returns 0, or -1. */
int f2_generate_steps(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, unsigned char* rgb);

/* the same with the initial noise given: [128][height / 16][width / 16] floats (channel-major). Returns 0, or -1. */
int f2_generate_noise_steps(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb);

#ifdef __cplusplus
}
#endif

#endif /* FLUX2_API_H */
