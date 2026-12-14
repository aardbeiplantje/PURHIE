/* Z-Image-Turbo, text to image, in the engine: the prompt through the Qwen3 chat template and the tokenizer, the Qwen3-4B text
 * encoder (zimage_text.h), the 8-step sampler over the DiT (zimage_dit.h), the Flux autoencoder's decoder (zimage_vae.h) and the
 * output's pixels. The three files are the ComfyUI safetensors (diffusion model, VAE, text encoder: BF16 or F32, read in place,
 * AGENTS.md rules); the tokenizer is the Qwen3 vocabulary and merges (one token per line, the merges as "a b" lines). */
#ifndef ZIMAGE_PIPE_H
#define ZIMAGE_PIPE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zi_pipe zi_pipe_t;

/* vocab: nv token strings by id; merges: nm merge rules "a b". Returns NULL on error (zi_last_error). */
zi_pipe_t* zi_open(const char* dit_path, const char* vae_path, const char* te_path, const char** vocab, size_t nv,
                   const char** merges, size_t nm);
void zi_close(zi_pipe_t* pipe);
const char* zi_last_error(void);

/* prompt -> rgb (height * width * 3 bytes, 8 bits), 8 sampler steps. height and width: multiples of 16 from 64. The seed draws the
 * initial noise: torch.randn after manual_seed(seed) (the CPU generator: ComfyUI draws the same latent for the seed). Returns 0,
 * or -1. */
int zi_generate(zi_pipe_t* pipe, const char* prompt, int height, int width, unsigned long long seed, unsigned char* rgb);

/* the same with the number of sampler steps (the DiT is called once per step); height and width: multiples of 16 from 64 */
int zi_generate_steps(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, unsigned char* rgb);

/* the same with the noise given (latent [16][height/8][width/8] floats) and the steps; returns 0, or -1 */
int zi_generate_noise_steps(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb);

/* the same with the initial noise given: 256 x 256 (latent [16][32][32] floats; the reference's noise in the checks). Returns 0, or -1. */
int zi_generate_with_noise(zi_pipe_t* pipe, const char* prompt, const float* noise, unsigned char* rgb);

/* One image one sampler step at a time (the server's image jobs): zi_gen_begin encodes the prompt and draws the noise from the seed
 * (the text stage), zi_gen_step runs the next DiT pass (the Euler step), zi_gen_finish decodes the latent to the 8-bit RGB once every
 * step has run. The bytes are those of zi_generate_steps with the same arguments. height and width: multiples of 16 from 64; steps
 * 1 to 50. The pipe must outlive the generator; free it with zi_gen_free. zi_gen_begin returns NULL on an error (zi_last_error);
 * zi_gen_step and zi_gen_finish return 0, or -1. */
typedef struct zi_gen zi_gen_t;
zi_gen_t* zi_gen_begin(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed);
int zi_gen_steps(const zi_gen_t* g);
int zi_gen_done(const zi_gen_t* g);
int zi_gen_step(zi_gen_t* g);
int zi_gen_finish(zi_gen_t* g, unsigned char* rgb);
/* The run in pieces, for a caller that shares the device: zi_gen_part runs about ms milliseconds of it (at least one block of the
 * next sampler step, or once every step has run one stage of the decode; each ends with the device idle). Returns 1 when the image
 * is decoded (zi_gen_finish then only writes the pixels), 0 while more is left, -1 on an error. The pieces give the image of the
 * steps and the finish exactly; zi_gen_step and zi_gen_finish run the rest of a step or a decode a piece began. zi_gen_progress: the
 * steps done with the part of the one begun, then the decode's part: from 0 to steps + 1. */
int zi_gen_part(zi_gen_t* g, double ms);
double zi_gen_progress(const zi_gen_t* g);
void zi_gen_free(zi_gen_t* g);

#ifdef __cplusplus
}
#endif

#endif /* ZIMAGE_PIPE_H */
