/* FLUX.2 klein, text to image, in the engine (the C API for the Perl module): the prompt through the Qwen3 chat template with
 * thinking disabled and the tokenizer, the text stage (Qwen3, layers 9/18/27: flux2_text), the sampler (flux2_pipe.h), the VAE decode
 * (zimage_vae.h's dev_vae2_decode) and the 8-bit pixels. The transformer: the klein 4B's (diffusers names) or the BFL layout of klein 9B
 * (NVFP4 or BF16). The text encoder is a handle of its own (f2_text_open), shared by the pipelines that use it: the two klein 9B variants
 * share one Qwen3-8B, so its registration is made once. The tokenizer is the Qwen3 vocabulary and merges. */
#ifndef FLUX2_API_H
#define FLUX2_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct f2_pipe f2_pipe_t;
typedef struct f2_text f2_text_t;

/* a text encoder (the Qwen3 safetensors: one file, or a sharded set's index), registered for the device. Returns NULL on error
 * (f2_last_error). A pipeline keeps the encoder while it is open, so f2_text_close may come first. */
f2_text_t* f2_text_open(const char* te_path);
void f2_text_close(f2_text_t* text);

/* the pipeline: the transformer (dit_path), the VAE (vae_path), the text encoder (f2_text_open's), and the tokenizer (vocab: nv token
 * strings by id; merges: nm merge rules "a b"). The transformer is registered whole here. window (the BFL layout: klein 9B's BF16): when
 * that is refused, its tensors are registered block by block as they run, about a fifth slower; else it is an error. NULL on error. */
f2_pipe_t* f2_open(const char* dit_path, const char* vae_path, f2_text_t* text, const char** vocab, size_t nv, const char** merges,
                   size_t nm, int window);
void f2_close(f2_pipe_t* pipe);
const char* f2_last_error(void);

/* the prompt's token ids (the chat template with thinking disabled): ids gets up to cap of them; returns their count, or -1 */
int f2_prompt_ids(f2_pipe_t* pipe, const char* prompt, int* ids, int cap);

/* prompt -> rgb (height * width * 3 bytes, 8 bits), steps sampler steps. height and width: multiples of 16 from 64. The seed draws the
 * initial noise: torch.randn after manual_seed(seed) (the CPU generator). Returns 0, or -1. */
int f2_generate_steps(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, unsigned char* rgb);

/* the same with the initial noise given: [128][height / 16][width / 16] floats (channel-major). Returns 0, or -1. */
int f2_generate_noise_steps(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb);

/* an image edit (FLUX.2 klein): the reference picture (rgb, ref_h x ref_w x 3 bytes, 8 bits) is prepared as diffusers' Flux2KleinPipeline does
 * (over 1024 x 1024 pixels resized to that area, its sides floored to multiples of 16, centre-cropped). f2_edit_size gives the size the
 * reference works at (the default output size). height and width: the output's (multiples of 16 from 64 to 2048); the steps; the seed draws
 * the noise as f2_generate_steps does. f2_generate_edit_steps: the whole edit, 0, or -1 (f2_last_error). */
int f2_edit_size(int ref_h, int ref_w, int* height, int* width);
/* the output of a picture h x w with a pixel budget (budget_h x budget_w pixels): the picture's shape at about that area (see
 * flux2::edit_size_within), the output size the job takes: the server's size of an edit given. Returns 0, or -1. */
int f2_edit_size_within(int ref_h, int ref_w, int budget_h, int budget_w, int* height, int* width);
int f2_generate_edit_steps(f2_pipe_t* pipe, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height, int width,
                           int steps, unsigned long long seed, unsigned char* rgb);

typedef struct f2_job f2_job_t;

/* the edit run by stages (the job API below, with its reference): f2_job_begin_edit encodes nothing yet: the text stage runs, the noise is
 * drawn (or copied from noise) and the reference's encoder is set up. f2_job_part runs the reference's encoder stages in its budget, then
 * the sampler's steps and the decode, as f2_job_begin's job; f2_job_step and f2_job_finish run what is left. The job copies the noise and
 * the reference's pixels are copied to the device: free it before the pipeline is closed. Returns NULL (or -1) on error, with f2_last_error. */
f2_job_t* f2_job_begin_edit(f2_pipe_t* pipe, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height, int width,
                            int steps, unsigned long long seed, const float* noise);

/* the same run by stages, for the server's progress (see flux2_dev_api.h's f2dev_job_*): f2_job_begin runs the text stage and takes the
 * noise (the given one, or, when noise is NULL, the one drawn from seed); f2_job_step runs the next sampler step; f2_job_finish decodes
 * once every step has run and writes the 8-bit pixels. The job keeps the text and the latents: free it before the pipeline is closed.
 * Returns NULL (or -1) on error, with f2_last_error. */
f2_job_t* f2_job_begin(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, const float* noise);
int f2_job_steps(const f2_job_t* job);
int f2_job_done(const f2_job_t* job);
int f2_job_step(f2_job_t* job);
int f2_job_finish(f2_job_t* job, unsigned char* rgb);
/* the run in pieces, for a caller that shares the device (the server runs another model between two): runs about ms milliseconds
 * of it (at least one block of the next sampler step, or once every step has run one stage of the decode; each ends with the device
 * idle). Returns 1 when the image is decoded (f2_job_finish then only writes the pixels), 0 while more is left, -1 on an error. The
 * pieces give the image of the steps and the finish exactly. f2_job_progress: the steps done with the part of the one begun, then the
 * decode's part: from 0 to steps + 1. */
int f2_job_part(f2_job_t* job, double ms);
double f2_job_progress(const f2_job_t* job);
void f2_job_free(f2_job_t* job);

#ifdef __cplusplus
}
#endif

#endif /* FLUX2_API_H */
