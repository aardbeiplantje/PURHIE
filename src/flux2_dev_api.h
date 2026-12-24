/* FLUX.2 dev, text to image, in the engine (the C API for the Perl module): the prompt through the Mistral chat template (flux2_prompt:
 * the system message and [INST], 512 tokens padded with <pad>), the text stage (flux2_text's dev_mistral_stack: Mistral-Small-3.1, taps
 * 10/20/30), the sampler with the guidance embedding (flux2_pipe.h's dev_generate), the VAE decode (zimage_vae.h's dev_vae2_decode) and
 * the 8-bit pixels. The transformer (the BFL file, FP8 with its guidance embedding), the text encoder and the VAE are registered whole at
 * open: the 35 GB transformer and the 35.6 GB text encoder together register in the process (15.3 s here), so there are no windows. */
#ifndef FLUX2_DEV_API_H
#define FLUX2_DEV_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct f2dev f2dev_t;

/* the transformer (dit_path: flux2_dev_fp8mixed.safetensors), the VAE (vae_path: flux2-vae.safetensors), the text encoder (text_path:
 * Mistral-Small-3.1's safetensors, BF16) and the tokenizer (tokenizer_path: its tokenizer.json). Returns NULL on error (f2dev_last_error). */
f2dev_t* f2dev_open(const char* dit_path, const char* vae_path, const char* text_path, const char* tokenizer_path);
void f2dev_close(f2dev_t* dev);
const char* f2dev_last_error(void);

/* the same open on a thread of its own, so that the caller can answer meanwhile. Its progress: sddev's registered bytes (the
 * transformer and the VAE are registered whole here), which the caller reads itself. f2dev_open_begin returns the task (null: no
 * thread); f2dev_open_poll gives 0 while it loads, 1 when it is loaded, -1 when it failed; f2dev_open_take waits for it, gives the
 * pipeline (null when it failed: f2dev_last_error says why) and frees the task. Take every task once. */
typedef struct f2dev_open_task f2dev_open_task_t;
f2dev_open_task_t* f2dev_open_begin(const char* dit_path, const char* vae_path, const char* text_path, const char* tokenizer_path);
int f2dev_open_poll(f2dev_open_task_t* task);
f2dev_t* f2dev_open_take(f2dev_open_task_t* task);

/* the bytes the device layer has registered now, of every model: a load's progress is the growth of this (any model's weights are
 * registered as they load) */
size_t f2dev_registered_bytes(void);

/* prompt -> rgb (height * width * 3 bytes, 8 bits). height and width: multiples of 16 from 64 to 2048. steps: the sampler's steps (the
 * pipeline's default 50). guidance: the guidance scale (the pipeline's default 4.0). The seed draws the initial noise: torch.randn after
 * manual_seed(seed) (the CPU generator). Returns 0, or -1. */
int f2dev_generate(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, unsigned long long seed,
                   unsigned char* rgb);

/* the same with the initial noise given: [128][height / 16][width / 16] floats (channel-major). Returns 0, or -1. */
int f2dev_generate_noise(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, const float* noise,
                         unsigned char* rgb);

/* the Turbo LoRA (FLUX.2 dev's distilled adapter, fal/FLUX.2-dev-Turbo's comfy file): loaded and registered for the device once; the
 * Turbo recipe below uses it. Returns 0, or -1. */
/* (not while a job of this pipeline runs: the job holds the LoRA's mapping) */
int f2dev_lora_load(f2dev_t* dev, const char* path);

/* FLUX.2 dev Turbo: 8 steps, guidance 2.5, fal's sigmas, with the loaded LoRA; the noise as f2dev_generate_noise's. Returns 0, or -1
 * (no LoRA loaded: f2dev_lora_load first). */
int f2dev_generate_turbo_noise(f2dev_t* dev, const char* prompt, int height, int width, const float* noise, unsigned char* rgb);

/* an edit (as flux2_api.h's f2_generate_edit_steps): the reference picture (ref_rgb: ref_h x ref_w x 3 bytes, 8 bits; 16 pixels a side at
 * least) is encoded by the VAE, and its latent is the sampler's reference tokens. height and width: the output's (multiples of 16 from 64
 * to 2048). The seed draws the noise as f2dev_generate does. Returns 0, or -1. */
int f2dev_generate_edit(f2dev_t* dev, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height, int width,
                        int steps, float guidance, unsigned long long seed, unsigned char* rgb);

/* the same run by stages, for the server's progress (its job driver runs one stage per tick, so the server answers between them):
 * f2dev_job_begin runs the text stage and takes the noise (the given one, [128][height / 16][width / 16] floats, or, when noise is NULL,
 * the one drawn from seed as f2dev_generate draws it); f2dev_job_step runs the next sampler step (one transformer pass) and
 * f2dev_job_finish decodes the latents once every step has run and writes the 8-bit pixels. The job keeps the text and the latents:
 * free it before the pipeline is closed. The weights of a run: the text stage 5%, the steps 90%, the decode 5%. Returns NULL (or -1) on
 * error, with f2dev_last_error. */
typedef struct f2dev_job f2dev_job_t;
f2dev_job_t* f2dev_job_begin(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance,
                             unsigned long long seed, const float* noise);
/* the Turbo run by stages (f2dev_generate_turbo_noise's job): 8 steps, guidance 2.5, fal's sigmas, with the LoRA loaded by
 * f2dev_lora_load (it fails without one). The noise and the seed as f2dev_job_begin's. Returns NULL on error, with f2dev_last_error. */
f2dev_job_t* f2dev_job_begin_turbo(f2dev_t* dev, const char* prompt, int height, int width, unsigned long long seed, const float* noise);
/* the run by stages with the LoRA loaded by f2dev_lora_load on the default schedule (the given steps and guidance, as f2dev_job_begin
 * takes them; the pipeline's sigmas): the plain recipe of a LoRA that is not Turbo. Fails without a LoRA loaded. */
f2dev_job_t* f2dev_job_begin_lora(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance,
                                  unsigned long long seed, const float* noise);
/* the edit by stages (f2dev_generate_edit's job): f2dev_job_begin_edit runs the text stage, takes the noise as f2dev_job_begin does, and sets
 * up the reference's encoder; no sampler step runs until the reference is encoded. f2dev_job_part runs the encoder's stages in its budget,
 * then the steps and the decode; f2dev_job_step encodes whatever of the reference is left before its first step. Free the job before the
 * pipeline is closed. Returns NULL on error, with f2dev_last_error. */
f2dev_job_t* f2dev_job_begin_edit(f2dev_t* dev, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height,
                                  int width, int steps, float guidance, unsigned long long seed, const float* noise);
int f2dev_job_steps(const f2dev_job_t* job);
int f2dev_job_done(const f2dev_job_t* job);
int f2dev_job_step(f2dev_job_t* job);
int f2dev_job_finish(f2dev_job_t* job, unsigned char* rgb);
/* the run in pieces (see flux2_api.h's f2_job_part and f2_job_progress) */
int f2dev_job_part(f2dev_job_t* job, double ms);
double f2dev_job_progress(const f2dev_job_t* job);
void f2dev_job_free(f2dev_job_t* job);

/* a job started on a thread of its own, so the caller (the server's loop) goes on meanwhile: the LoRA's load when recipe is 1 or 2
 * (lora_path; f2dev_lora_load, a no-op when that file is loaded), then the job's begin (its text stage): recipe 0 f2dev_job_begin, 1
 * f2dev_job_begin_lora, 2 f2dev_job_begin_turbo (steps and guidance unused), the noise drawn from seed. The thread holds the device's
 * run mutex. f2dev_start_poll gives 0 while it starts, 1 when the job is ready, -1 when it failed; it waits up to wait_ms for the
 * change (0: no wait). f2dev_start_take waits for the thread, frees the task and gives the job (NULL with f2dev_last_error when it
 * failed). Take every task before the pipeline is closed. f2dev_job_start returns NULL (f2dev_last_error) when no thread starts. */
typedef struct f2dev_start f2dev_start_t;
f2dev_start_t* f2dev_job_start(f2dev_t* dev, int recipe, const char* lora_path, const char* prompt, int height, int width, int steps,
                               float guidance, unsigned long long seed);
/* an edit started the same way (f2dev_job_begin_edit on the thread; the picture is copied before this returns) */
f2dev_start_t* f2dev_job_start_edit(f2dev_t* dev, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height,
                                    int width, int steps, float guidance, unsigned long long seed);
int f2dev_start_poll(f2dev_start_t* task, int wait_ms);
f2dev_job_t* f2dev_start_take(f2dev_start_t* task);

#ifdef __cplusplus
}
#endif

#endif /* FLUX2_DEV_API_H */
