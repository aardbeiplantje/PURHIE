/* Qwen-Image (version 1), text to image, in the engine (diffusers' QwenImagePipeline): the prompt and the negative prompt through the
 * template (a system turn, whose tokens are dropped from the embeddings) and the Qwen2.5-VL 7B text encoder, the flow-matching Euler
 * sampler over the 60-block DiT with true classifier-free guidance (two passes per step; cfg 1 or less takes one), and the VAE decoder,
 * which draws RGB. The files are the ComfyUI ones (the FP8 DiT and text encoder, the VAE), read in place (AGENTS.md rules); the tokenizer
 * is the Qwen2.5-VL vocabulary and merges (tokenizer_qwen25vl.json). The sampler is qwenimage_pipe.h's (the schedule with the exponential
 * dynamic shift, base 256 -> 0.5, max 8192 -> 0.9, and the stretch to 0.02). The pipeline's defaults: 1024 x 1024, 20 steps, true CFG 4
 * with the negative prompt " " (the server's), seed 0. */
#ifndef QWENIMAGE1_PIPE_H
#define QWENIMAGE1_PIPE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qi1_pipe qi1_pipe_t;

/* vocab: nv token strings by id; merges: nm merge rules "a b". Returns NULL on error (qi1_last_error). */
qi1_pipe_t* qi1_open(const char* dit_path, const char* vae_path, const char* te_path, const char** vocab, size_t nv,
                     const char** merges, size_t nm);
void qi1_close(qi1_pipe_t* pipe);
const char* qi1_last_error(void);

/* prompt -> rgb (height * width * 3 bytes, 8 bits). negative: the negative prompt (NULL: " ", the pipeline's example; "" is the empty
 * prompt); used when cfg > 1 only. height and width: multiples of 16 from 256 to 2048; steps 1 to 100; cfg 1 to 20 (the true CFG
 * scale, diffusers' true_cfg_scale). The seed draws the noise as torch.randn(1, 1, 16, height / 8, width / 8) after manual_seed(seed).
 * progress (may be NULL) is called after each step with (step + 1, steps, user). Returns 0, or -1. */
int qi1_generate(qi1_pipe_t* pipe, const char* prompt, const char* negative, int height, int width, int steps, float cfg,
                 unsigned long long seed, unsigned char* rgb, void (*progress)(int step, int steps, void* user), void* user);

/* For the server: one image at a time on a background thread, as qwenimage21_pipe.h's jobs (the device's run mutex is held while the
 * image is made). qi1_start: the options as qi1_generate's; 0 started, 1 a job is running (none started), -1 an error (qi1_last_error).
 * qi1_poll: 0 running, 1 done (its PNG waits for qi1_take), -1 failed (qi1_take gives its error), 2 no job; step / steps: the sampler's;
 * seconds: since the start (to the end when done). qi1_take: the finished job's image as RGB PNG bytes (*png malloc'ed: qi1_free), and
 * the job is cleared; 0, or -1 when it failed (qi1_last_error: its error; the job is cleared) or no job is done. qi1_cancel: asks the
 * running job to stop after its current step (it ends as failed with "qwen-image 1: cancelled"); 1 when a job was running, 0 when none.
 * qi1_close waits for a running job. */
int qi1_start(qi1_pipe_t* pipe, const char* prompt, const char* negative, int height, int width, int steps, float cfg,
              unsigned long long seed);
int qi1_cancel(qi1_pipe_t* pipe);
int qi1_poll(qi1_pipe_t* pipe, int* step, int* steps, double* seconds);
int qi1_take(qi1_pipe_t* pipe, unsigned char** png, size_t* n);
void qi1_free(void* ptr);

#ifdef __cplusplus
}
#endif

#endif /* QWENIMAGE1_PIPE_H */
