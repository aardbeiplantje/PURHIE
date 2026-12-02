/* MiniMax-H3-Image, text to image, in the engine (PLAN.md M5): the prompt through the Qwen3-VL text encoder (its hidden state after
 * layer 50), the six-step DiT sampler (minimax_dit.h), the VAE decoder (minimax_vae.h) and the output's pixels. The four GGUFs are
 * rocm-convert outputs of /hf/MiniMax-H3-Image (text, transformer, PDD heads, VAE decoder). The text encoder and the DiT are not
 * resident together (their mappings are pinned): the encoder is loaded for the prompt and released before the DiT. */
#ifndef MINIMAX_PIPE_H
#define MINIMAX_PIPE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mm_pipe mm_pipe_t;

mm_pipe_t* mm_open(const char* text_gguf, const char* dit_gguf, const char* pdd_gguf, const char* vae_gguf);
void mm_close(mm_pipe_t* pipe);
/* the DiT stays open between images (the next image takes no open); this closes it (its memory given back): the server calls it
 * after a while without an image. Not while a job runs. A new prompt's encoder closes it too (the two are not resident together). */
void mm_release(mm_pipe_t* pipe);
const char* mm_last_error(void);

/* The pipeline's log: its phases ("phase"), the prompt ("prompt") and the sampler's steps ("step") go to the hook as they happen (msg:
 * the text). With no hook they go to stderr under MM_PIPE_DEBUG. fn NULL clears the hook. */
typedef void (*mm_log_fn)(void* ctx, const char* event, const char* msg);
void mm_set_log(mm_log_fn fn, void* ctx);
void mm_note(const char* event, const char* msg);

/* An image on its own thread, so that the server's loop serves meanwhile (as qwen's): mm_gen_start (the prompt, the size, the
 * seed, and fast: nonzero for the fast linears, hipBLASLt with BF16 output, about twice as fast and a little different from the
 * exact path; zero for the exact path), mm_gen_poll (0 running, 1 done, -1 failed, -2 cancelled), mm_gen_take (the RGB of the requested size, once done),
 * mm_gen_cancel (stops it before its next step), mm_gen_error, mm_gen_next_log (the phases and steps in order: returns 1 with a
 * line, 0 when none is left), mm_gen_free (cancels, joins and frees). */
typedef struct mm_gen mm_gen_t;
mm_gen_t* mm_gen_start(mm_pipe_t* pipe, const char* prompt, int height, int width, unsigned long long seed, int fast);
int mm_gen_poll(mm_gen_t* g);
int mm_gen_take(mm_gen_t* g, unsigned char* rgb);
void mm_gen_cancel(mm_gen_t* g);
const char* mm_gen_error(mm_gen_t* g);
int mm_gen_next_log(mm_gen_t* g, char* event, size_t ecap, char* msg, size_t mcap);
void mm_gen_free(mm_gen_t* g);

/* rgb: height * width * 3 bytes. height and width: multiples of 32 (the latent grid is 16 px and the patch is 2 latent cells).
 * The seed draws the initial noise (not torch's sequence). Returns 0, or -1. */
int mm_generate(mm_pipe_t* pipe, const char* prompt, int height, int width, unsigned long long seed, unsigned char* rgb, int fast);

#ifdef __cplusplus
}
#endif

#endif /* MINIMAX_PIPE_H */
