/* AudioLDM 2 for the Perl service (C API over audioldm2::Pipeline): the directory of the model, its tokenizers (the CLAP's
 * vocabulary and merges, the T5's pieces and scores), and the text to audio. */
#ifndef AUDIOLDM2_API_H
#define AUDIOLDM2_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aud_pipe aud_pipe_t;

/* the model directory (the diffusers layout) and the tokenizers: the arrays are copied. NULL on failure (aud_last_error). */
aud_pipe_t* aud_open(const char* dir, const char** clap_vocab, size_t n_clap_vocab, const char** clap_merges, size_t n_clap_merges,
                     const char** t5_pieces, const double* t5_scores, size_t n_t5);
void aud_close(aud_pipe_t* p);
const char* aud_last_error(void);

/* the waveform (16 kHz, mono; *out is malloc'ed, free it with aud_free) of the prompt; negative: the negative prompt ("" for none).
 * seconds of audio, steps of the sampler, guidance the classifier-free scale, seed the initial latent's seed. 0 on success. */
int aud_generate(aud_pipe_t* p, const char* prompt, const char* negative, float seconds, int steps, float guidance,
                 unsigned long long seed, float** out, size_t* n);
void aud_free(float* samples);

/* One clip one sampler step at a time (the server's audio jobs): aud_gen_begin runs the text stage and draws the initial latent from the
 * seed, aud_gen_step runs the next DDIM step (two UNet passes), aud_gen_finish decodes the waveform once every step has run (*out is
 * malloc'ed, free it with aud_free). The samples are those of aud_generate with the same arguments. The pipe must outlive the generator;
 * free the generator with aud_gen_free. aud_gen_begin returns NULL on an error (aud_last_error); aud_gen_step and aud_gen_finish return
 * 0, or -1. */
typedef struct aud_gen aud_gen_t;
aud_gen_t* aud_gen_begin(aud_pipe_t* p, const char* prompt, const char* negative, float seconds, int steps, float guidance,
                         unsigned long long seed);
int aud_gen_steps(const aud_gen_t* g);
int aud_gen_done(const aud_gen_t* g);
int aud_gen_step(aud_gen_t* g);
int aud_gen_finish(aud_gen_t* g, float** out, size_t* n);
void aud_gen_free(aud_gen_t* g);

#ifdef __cplusplus
}
#endif

#endif  /* AUDIOLDM2_API_H */
