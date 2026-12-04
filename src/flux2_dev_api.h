/* FLUX.2 dev, text to image, in the engine (the C API for the Perl module): the prompt through the Mistral chat template (flux2_prompt:
 * the system message and [INST], 512 tokens padded with <pad>), the text stage (flux2_text's dev_mistral_stack: Mistral-Small-3.1, taps
 * 10/20/30), the sampler with the guidance embedding (flux2_pipe.h's dev_generate), the VAE decode (zimage_vae.h's dev_vae2_decode) and
 * the 8-bit pixels. The transformer (the BFL file, FP8 with its guidance embedding), the text encoder and the VAE are registered whole at
 * open: the 35 GB transformer and the 35.6 GB text encoder together register in the process (15.3 s here), so there are no windows. */
#ifndef FLUX2_DEV_API_H
#define FLUX2_DEV_API_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct f2dev f2dev_t;

/* the transformer (dit_path: flux2_dev_fp8mixed.safetensors), the VAE (vae_path: flux2-vae.safetensors), the text encoder (text_path:
 * Mistral-Small-3.1's safetensors, BF16) and the tokenizer (tokenizer_path: its tokenizer.json). Returns NULL on error (f2dev_last_error). */
f2dev_t* f2dev_open(const char* dit_path, const char* vae_path, const char* text_path, const char* tokenizer_path);
void f2dev_close(f2dev_t* dev);
const char* f2dev_last_error(void);

/* prompt -> rgb (height * width * 3 bytes, 8 bits). height and width: multiples of 16 from 64 to 2048. steps: the sampler's steps (the
 * pipeline's default 50). guidance: the guidance scale (the pipeline's default 4.0). The seed draws the initial noise: torch.randn after
 * manual_seed(seed) (the CPU generator). Returns 0, or -1. */
int f2dev_generate(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, unsigned long long seed,
                   unsigned char* rgb);

/* the same with the initial noise given: [128][height / 16][width / 16] floats (channel-major). Returns 0, or -1. */
int f2dev_generate_noise(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, const float* noise,
                         unsigned char* rgb);

#ifdef __cplusplus
}
#endif

#endif /* FLUX2_DEV_API_H */
