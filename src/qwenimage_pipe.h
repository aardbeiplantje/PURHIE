/* Qwen-Image's sampler (the pipeline's FlowMatchEulerDiscreteScheduler with the exponential dynamic shift and the terminal stretch)
 * and the latent's unpacking: the device DiT for each step, the latent state (256 x 64 values) on the host. */
#ifndef QWENIMAGE_PIPE_H
#define QWENIMAGE_PIPE_H

#include "tokenizer.h"
#include "zimage_dit.h"

#include <functional>
#include <string>
#include <vector>

namespace qwenimage {

/* the sigmas of the schedule: linspace(1, 1/steps, steps), the exponential shift by mu, the stretch to the terminal value, then 0
 * (steps + 1 values). mu from the image's token count (calculate_shift: base 256 -> 0.5, max 8192 -> 0.9). */
void sigmas_for(int steps, int image_tokens, std::vector<float>& sig);

/* the Euler sampler from the packed noise [gh * gw][64] with the text embeddings enc [L][3584]; out: the final packed latent
 * [gh * gw][64] (host memory). Returns false on an error. */
/* bf16_timestep: false (the default): the exact sigma as the model's timestep. true: the timestep held in BF16 as the BF16 pipeline
 * does; the BF16 pipeline differs from the FP32 result by 6 to 15 % over 8 steps (its own rounding), so it is not the reference here. */
bool dev_sample(const zimage::SafeTensors& dit, const float* noise, int gh, int gw, const float* enc, int L, int steps, float* out,
                bool bf16_timestep = false);

/* the packed latent [gh * gw][64] to the channel-major latent [16][2 gh][2 gw] (the pipeline's _unpack_latents) */
void unpack(const float* packed, int gh, int gw, float* lat);

/* the seed's noise, packed [gh * gw][64]: torch.randn(1, 1, 16, 2 gh, 2 gw) after manual_seed(seed), then _pack_latents */
void packed_noise(unsigned long long seed, int gh, int gw, float* packed);

/* the prompt's ids in the pipeline's template: <|im_start|>system / the system text / <|im_end|> / <|im_start|>user / the prompt /
 * <|im_end|> / <|im_start|>assistant. drop: the template's leading 34 tokens (through "user\n"), which the embeddings do not keep. An
 * empty prompt stays empty (the pipeline's). Returns false on an error. */
bool prompt_ids(tokenizer_t* tok, const std::string& prompt, std::vector<int>& ids, int& drop);

/* the sampler with true classifier-free guidance (the pipeline's true_cfg_scale): two DiT passes per step, the positive with enc
 * [L][3584] and the negative with neg [Ln][3584]: comb = neg + cfg (pos - neg), then each token rescaled to the positive's norm (the
 * pipeline's cond_norm / noise_norm). Ln 0: no negative pass (the positive prediction alone; neg is not read). on_step (may be empty):
 * called after each step with its index; it may throw to stop the sampling. out: the final packed latent [gh * gw][64]. Returns false
 * on an error. */
bool dev_sample_cfg(const zimage::SafeTensors& dit, const float* noise, int gh, int gw, const float* enc, int L, const float* neg,
                    int Ln, int steps, float cfg, float* out, const std::function<void(int)>& on_step = nullptr);

/* prompt to image, on the device: the prompt through the text encoder (at most kTextMaxTokens tokens, the template included), and the negative
 * prompt too when cfg > 1 (true classifier-free guidance, two DiT passes per step; an empty negative prompt is the pipeline's empty
 * one); then the sampler, the unpacking and the VAE decoder. te, dit, vae: opened and registered on the device
 * (SafeTensors::register_device, as qwenimage21_pipe's open does). noise: the packed noise [h / 16 * w / 16][64] (packed_noise).
 * height, width: multiples of 16 from 256 to 2048. rgb: height * width * 3 bytes, the pipeline's postprocess (round((x / 2 + 1/2) * 255),
 * clamped). on_step (may be empty): as dev_sample_cfg's, a throw from it propagates. Returns false on an error. */
bool generate(const zimage::SafeTensors& te, const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, tokenizer_t* tok,
              const std::string& prompt, const std::string& negative, const float* noise, int height, int width, int steps, float cfg,
              unsigned char* rgb, const std::function<void(int)>& on_step = nullptr, std::string* why = nullptr);

}  // namespace qwenimage

#endif /* QWENIMAGE_PIPE_H */
