/* FLUX.2 klein's sampling (diffusers' Flux2KleinPipeline loop with its FlowMatchEulerDiscreteScheduler): the schedule (the
 * empirical mu of the image's token count, the exponential time shift), the Euler steps over the transformer (flux2_dit.h), the
 * decode (the VAE: zimage_vae.h's dev_vae2_decode). */
#ifndef FLUX2_PIPE_H
#define FLUX2_PIPE_H

#include "zimage_dit.h"

#include <vector>

namespace flux2 {

/* the pipeline's schedule for N image tokens and steps steps: sigmas = linspace(1, 1 / steps, steps), shifted by the exponential
 * time shift exp(mu) / (exp(mu) + (1 / sigma - 1)) with mu = compute_empirical_mu(N, steps); sigmas gets the terminal 0 appended
 * (steps + 1 values), timesteps = 1000 sigma (steps values) */
void klein_schedule(int N, int steps, std::vector<float>& sigmas, std::vector<float>& timesteps);

/* the start noise [128][h][w] (host, channel-major: the pipeline's packed latents) and the text conditioning [T][CTX] (host, CTX the
 * transformer's text input: 3 x the text encoder's width) -> latents_out [128][h][w] (after the last step, host) and image_out
 * [3][16h][16w] (the decoder's raw output, host). Returns false on an error. dit: the transformer's weights, vae: the VAE's. window:
 * the transformer's tensors are registered block by block (dev_dit's windowed residency; the caller registers nothing of the
 * transformer), else the whole transformer must be registered already (SafeTensors::register_device; refused otherwise). guidance:
 * FLUX.2 dev's guidance scale (the pipeline's guidance tensor, one pass with the guidance embedding; klein ignores it). */
bool dev_generate(const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, const float* text, int T, const float* noise, int h,
                  int w, int steps, float* latents_out, float* image_out, bool window = false, float guidance = 0.0f);

}  // namespace flux2

#endif /* FLUX2_PIPE_H */
