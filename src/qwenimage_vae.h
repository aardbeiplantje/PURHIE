/* Qwen-Image's VAE decoder (the Wan-style 3D causal autoencoder, one frame: the causal convolutions see no history, so their
 * current-frame taps are the only ones used; the time upsampling does nothing on the first frame) on the device, AGENTS.md
 * rules: the BF16 weights of the ComfyUI file read in place, the activations in shared memory. */
#ifndef QWENIMAGE_VAE_H
#define QWENIMAGE_VAE_H

#include "zimage_dit.h"

namespace qwenimage {

/* latent [16][H0][W0] (the sampler's, channel-major, before the latent normalisation) -> out [3][8 H0][8 W0] (channel-major, clamped to
 * [-1, 1]); the normalisation (latents * std + mean, the pipeline's) is applied first. H0, W0: the latent's size (the image's
 * height and width / 8; 32 for 256 x 256). Returns false on an error. */
bool dev_vae_decode(const zimage::SafeTensors& st, const float* latent, float* out, int H0 = 32, int W0 = 32);

}  // namespace qwenimage

#endif /* QWENIMAGE_VAE_H */
