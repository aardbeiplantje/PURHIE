/* Z-Image's VAE decoder (the Flux autoencoder: 16 latent channels, the file's F32 weights) on the device, AGENTS.md rules:
 * the weights mapped and read in place (SafeTensors::f32_in_place), the activations in shared memory. The decoder's blocks:
 * conv_in, the mid block (ResNet, single-head attention, ResNet), four up levels (three ResNets each; nearest upsampling and a
 * 3x3 convolution after the first three), the output (GroupNorm, SiLU, the 3x3 convolution to 3 channels). */
#ifndef ZIMAGE_VAE_H
#define ZIMAGE_VAE_H

#include "zimage_dit.h"

#include <memory>

namespace zimage {

/* latent [16][32][32] (the sampler's output, before the scaling) -> out [3][256][256] (host memory); the file's scaling
 * (0.3611) and shift (0.1159) are applied first, as the pipeline does before the decode. Returns false on an error. */
bool dev_vae_decode(const SafeTensors& st, const float* latent, float* out, int H0 = 32, int W0 = 32);

/* FLUX.2's VAE decoder (AutoencoderKLFlux2, the diffusers names of flux2-vae.safetensors): the packed latents [128][h][w] as the
 * klein pipeline has them after its unpack (the batch-norm's running statistics denormalise each channel, then the 2 x 2 unpatchify
 * to 32 channels at [2h][2w]), then post_quant_conv, the decoder (the same blocks as dev_vae_decode, one head of 512 mid attention
 * on linear layers) -> out [3][16h][16w] (host memory): the raw decoder output, as vae.decode returns it. */
bool dev_vae2_decode(const SafeTensors& st, const float* packed, int h, int w, float* out);

/* the same decode in pieces, for a caller that shares the device: begin runs the unpatchify, post_quant_conv and conv_in, run(n) the
 * next n stages (a resnet, the mid attention or an upsampling; each ends with the device idle), finish the output (the norm and
 * conv_out) into out once every stage has run. dev_vae2_decode is begin, run(stages()), finish: the same kernels in the same order.
 * st must outlive it; begin returns null on an error, run and finish false. */
class Vae2Decode {
public:
    static std::unique_ptr<Vae2Decode> begin(const SafeTensors& st, const float* packed, int h, int w);
    ~Vae2Decode();
    Vae2Decode(const Vae2Decode&) = delete;
    Vae2Decode& operator=(const Vae2Decode&) = delete;
    int stages() const;
    int done() const;
    bool run(int n);
    bool finish(float* out);
    struct State;  /* (zimage_vae.cpp's) */

private:
    Vae2Decode();
    std::unique_ptr<State> s_;
};

}  // namespace zimage

#endif /* ZIMAGE_VAE_H */
