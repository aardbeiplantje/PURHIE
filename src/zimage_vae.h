/* Z-Image's VAE decoder (the Flux autoencoder: 16 latent channels, the file's F32 weights) on the device, AGENTS.md rules:
 * the weights mapped and read in place (SafeTensors::f32_in_place), the activations in shared memory. The decoder's blocks:
 * conv_in, the mid block (ResNet, single-head attention, ResNet), four up levels (three ResNets each; nearest upsampling and a
 * 3x3 convolution after the first three), the output (GroupNorm, SiLU, the 3x3 convolution to 3 channels). */
#ifndef ZIMAGE_VAE_H
#define ZIMAGE_VAE_H

#include "zimage_dit.h"

#include <memory>
#include <vector>

namespace zimage {

/* latent [16][32][32] (the sampler's output, before the scaling) -> out [3][256][256] (host memory); the file's scaling
 * (0.3611) and shift (0.1159) are applied first, as the pipeline does before the decode. Returns false on an error. */
bool dev_vae_decode(const SafeTensors& st, const float* latent, float* out, int H0 = 32, int W0 = 32);

/* FLUX.2's VAE decoder (AutoencoderKLFlux2, the diffusers names of flux2-vae.safetensors): the packed latents [128][h][w] as the
 * klein pipeline has them after its unpack (the batch-norm's running statistics denormalise each channel, then the 2 x 2 unpatchify
 * to 32 channels at [2h][2w]), then post_quant_conv, the decoder (the same blocks as dev_vae_decode, one head of 512 mid attention
 * on linear layers) -> out [3][16h][16w] (host memory): the raw decoder output, as vae.decode returns it. */
bool dev_vae2_decode(const SafeTensors& st, const float* packed, int h, int w, float* out);

/* either decode in pieces, for a caller that shares the device: begin (dev_vae_decode's: the scaling and conv_in) or begin2
 * (dev_vae2_decode's: the unpatchify, post_quant_conv and conv_in) runs the input, run(n) the next n stages (a resnet, the mid attention
 * or an upsampling: 18; each ends with the device idle), finish the output (the norm and conv_out) into out once every stage has run.
 * dev_vae_decode and dev_vae2_decode are begin, run(stages()), finish: the same kernels in the same order. begin reads its latent; st
 * must outlive it. begin returns null on an error, run and finish false. */
class VaeDecode {
public:
    static std::unique_ptr<VaeDecode> begin(const SafeTensors& st, const float* latent, int H0, int W0);
    static std::unique_ptr<VaeDecode> begin2(const SafeTensors& st, const float* packed, int h, int w);
    ~VaeDecode();
    VaeDecode(const VaeDecode&) = delete;
    VaeDecode& operator=(const VaeDecode&) = delete;
    int stages() const;
    int done() const;
    bool run(int n);
    bool finish(float* out);
    struct State;  /* (zimage_vae.cpp's) */

private:
    VaeDecode();
    std::unique_ptr<State> s_;
};

/* FLUX.2's VAE encoder (AutoencoderKLFlux2's encoder, quant_conv and the mean of the latent's distribution, as the pipeline's
 * _encode_vae_image): the picture img [3][H][W] in [-1, 1] (host memory; H and W multiples of 16) -> the reference latent as the
 * pipeline packs it, [128][H/16][W/16] (host memory): the mean's 2 x 2 patchify, then the batch-norm's normalisation. Exact
 * convolutions, as the decoder's. Returns false on an error. */
bool dev_vae2_encode(const SafeTensors& st, const float* img, int H, int W, float* packed);

/* the same in pieces, for a caller that shares the device: begin takes the picture (copied to the device), run(n) the next n stages
 * (the input convolution, a ResNet, a downsampling or the mid attention; each ends with the device idle), finish the packed latent
 * once every stage has run. dev_vae2_encode is begin, run(stages()), finish. begin returns null on an error (and run, finish
 * false). st must outlive it. */
class VaeEncode {
public:
    static std::unique_ptr<VaeEncode> begin(const SafeTensors& st, const float* img, int H, int W);
    ~VaeEncode();
    VaeEncode(const VaeEncode&) = delete;
    VaeEncode& operator=(const VaeEncode&) = delete;
    int stages() const;
    int done() const;
    bool run(int n);
    bool finish(float* packed);
    /* the activation after the stages run so far, [C][H][W] (host copy; a stage check's): false before the first stage */
    bool activation(std::vector<float>& out, int* C, int* H, int* W) const;
    struct State;  /* (zimage_vae.cpp's) */

private:
    VaeEncode();
    std::unique_ptr<State> s_;
};

}  // namespace zimage

#endif /* ZIMAGE_VAE_H */
