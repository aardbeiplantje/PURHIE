/* Qwen-Image 2.1's VAE decoder and encoder (diffusers AutoencoderKLQwenImage21, the residual variant: 64 latent channels, base width 144, channel
 * plan 1152, 1152, 1152, 576, 288, 144, the up blocks with a parameter-free duplicate-upsample shortcut; one frame, so the causal
 * temporal kernels see only the current frame and the time upsampling does nothing except its shortcut's slot) on the device, from the
 * ComfyUI BF16 file (read in place). The latent is channel-major [64][gh][gw] (the DiT's tokens, patch 1); the image is 16 gh x 16 gw. */
#ifndef QWENIMAGE21_VAE_H
#define QWENIMAGE21_VAE_H

#include "zimage_dit.h"

#include <memory>

namespace qwenimage21 {

/* latent [64][gh][gw] (the DiT's, before the latent normalisation) -> out [4][16 gh][16 gw] (channel-major, clamped to [-1, 1]); the
 * normalisation (z * std + mean, the pipeline's) is applied first. Returns false on an error. */
bool dev_vae21_decode(const zimage::SafeTensors& st, const float* latent, int gh, int gw, float* out);

/* the same decode in pieces, for a caller that shares the device: begin runs the input (the normalisation, post_quant_conv, conv_in;
 * it reads latent), run(n) the next n stages (a resnet, the middle attention or an upsampling: 22; each ends with the device idle),
 * finish the head into out once every stage has run. dev_vae21_decode is begin, run(stages()), finish: the same kernels in the same
 * order. st must outlive it; begin returns null on an error, run and finish false. */
class Vae21Decode {
public:
    static std::unique_ptr<Vae21Decode> begin(const zimage::SafeTensors& st, const float* latent, int gh, int gw);
    ~Vae21Decode();
    Vae21Decode(const Vae21Decode&) = delete;
    Vae21Decode& operator=(const Vae21Decode&) = delete;
    int stages() const;
    int done() const;
    bool run(int n);
    bool finish(float* out);
    struct State;  /* (qwenimage21_vae.cpp's) */

private:
    Vae21Decode();
    std::unique_ptr<State> s_;
};

/* The encoder (the edit's condition image; the residual down blocks with the average-down shortcut, 96, 96, 192, 384, 768, 768):
 * image [4][H][W] (RGBA in [-1, 1], channel-major; H and W multiples of 16) -> latent [(H / 16) (W / 16)][64], the packed, normalised
 * mean ((mu - mean) / std: the pipeline's _encode_vae_image with argmax, then _pack_latents). Returns false on an error. */
bool dev_vae21_encode(const zimage::SafeTensors& st, const float* image, int H, int W, float* latent);

/* the same encode in stages, for a caller that shares the device: begin runs conv_in (it reads image), run(n) the next n stages (a
 * resnet, a stride-2 convolution with its shortcut, or the middle attention: 17; each ends with the device idle), finish the head
 * into latent once every stage has run. dev_vae21_encode is begin, run(stages()), finish: the same kernels in the same order. st must
 * outlive it; begin returns null on an error, run and finish false. */
class Vae21Encode {
public:
    static std::unique_ptr<Vae21Encode> begin(const zimage::SafeTensors& st, const float* image, int H, int W);
    ~Vae21Encode();
    Vae21Encode(const Vae21Encode&) = delete;
    Vae21Encode& operator=(const Vae21Encode&) = delete;
    static int stages();
    int done() const;
    bool run(int n);
    bool finish(float* latent);
    struct State;  /* (qwenimage21_vae.cpp's) */

private:
    Vae21Encode();
    std::unique_ptr<State> s_;
};

}  // namespace qwenimage21

#endif /* QWENIMAGE21_VAE_H */
