#!/usr/bin/env python3
"""The FLUX.2 VAE decoder (AutoencoderKLFlux2, the klein repo's vae/ config, the file flux2-vae.safetensors) for the engine's stage
check (tests/flux2_vae_verify.cpp), as diffusers' Flux2KleinPipeline decodes its latents: the packed latents [128][H/16][W/16] are
denormalised by the batch-norm (x * sqrt(running_var + eps) + running_mean, per channel), unpatchified (channel c * 4 + a * 2 + b
to pixel (2h + a, 2w + b) of the 32 channels), then vae.decode (post_quant_conv, decoder): [3][H][W], the raw decoder output.

The latent is seeded random noise in the normalised space (the stage check is the decoder's arithmetic, not an image).
Writes OUT/packed.f32 ([128][h][w]), OUT/image.f32 ([3][H][W]) and OUT/meta.txt. Runs on the CPU in float32.
Usage: flux2_vae_oracle.py OUT [--h 16] [--w 16] [--seed 0] [--weights FILE]
"""
import argparse
import os

import numpy as np
import torch
from safetensors.torch import load_file
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--h", type=int, default=16, help="the packed latent's height (the image is 16 x h)")
    ap.add_argument("--w", type=int, default=16, help="the packed latent's width (the image is 16 x w)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default="/comfyui/vae/flux2-vae.safetensors")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # the klein repo's vae/config.json: the constructor's defaults (32 latent channels, 2 x 2 patches, batch-norm eps 1e-4)
    vae = AutoencoderKLFlux2().float().eval()
    missing, unexpected = vae.load_state_dict(load_file(a.weights), strict=False)
    if missing or unexpected:
        raise SystemExit(f"weights do not match AutoencoderKLFlux2: missing {missing[:5]} unexpected {unexpected[:5]}")

    g = torch.Generator().manual_seed(a.seed)
    packed = torch.randn(1, 128, a.h, a.w, generator=g)  # [1][128][h][w], normalised
    with torch.no_grad():
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
        x = packed * std + mean  # the batch-norm's denormalisation (the pipeline's)
        # unpatchify (the pipeline's _unpatchify_latents): [1][128][h][w] -> [1][32][2h][2w]
        x = x.reshape(1, 32, 2, 2, a.h, a.w).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * a.h, 2 * a.w)
        image = vae.decode(x, return_dict=False)[0]  # [1][3][16h][16w]

    packed.numpy().astype(np.float32)[0].tofile(os.path.join(a.out, "packed.f32"))
    arr = image.numpy().astype(np.float32)[0]
    arr.tofile(os.path.join(a.out, "image.f32"))
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"packed 128 {a.h} {a.w}\nimage 3 {arr.shape[1]} {arr.shape[2]}\nseed {a.seed}\n")
        f.write(f"max_abs {float(np.abs(arr).max()):.6f}\n")
    print(f"packed [128][{a.h}][{a.w}] -> image {tuple(arr.shape)}, max |x| {float(np.abs(arr).max()):.4f}, written to {a.out}")


if __name__ == "__main__":
    main()
