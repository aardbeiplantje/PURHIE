#!/usr/bin/env python3
"""FLUX.2 klein 4B's sampling for the engine's stage check (tests/flux2_generate_verify.cpp): diffusers' Flux2KleinPipeline loop with
its own scheduler (FlowMatchEulerDiscreteScheduler, the klein repo's scheduler config), its own compute_empirical_mu, the transformer
(the klein weights, float32 with the BF16 rounding of the linear layers' inputs) and the VAE (the batch-norm, the unpatchify, the
decoder). The start is seeded noise [128][h][w] (the pipeline's packed latents, channel-major); the text is the text stage's
conditioning (text-b). Writes OUT/: noise.f32, sigmas.f32 (steps + 1), timesteps.f32 (steps), latents.f32 ([128][h][w] after the
last step), image.f32 ([3][16h][16w], the decoder's raw output), meta.txt.
Usage: flux2_sampler_oracle.py OUT [--h 16] [--w 16] [--steps 4] [--seed 0]
"""
import argparse
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

TXT_REF = "/data/flux2-klein-ref/text-b/stack.f32"
TRANSFORMER = "/data/flux2-klein-4b/transformer.safetensors"
SCHEDULER = "/data/flux2-klein-4b/scheduler/scheduler_config.json"
VAE = "/comfyui/vae/flux2-vae.safetensors"
TXT_T = 26


def write(out, name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--h", type=int, default=16, help="the packed latent's height (the image is 16 x h)")
    ap.add_argument("--w", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", type=float, default=0.0, help="scale the start noise by 1 + perturb (the sensitivity measure)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h, w, steps = a.h, a.w, a.steps
    N = h * w

    transformer = Flux2Transformer2DModel(
        patch_size=1, in_channels=128, out_channels=None, num_layers=5, num_single_layers=20, attention_head_dim=128,
        num_attention_heads=24, joint_attention_dim=7680, timestep_guidance_channels=256, mlp_ratio=3.0,
        axes_dims_rope=(32, 32, 32, 32), rope_theta=2000, eps=1e-6, guidance_embeds=False,
    ).float().eval()
    missing, unexpected = transformer.load_state_dict(load_file(TRANSFORMER), strict=False)
    if missing or unexpected:
        raise SystemExit(f"transformer weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    for mod in transformer.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.register_forward_pre_hook(
                lambda m, inp: (inp[0].to(torch.bfloat16).to(torch.float32),) + tuple(inp[1:]))
    vae = AutoencoderKLFlux2().float().eval()
    missing, unexpected = vae.load_state_dict(load_file(VAE), strict=False)
    if missing or unexpected:
        raise SystemExit(f"VAE weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")

    # the pipeline's schedule: linspace sigmas, the empirical mu of the image's token count, the scheduler's own time shift
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(json.load(open(SCHEDULER)))
    sigmas_in = np.linspace(1.0, 1 / steps, steps)
    mu = compute_empirical_mu(image_seq_len=N, num_steps=steps)
    scheduler.set_timesteps(sigmas=sigmas_in, device="cpu", mu=mu)
    timesteps = scheduler.timesteps.clone()
    sigmas = scheduler.sigmas.clone()

    text = torch.from_numpy(np.fromfile(TXT_REF, dtype=np.float32).reshape(1, TXT_T, 7680).copy())
    img_ids = torch.zeros(1, N, 4)
    ii, jj = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    img_ids[0, :, 1] = ii.reshape(-1).float()
    img_ids[0, :, 2] = jj.reshape(-1).float()
    txt_ids = torch.zeros(1, TXT_T, 4)
    txt_ids[0, :, 3] = torch.arange(TXT_T).float()

    g = torch.Generator().manual_seed(a.seed)
    latents = torch.randn(1, 128, h, w, generator=g)  # the pipeline's randn of the packed shape (channel-major here)
    latents = latents * (1.0 + a.perturb)
    noise = latents.clone()
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            tokens = latents.permute(0, 2, 3, 1).reshape(1, N, 128)
            timestep = t.expand(1).to(torch.float32)
            noise_pred = transformer(
                hidden_states=tokens, timestep=timestep / 1000, guidance=None, encoder_hidden_states=text,
                txt_ids=txt_ids, img_ids=img_ids, return_dict=False,
            )[0]
            noise_pred = noise_pred.reshape(1, h, w, 128).permute(0, 3, 1, 2)
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            print(f"step {i}: t {float(t):.2f}, sigma {float(sigmas[i]):.4f} -> {float(sigmas[i + 1]):.4f}", flush=True)

        # the decode (the pipeline's): the batch-norm denormalises the packed channels, then unpatchify, then vae.decode
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
        x = latents * std + mean
        x = x.reshape(1, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * h, 2 * w)
        image = vae.decode(x, return_dict=False)[0]

    write(a.out, "noise.f32", noise[0].numpy())
    write(a.out, "sigmas.f32", sigmas.numpy())
    write(a.out, "timesteps.f32", timesteps.numpy())
    write(a.out, "latents.f32", latents[0].numpy())
    write(a.out, "image.f32", image[0].numpy())
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"h {h}\nw {w}\nN {N}\nT {TXT_T}\nsteps {steps}\nseed {a.seed}\nmu {mu:.9f}\n")
    print(f"image {tuple(image.shape)}, max |x| {float(image.abs().max()):.4f}, written to {a.out}")


if __name__ == "__main__":
    main()
