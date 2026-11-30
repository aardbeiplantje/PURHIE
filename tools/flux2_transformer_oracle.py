#!/usr/bin/env python3
"""FLUX.2 klein 4B's transformer (diffusers' Flux2Transformer2DModel, the klein repo's transformer/ config and weights) for the engine's
stage check (tests/flux2_dit_verify.cpp): one denoising call on a seeded latent and the prompt's conditioning, with the taps the
engine exposes (token-major float32 files in OUT):
  packed.f32   [128][h][w]   the packed latent (the input)
  text.f32     [T][7680]     the prompt's conditioning (the text stage's stack)
  img_embed    [N][3072]     x_embedder(tokens)
  txt_embed    [T][3072]     context_embedder(text)
  temb         [3072]        the timestep embedding (after its two linears)
  dbl0_img, dbl0_txt         after double block 0
  dblN_img, dblN_txt         after the last double block
  sgl0         [S][3072]     after single block 0 (the joint [text; image] stream, S = T + N)
  sglN         [S][3072]     after the last single block
  out          [128][h][w]   the transformer's output (the velocity), channel-major, as the engine returns it
The transformer runs in float32 on the CPU; with --bf16-linear-inputs each linear layer's input is rounded to BF16 first (the
engine's tensor-core products take BF16 activations, as in the text stage's reference). Usage:
  flux2_transformer_oracle.py OUT [--h 8] [--w 8] [--t 0.7] [--seed 0] [--bf16-linear-inputs]
"""
import argparse
import os

import numpy as np
import torch
from safetensors.torch import load_file
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

TXT_REF = "/data/flux2-klein-ref/text-b/stack.f32"
TRANSFORMER = "/data/flux2-klein-4b/transformer.safetensors"
TXT_T = 26  # the prompt's tokens (the text stage's reference)
D = 3072


def write(out, name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--t", type=float, default=0.7, help="the pipeline's timestep / 1000 (the transformer multiplies by 1000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16-linear-inputs", action="store_true")
    ap.add_argument("--float64", action="store_true", help="the reference in float64 (to measure the float32 arithmetic noise)")
    ap.add_argument("--weights", default=TRANSFORMER)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # the klein repo's transformer/config.json
    model = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=128,
        out_channels=None,
        num_layers=5,
        num_single_layers=20,
        attention_head_dim=128,
        num_attention_heads=24,
        joint_attention_dim=7680,
        timestep_guidance_channels=256,
        mlp_ratio=3.0,
        axes_dims_rope=(32, 32, 32, 32),
        rope_theta=2000,
        eps=1e-6,
        guidance_embeds=False,
    ).float().eval()
    dtype = torch.float64 if a.float64 else torch.float32
    if a.float64:
        model = model.double()
    missing, unexpected = model.load_state_dict(load_file(a.weights), strict=False)
    if missing or unexpected:
        raise SystemExit(f"weights do not match the transformer: missing {missing[:5]} unexpected {unexpected[:5]}")

    if a.bf16_linear_inputs:
        def round_input(module, inputs):
            return (inputs[0].to(torch.bfloat16).to(dtype),) + tuple(inputs[1:])

        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.register_forward_pre_hook(round_input)

    h, w = a.h, a.w
    N = h * w
    g = torch.Generator().manual_seed(a.seed)
    packed = torch.randn(1, 128, h, w, generator=g).to(dtype)
    tokens = packed.permute(0, 2, 3, 1).reshape(1, N, 128)  # token (i, j) = packed[:, i, j]
    text = torch.from_numpy(np.fromfile(TXT_REF, dtype=np.float32).reshape(1, TXT_T, 7680).copy()).to(dtype)
    # the pipeline's position ids: image (0, i, j, 0), text (0, 0, 0, l)
    img_ids = torch.zeros(1, N, 4)
    ii, jj = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    img_ids[0, :, 1] = ii.reshape(-1).float()
    img_ids[0, :, 2] = jj.reshape(-1).float()
    txt_ids = torch.zeros(1, TXT_T, 4)
    txt_ids[0, :, 3] = torch.arange(TXT_T).float()

    taps = {}

    def keep(name):
        def hook(module, inputs, output):
            if isinstance(output, tuple):  # a double block: (encoder hidden states, hidden states)
                taps[name + "_txt"], taps[name + "_img"] = output[0], output[1]
            else:
                taps[name] = output
        return hook

    model.x_embedder.register_forward_hook(keep("img_embed"))
    model.context_embedder.register_forward_hook(keep("txt_embed"))
    model.time_guidance_embed.register_forward_hook(keep("temb"))
    model.transformer_blocks[0].register_forward_hook(keep("dbl0"))
    model.transformer_blocks[-1].register_forward_hook(keep("dblN"))
    model.single_transformer_blocks[0].register_forward_hook(keep("sgl0"))
    model.single_transformer_blocks[-1].register_forward_hook(keep("sglN"))
    model.norm_out.register_forward_hook(keep("norm_out"))
    model.transformer_blocks[0].attn.register_forward_hook(keep("dbl0_attn"))
    model.transformer_blocks[0].ff.register_forward_hook(keep("dbl0_ff"))

    with torch.no_grad():
        out = model(
            hidden_states=tokens,
            encoder_hidden_states=text,
            timestep=torch.tensor([a.t], dtype=dtype),
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=None,
            return_dict=False,
        )[0]
    write(a.out, "packed.f32", packed[0].numpy())
    write(a.out, "text.f32", text[0].numpy())
    write(a.out, "img_embed", taps["img_embed"][0].numpy())
    write(a.out, "txt_embed", taps["txt_embed"][0].numpy())
    write(a.out, "temb", taps["temb"][0].numpy())
    write(a.out, "dbl0_img", taps["dbl0_img"][0].numpy())
    write(a.out, "dbl0_txt", taps["dbl0_txt"][0].numpy())
    write(a.out, "dblN_img", taps["dblN_img"][0].numpy())
    write(a.out, "dblN_txt", taps["dblN_txt"][0].numpy())
    write(a.out, "sgl0", taps["sgl0"][0].numpy())
    write(a.out, "sglN", taps["sglN"][0].numpy())
    write(a.out, "norm_out", taps["norm_out"][0].numpy())
    # the attention module returns (image, text): the image part is the first element (the keep() hook names it "_txt")
    write(a.out, "dbl0_attn", taps["dbl0_attn_txt"][0].numpy())
    write(a.out, "dbl0_ff", taps["dbl0_ff"][0].numpy())
    write(a.out, "out", out[0].reshape(h, w, 128).permute(2, 0, 1).numpy())
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"h {h}\nw {w}\nN {N}\nT {TXT_T}\nt {a.t}\nseed {a.seed}\nbf16_linear_inputs {int(a.bf16_linear_inputs)}\n")
    print(f"tokens {N} image + {TXT_T} text, out {tuple(out.shape)}, written to {a.out}")


if __name__ == "__main__":
    main()
