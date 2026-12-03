#!/usr/bin/env python3
"""FLUX.2 dev's transformer (diffusers' Flux2Transformer2DModel, the dev checkpoint's BFL-format weights converted by diffusers'
convert_flux2_transformer_checkpoint_to_diffusers) for the engine's stage check: one denoising call on a seeded latent, a seeded text
conditioning and the guidance, with the taps the engine exposes (token-major float32 files in OUT, as flux2_transformer_oracle.py):
  packed.f32   [128][h][w]   the packed latent (the input)
  text.f32     [T][15360]    the text conditioning (seeded: the Mistral text stage is not on the engine yet)
  img_embed    [N][6144]     x_embedder(tokens)
  txt_embed    [T][6144]     context_embedder(text)
  temb         [6144]        the timestep and guidance embedding (after its linears)
  dbl0_img, dbl0_txt         after double block 0
  dbl0_attn, dbl0_ff         double block 0's attention and feed-forward outputs (the image stream)
  sgl0         [S][6144]     after single block 0 (the joint [text; image] stream, S = T + N)
  norm_out     [N][6144]     the output's AdaLN (the projection's input)
  out          [128][h][w]   the output with the layers written: --double and --single blocks (the full model is 8 and 48)
The checkpoint is FP8 E4M3 in the MLP and the single-block linears, with a per-tensor weight_scale: the oracle dequantises them
(value = fp8 * weight_scale) to float32, and reads only the tensors of the blocks it runs (the file is 35 GB). Usage:
  flux2_dev_transformer_oracle.py OUT [--double 1] [--single 1] [--h 8] [--w 8] [--t 0.7] [--guidance 4.0] [--seed 0]
                                  [--bf16-linear-inputs]
"""
import argparse
import os

import numpy as np
import torch
from safetensors import safe_open
from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

WEIGHTS = "/comfyui/diffusion_models/flux2_dev_fp8mixed.safetensors"
TXT_T = 26  # the text tokens of the check (seeded)
D = 6144
CTX = 15360


def write(out, name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name))


def needed_keys(double, single):
    keys = ["img_in.weight", "txt_in.weight", "time_in.in_layer.weight", "time_in.out_layer.weight",
            "guidance_in.in_layer.weight", "guidance_in.out_layer.weight",
            "double_stream_modulation_img.lin.weight", "double_stream_modulation_txt.lin.weight",
            "single_stream_modulation.lin.weight", "final_layer.adaLN_modulation.1.weight", "final_layer.linear.weight"]
    for i in range(double):
        p = f"double_blocks.{i}."
        for s in ("img", "txt"):
            keys += [f"{p}{s}_attn.qkv.weight", f"{p}{s}_attn.proj.weight",
                     f"{p}{s}_attn.norm.query_norm.scale", f"{p}{s}_attn.norm.key_norm.scale",
                     f"{p}{s}_mlp.0.weight", f"{p}{s}_mlp.2.weight"]
    for i in range(single):
        p = f"single_blocks.{i}."
        keys += [f"{p}linear1.weight", f"{p}linear2.weight", f"{p}norm.query_norm.scale", f"{p}norm.key_norm.scale"]
    return keys


def load_dequantised(path, keys):
    """The named tensors as float32; an FP8 weight times its weight_scale."""
    out = {}
    with safe_open(path, framework="pt") as f:
        present = set(f.keys())
        for k in keys:
            if k not in present:
                raise SystemExit(f"{path}: no tensor {k}")
            t = f.get_tensor(k)
            if t.dtype == torch.float8_e4m3fn:
                scale = f.get_tensor(k[: -len(".weight")] + ".weight_scale").to(torch.float32)
                t = t.to(torch.float32) * scale
            out[k] = t.to(torch.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--double", type=int, default=1, help="double-stream blocks run (the full model has 8)")
    ap.add_argument("--single", type=int, default=1, help="single-stream blocks run (the full model has 48)")
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--t", type=float, default=0.7, help="the pipeline's timestep / 1000 (the transformer multiplies by 1000)")
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16-linear-inputs", action="store_true")
    ap.add_argument("--weights", default=WEIGHTS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # the dev repo's transformer config: 48 heads of 128 (width 6144), mlp ratio 3, guidance embedding, 4-axis RoPE with theta 2000
    model = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=128,
        out_channels=None,
        num_layers=a.double,
        num_single_layers=a.single,
        attention_head_dim=128,
        num_attention_heads=48,
        joint_attention_dim=CTX,
        timestep_guidance_channels=256,
        mlp_ratio=3.0,
        axes_dims_rope=(32, 32, 32, 32),
        rope_theta=2000,
        eps=1e-6,
        guidance_embeds=True,
    ).float().eval()

    bfl = load_dequantised(a.weights, needed_keys(a.double, a.single))
    diffusers_sd = convert_flux2_transformer_checkpoint_to_diffusers(bfl)
    missing, unexpected = model.load_state_dict(diffusers_sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"weights do not match the transformer: missing {missing[:5]} unexpected {unexpected[:5]}")
    del bfl, diffusers_sd

    if a.bf16_linear_inputs:
        def round_input(module, inputs):
            return (inputs[0].to(torch.bfloat16).to(torch.float32),) + tuple(inputs[1:])

        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.register_forward_pre_hook(round_input)

    h, w = a.h, a.w
    N = h * w
    g = torch.Generator().manual_seed(a.seed)
    packed = torch.randn(1, 128, h, w, generator=g)
    tokens = packed.permute(0, 2, 3, 1).reshape(1, N, 128)  # token (i, j) = packed[:, i, j]
    text = torch.randn(1, TXT_T, CTX, generator=g) * 0.1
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
    model.single_transformer_blocks[0].register_forward_hook(keep("sgl0"))
    model.norm_out.register_forward_hook(keep("norm_out"))
    model.transformer_blocks[0].attn.register_forward_hook(keep("dbl0_attn"))
    model.transformer_blocks[0].ff.register_forward_hook(keep("dbl0_ff"))

    with torch.no_grad():
        out = model(
            hidden_states=tokens,
            encoder_hidden_states=text,
            timestep=torch.tensor([a.t], dtype=torch.float32),
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=torch.tensor([a.guidance], dtype=torch.float32),
            return_dict=False,
        )[0]
    write(a.out, "packed.f32", packed[0].numpy())
    write(a.out, "text.f32", text[0].numpy())
    write(a.out, "img_embed", taps["img_embed"][0].numpy())
    write(a.out, "txt_embed", taps["txt_embed"][0].numpy())
    write(a.out, "temb", taps["temb"][0].numpy())
    write(a.out, "dbl0_img", taps["dbl0_img"][0].numpy())
    write(a.out, "dbl0_txt", taps["dbl0_txt"][0].numpy())
    write(a.out, "dbl0_attn", taps["dbl0_attn_txt"][0].numpy())
    write(a.out, "dbl0_ff", taps["dbl0_ff"][0].numpy())
    write(a.out, "sgl0", taps["sgl0"][0].numpy())
    write(a.out, "norm_out", taps["norm_out"][0].numpy())
    write(a.out, "out", out[0].reshape(h, w, 128).permute(2, 0, 1).numpy())
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"h {h}\nw {w}\nN {N}\nT {TXT_T}\nt {a.t}\nguidance {a.guidance}\nseed {a.seed}\n"
                f"double {a.double}\nsingle {a.single}\nbf16_linear_inputs {int(a.bf16_linear_inputs)}\n")
    print(f"tokens {N} image + {TXT_T} text, {a.double} double and {a.single} single blocks, out {tuple(out.shape)}, written to {a.out}")


if __name__ == "__main__":
    main()
