#!/usr/bin/env python3
"""FLUX.2 klein's image edit for the engine's checks (tests/flux2_edit_verify.cpp), as diffusers' Flux2KleinPipeline runs it with
an image: the reference picture (a synthetic one, or --image) through Flux2ImageProcessor (the area resize to 1024 x 1024 when it is
larger, the sides floored to multiples of 16, the centred cover-crop), the VAE encoder's mode (vae.encode(...).latent_dist.mode()),
the pipeline's patchify (_patchify_latents) and the batch-norm normalisation; the reference tokens go after the noise tokens with
the image ids (t = 10, h, w, 0) and the transformer's output keeps the noise rows; then the sampler loop and the decode (as
flux2_sampler_oracle.py). The text is text-b's stack (the same conditioning as the sampler check). The transformer and the decoder
run in float32, with the linear layers' inputs rounded to BF16 as the sampler oracle does by default; --float-linears turns that
rounding off (the whole model in float32: the pure reference, klein9b-f32). The encoder runs in float32.

--variant dev and dev-nvfp4 are FLUX.2 dev's transformer (8 + 48 blocks, a guidance embedding, the text stack of flux2-dev-ref/text-a:
512 rows). In float32 it is about 128 GB, so its blocks are streamed: each block's weights are read (and dequantised) just before it runs
and dropped after it, the next block's read on a thread meanwhile; a few GB in memory at a time, the same arithmetic.
--variant klein4b (the default) is the 4B check above. klein9b and klein9b-nvfp4 are the klein 9B's transformer from BFL's file (BF16,
or NVFP4 with its block linears dequantised by flux2_nvfp4_decode, as the engine reads them: their inputs keep float32, the BF16
layers' are rounded), with the 9B config and its Qwen3-8B text stack of the same prompt (text-a). The scheduler is the klein repo's
(the 9B folder has none here).

Writes OUT/: ref.png (the picture as given), ref_pix.f32 ([3][ph][pw], the preprocessed picture in [-1, 1]), ref_packed.f32
([128][rh][rw], the reference latents as the transformer takes them), noise.f32, sigmas.f32, timesteps.f32, velocity0.f32
([128][h][w]: the first step's velocity over the noise rows), latents.f32 ([128][h][w] after the last step), image.f32, and per step
velocity{i}.f32 (the noise rows' velocity) and latents{i+1}.f32 (the latents after step i)
([3][16h][16w], the decoder's raw output), meta.txt.
Usage: flux2_edit_oracle.py OUT [--variant klein4b|klein9b|klein9b-nvfp4|dev|dev-nvfp4] [--image PNG] [--ref-h 200] [--ref-w 300] [--h 0] [--w 0]
                             [--steps 4] [--seed 0]
  (--h / --w: the output's packed grid; 0: the reference's, as the pipeline's default size)
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

# (one BLAS thread a call: the streamed model splits its products over threads itself, 9 times faster here than OpenBLAS's own threads
# inside torch's; the environment decides when it sets this)
if any(v in ("dev", "dev-nvfp4") for v in sys.argv):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline, compute_empirical_mu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flux2_bfl_transformer_oracle import bf16_modules, load_bfl, needed_keys  # noqa: E402

# the engine's attention roundings (tools/flux2_attn_roundings.py: ATTN["mode"], --attn-variants in the probe: none, qkv, qkvp, qkvpt)
from flux2_attn_roundings import ATTN  # noqa: E402

SCHEDULER = "/data/flux2-klein-4b/scheduler/scheduler_config.json"
VAE = "/comfyui/vae/flux2-vae.safetensors"
NINE_B_CONFIG = "/models/FLUX.2-klein-9b/config.json"
VARIANTS = {
    # klein 4B: diffusers' transformer file, the text stack of text-b (Qwen3-4B)
    "klein4b": {"transformer": "/data/flux2-klein-4b/transformer.safetensors",
                "text": "/data/flux2-klein-ref/text-b/stack.f32", "config": None},
    # klein 9B: BFL's file in BF16, and the NVFP4 one; the text stack of text-a (the same prompt through Qwen3-8B)
    "klein9b": {"transformer": "/models/FLUX.2-klein-9b/flux-2-klein-9b.safetensors",
                "text": "/data/flux2-klein9b-ref/text-a/stack.f32", "config": NINE_B_CONFIG},
    "klein9b-nvfp4": {"transformer": "/models/FLUX.2-klein-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors",
                      "text": "/data/flux2-klein9b-ref/text-a/stack.f32", "config": NINE_B_CONFIG},
    # dev: the FP8 file and the NVFP4 one, their blocks streamed
    "dev": {"transformer": "/comfyui/diffusion_models/flux2_dev_fp8mixed.safetensors",
            "text": "/data/flux2-dev-ref/text-a/stack.f32", "config": None, "stream": True, "tokens": 512},
    # (the file was deleted 2026-12-27: tools/flux2_nvfp4_convert.cpp makes it from the FP8 one)
    "dev-nvfp4": {"transformer": "/data/flux2-dev-nvfp4/flux2_dev_nvfp4.safetensors",
                  "text": "/data/flux2-dev-ref/text-a/stack.f32", "config": None, "stream": True, "tokens": 512},
}


def picture(h, w):
    """A deterministic picture with a gradient, a checker and a disc (uint8 RGB)"""
    y, x = np.mgrid[0:h, 0:w]
    r = x * 255 // max(w - 1, 1)
    g = y * 255 // max(h - 1, 1)
    b = (((x // 24) + (y // 24)) % 2) * 200 + 28
    img = np.stack([r, g, b], -1).astype(np.uint8)
    rad = min(h, w) * 0.2
    img[(y - h * 0.4) ** 2 + (x - w * 0.6) ** 2 < rad * rad] = [230, 60, 40]
    return img


def write(out, name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name))


def load_klein9b(var):
    """The klein 9B's transformer in diffusers' layout, float32: BFL's file as it stores it (BF16, or NVFP4 dequantised), converted
    and assigned to a model built on the meta device (one copy in memory). Returns it with the names of the linear layers stored
    BF16 (their inputs are rounded to BF16; the quantised ones keep float32, as the engine's NVFP4 products do)."""
    cfg = {k: v for k, v in json.load(open(var["config"])).items() if not k.startswith("_")}
    cfg["axes_dims_rope"] = tuple(cfg["axes_dims_rope"])
    with torch.device("meta"):
        transformer = Flux2Transformer2DModel(**cfg)
    transformer.eval()
    keys = needed_keys(cfg["num_layers"], cfg["num_single_layers"], cfg["guidance_embeds"])
    bfl, quantised = load_bfl(var["transformer"], keys, torch.float32)
    shapes = {k: tuple(bfl[k].shape) for k in keys}
    stored_bf16 = bf16_modules(shapes, quantised)
    sd = convert_flux2_transformer_checkpoint_to_diffusers(bfl)
    del bfl
    missing, unexpected = transformer.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise SystemExit(f"transformer weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    if any(p.is_meta for p in transformer.parameters()):
        raise SystemExit("some transformer parameters were not loaded")
    return transformer, stored_bf16


def load_dev_streamed(path, dtype, float_linears):
    """FLUX.2 dev's transformer with its blocks on the meta device: a pre-hook gives a block its weights as dtype (read and dequantised on
    a thread while the block before it runs), a hook takes them away. The linear layers stored BF16 round their inputs to BF16 unless
    float_linears (as load_klein9b's callers do)."""
    with torch.device("meta"):
        model = Flux2Transformer2DModel(
            patch_size=1, in_channels=128, out_channels=None, num_layers=8, num_single_layers=48, attention_head_dim=128,
            num_attention_heads=48, joint_attention_dim=15360, timestep_guidance_channels=256, mlp_ratio=3.0,
            axes_dims_rope=(32, 32, 32, 32), rope_theta=2000, eps=1e-6, guidance_embeds=True)
    model.eval()
    keys = needed_keys(8, 48, True)

    def read(prefix):  # the tensors of a block (prefix: its BFL name), or the rest (None), by their diffusers names
        ks = [k for k in keys if (k.startswith(prefix) if prefix else not k.startswith(("double_blocks.", "single_blocks.")))]
        bfl, quantised = load_bfl(path, ks, dtype)
        bf16 = bf16_modules({k: tuple(bfl[k].shape) for k in ks}, quantised)
        return convert_flux2_transformer_checkpoint_to_diffusers(bfl), bf16

    def assign(mod, sd, prefix):
        want = {k for k, _ in mod.named_parameters()}
        have = {k[len(prefix):]: v for k, v in sd.items()}
        if want != set(have):
            raise SystemExit(f"{prefix or 'transformer'}: weights mismatch: {sorted(want ^ set(have))[:5]}")
        mod.load_state_dict(have, strict=True, assign=True)

    def round_input(m, inp):
        return (inp[0].to(torch.bfloat16).to(dtype),) + tuple(inp[1:]) if m.round_bf16 else None

    cores = os.cpu_count() or 1
    workers = ThreadPoolExecutor(cores)

    def split_linear(m):  # the product in pieces of the output's columns, a thread each (the same values)
        def forward(x):
            if m.weight.shape[0] < 64 * cores:
                return torch.nn.functional.linear(x, m.weight)
            return torch.cat(list(workers.map(lambda w: torch.nn.functional.linear(x, w), m.weight.chunk(cores))), -1)
        return forward

    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            assert m.bias is None
            m.forward = split_linear(m)
            m.round_bf16 = False
            m.register_forward_pre_hook(round_input)

    def mark(mod, prefix, bf16):
        for name, m in mod.named_modules():
            if isinstance(m, torch.nn.Linear):
                m.round_bf16 = not float_linears and f"{prefix}{name}.weight" in bf16

    sd, bf16 = read(None)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if unexpected or any(not k.startswith(("transformer_blocks.", "single_transformer_blocks.")) for k in missing):
        raise SystemExit(f"transformer weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    mark(model, "", bf16)

    blocks = [(b, f"double_blocks.{i}.", f"transformer_blocks.{i}.") for i, b in enumerate(model.transformer_blocks)]
    blocks += [(b, f"single_blocks.{i}.", f"single_transformer_blocks.{i}.") for i, b in enumerate(model.single_transformer_blocks)]
    pool, ahead = ThreadPoolExecutor(1), {}

    def load(n):
        def hook(mod, inp):
            f = ahead.pop(n, None)
            sd, bf16 = f.result() if f else read(blocks[n][1])
            assign(mod, sd, blocks[n][2])
            mark(mod, blocks[n][2], bf16)
            if n + 1 < len(blocks):
                ahead[n + 1] = pool.submit(read, blocks[n + 1][1])
        return hook

    def drop(mod, inp, out):
        print(".", end="", flush=True)
        mod.to("meta")

    for n, (b, _, _) in enumerate(blocks):
        b.register_forward_pre_hook(load(n))
        b.register_forward_hook(drop)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="klein4b")
    ap.add_argument("--image", default=None, help="a picture file (default: the synthetic one of --ref-h x --ref-w)")
    ap.add_argument("--ref-h", type=int, default=200)
    ap.add_argument("--ref-w", type=int, default=300)
    ap.add_argument("--h", type=int, default=0, help="the output's packed height (0: the reference's)")
    ap.add_argument("--w", type=int, default=0, help="the output's packed width (0: the reference's)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=4.0, help="the guidance embedding's value (dev only)")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="scale the start noise by 1 + perturb (the sensitivity measure: how far the latents move for a tiny change)")
    ap.add_argument("--prep-only", action="store_true", help="only the reference's preprocessing (ref.png, ref_pix.f32, meta)")
    ap.add_argument("--attn-variants", default="none",
                    help="comma list of none, qkv, qkvp, qkvpt: the probes' attention with the engine's BF16 roundings (see ATTN); one set of "
                         "probe outputs per variant, probe_VARIANT_velocitySTEP_J.f32")
    ap.add_argument("--float-linears", action="store_true",
                    help="no BF16 rounding of the linear layers' inputs (the whole model in float32): a diagnosis of the BF16 products")
    ap.add_argument("--native-bf16", action="store_true",
                    help="the transformer in BF16 as diffusers' pipeline runs it: its weights and activations, the inputs cast to BF16, "
                         "the timestep cast by the model; the VAE and the scheduler stay float32 (the sampler's native precision)")
    ap.add_argument("--probe", action="append", default=[], metavar="STEP:FILE",
                    help="the velocity of step STEP at the latents in FILE (float32 [128][h][w]), written as probe_velocity{STEP}.f32; "
                         "the run ends there (a diagnosis: the engine's states against the oracle's velocity)")
    ap.add_argument("--taps", action="store_true",
                    help="with --probe: the same pass's stages as probe_tap_NAME_J.f32 (the engine's FLUX2_EDIT_TAPS names: img_embed, "
                         "txt_embed, temb, dbl0_txt, dbl0_img, dblN_txt, dblN_img, sgl0, sglN, norm_out), for the stage-by-stage sensitivity")
    ap.add_argument("--sampler-attn", choices=["none", "qkv", "qkvp", "qkvpt"], default="none",
                    help="the attention roundings for the sampler's four steps (the engine's BF16 flash attention; qkvpt is its tile-wise "
                         "form), the reference that shares the engine's arithmetic. none: the float32 attention (the default)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    img = Image.open(a.image).convert("RGB") if a.image else Image.fromarray(picture(a.ref_h, a.ref_w))
    img.save(os.path.join(a.out, "ref.png"))
    proc = Flux2ImageProcessor(vae_scale_factor=16)  # (the pipeline's: vae_scale_factor * 2)
    orig_w, orig_h = img.width, img.height
    if img.width * img.height > 1024 * 1024:  # the pipeline's rule: the picture above the target area is resized to it
        img = proc._resize_to_target_area(img, 1024 * 1024)
    multiple_of = 16
    W16 = (img.width // multiple_of) * multiple_of
    H16 = (img.height // multiple_of) * multiple_of
    pix = proc.preprocess(img, height=H16, width=W16, resize_mode="crop")  # [1][3][H16][W16] in [-1, 1]
    ph, pw = H16, W16
    rh, rw = ph // 16, pw // 16
    if a.prep_only:
        write(a.out, "ref_pix.f32", pix[0].numpy())
        with open(os.path.join(a.out, "meta.txt"), "w") as f:
            f.write(f"ref_orig {orig_w} {orig_h}\nph {ph}\npw {pw}\nrh {rh}\nrw {rw}\n")
        print(f"reference {orig_h}x{orig_w} -> {ph}x{pw} (grid {rh}x{rw}), written to {a.out}")
        return
    h = a.h or rh
    w = a.w or rw
    N = h * w
    TXT_T = VARIANTS[a.variant].get("tokens", 26)

    vae = AutoencoderKLFlux2().float().eval()
    missing, unexpected = vae.load_state_dict(load_file(VAE), strict=False)
    if missing or unexpected:
        raise SystemExit(f"VAE weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    var = VARIANTS[a.variant]
    if var.get("stream"):
        transformer = load_dev_streamed(var["transformer"], torch.bfloat16 if a.native_bf16 else torch.float32, a.float_linears or a.native_bf16)
        stored_bf16 = set()  # (its hooks are in)
    elif var["config"] is None:  # klein 4B: its diffusers file, every linear layer BF16
        transformer = Flux2Transformer2DModel(
            patch_size=1, in_channels=128, out_channels=None, num_layers=5, num_single_layers=20, attention_head_dim=128,
            num_attention_heads=24, joint_attention_dim=7680, timestep_guidance_channels=256, mlp_ratio=3.0,
            axes_dims_rope=(32, 32, 32, 32), rope_theta=2000, eps=1e-6, guidance_embeds=False,
        ).float().eval()
        missing, unexpected = transformer.load_state_dict(load_file(var["transformer"]), strict=False)
        if missing or unexpected:
            raise SystemExit(f"transformer weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        stored_bf16 = None  # (None: every linear layer)
    else:
        transformer, stored_bf16 = load_klein9b(var)
    if a.native_bf16 and not var.get("stream"):  # the native pipeline: every weight and activation in BF16 (the model casts the timestep itself)
        transformer = transformer.to(torch.bfloat16)
    for name, mod in transformer.named_modules():
        if not a.float_linears and not a.native_bf16 and isinstance(mod, torch.nn.Linear) and (stored_bf16 is None or f"{name}.weight" in stored_bf16):
            mod.register_forward_pre_hook(lambda m, inp: (inp[0].to(torch.bfloat16).to(torch.float32),) + tuple(inp[1:]))

    with torch.no_grad():
        # the reference: _encode_vae_image (the mode, the patchify, the batch-norm), then the packed tokens and their ids
        lat = vae.encode(pix).latent_dist.mode()  # [1][32][ph / 8][pw / 8]
        packed_ref = Flux2KleinPipeline._patchify_latents(lat)  # [1][128][rh][rw]
        bn_mean = vae.bn.running_mean.view(1, -1, 1, 1)
        bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
        packed_ref = (packed_ref - bn_mean) / bn_std
        ref_tokens = packed_ref.permute(0, 2, 3, 1).reshape(1, rh * rw, 128)
        ref_ids = torch.zeros(1, rh * rw, 4)
        ri, rj = torch.meshgrid(torch.arange(rh), torch.arange(rw), indexing="ij")
        ref_ids[0, :, 0] = 10.0  # the first reference image's time coordinate: scale + scale * 0
        ref_ids[0, :, 1] = ri.reshape(-1).float()
        ref_ids[0, :, 2] = rj.reshape(-1).float()

        # the schedule: the empirical mu of the noise tokens (the pipeline's latents.shape[1])
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(json.load(open(SCHEDULER)))
        sigmas_in = np.linspace(1.0, 1 / a.steps, a.steps)
        mu = compute_empirical_mu(image_seq_len=N, num_steps=a.steps)
        scheduler.set_timesteps(sigmas=sigmas_in, device="cpu", mu=mu)
        timesteps = scheduler.timesteps.clone()
        sigmas = scheduler.sigmas.clone()

        text = torch.from_numpy(np.fromfile(var["text"], dtype=np.float32).reshape(1, TXT_T, transformer.config.joint_attention_dim).copy())
        guidance = torch.tensor([a.guidance]) if transformer.config.guidance_embeds else None  # (dev's; klein has none)
        dt = torch.bfloat16 if a.native_bf16 else torch.float32  # the transformer's input dtype (native: the pipeline's BF16 inputs)
        text = text.to(dt)
        ref_tokens = ref_tokens.to(dt)
        img_ids = torch.zeros(1, N, 4)
        ii, jj = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        img_ids[0, :, 1] = ii.reshape(-1).float()
        img_ids[0, :, 2] = jj.reshape(-1).float()
        txt_ids = torch.zeros(1, TXT_T, 4)
        txt_ids[0, :, 3] = torch.arange(TXT_T).float()

        for variant, j, spec in ((v, j, s) for v in a.attn_variants.split(",") for j, s in enumerate(a.probe)):
            # the transformer's velocity at the given latents of each step (no sampler, no decode), with each attention variant
            ATTN["mode"] = variant
            k, path = spec.split(":", 1)
            k = int(k)
            x = torch.from_numpy(np.fromfile(path, dtype=np.float32).reshape(1, 128, h, w).copy())
            hidden = torch.cat([x.permute(0, 2, 3, 1).reshape(1, N, 128), ref_tokens], dim=1)
            taps, handles = {}, []
            if a.taps:  # the stages of this pass, by module: the outputs, flattened (the engine's taps' layout)
                def keep(name, pick=lambda o: o):
                    def hook(mod, inp, out):
                        taps[name] = pick(out).detach().float().reshape(-1).numpy().copy()
                    return hook
                handles = [
                    transformer.x_embedder.register_forward_hook(keep("img_embed")),
                    transformer.context_embedder.register_forward_hook(keep("txt_embed")),
                    transformer.time_guidance_embed.register_forward_hook(keep("temb")),
                    transformer.transformer_blocks[0].register_forward_hook(keep("dbl0_txt", lambda o: o[0])),
                    transformer.transformer_blocks[0].register_forward_hook(keep("dbl0_img", lambda o: o[1])),
                    transformer.transformer_blocks[-1].register_forward_hook(keep("dblN_txt", lambda o: o[0])),
                    transformer.transformer_blocks[-1].register_forward_hook(keep("dblN_img", lambda o: o[1])),
                    transformer.single_transformer_blocks[0].register_forward_hook(keep("sgl0")),
                    transformer.single_transformer_blocks[-1].register_forward_hook(keep("sglN")),
                    transformer.norm_out.register_forward_hook(keep("norm_out")),
                ]
            out = transformer(
                hidden_states=hidden, timestep=timesteps[k].expand(1).to(torch.float32) / 1000, guidance=guidance,
                encoder_hidden_states=text, txt_ids=txt_ids, img_ids=torch.cat([img_ids, ref_ids], dim=1), return_dict=False,
            )[0]
            for hd in handles:
                hd.remove()
            for name, arr in taps.items():
                write(a.out, f"probe_tap_{name}_{j}.f32", arr)
            write(a.out, f"probe_{variant}_velocity{k}_{j}.f32", out[0, :N].reshape(h, w, 128).permute(2, 0, 1).numpy())
            print(f"probe ({variant}): the velocity of step {k} at {path} written", flush=True)
        ATTN["mode"] = "none"
        if a.probe:
            return
        ATTN["mode"] = a.sampler_attn  # the sampler's steps (the decode is the VAE's, no attention)

        g = torch.Generator().manual_seed(a.seed)
        latents = torch.randn(1, 128, h, w, generator=g) * (1.0 + a.perturb)
        noise = latents.clone()
        velocity0 = None
        for i, t in enumerate(timesteps):
            tokens = latents.permute(0, 2, 3, 1).reshape(1, N, 128)
            hidden = torch.cat([tokens, ref_tokens], dim=1).to(dt)  # the reference tokens after the noise's
            ids = torch.cat([img_ids, ref_ids], dim=1)
            timestep = t.expand(1).to(torch.float32)
            out = transformer(
                hidden_states=hidden, timestep=timestep / 1000, guidance=guidance, encoder_hidden_states=text,
                txt_ids=txt_ids, img_ids=ids, return_dict=False,
            )[0]
            noise_pred = out[:, :N].float().reshape(1, h, w, 128).permute(0, 3, 1, 2)  # the noise rows only (float32 for the sampler)
            if i == 0:
                velocity0 = noise_pred[0].clone()
            # each step's velocity and the latents after it: the engine's sampler is checked step by step (velocity{i}, latents{i+1})
            write(a.out, f"velocity{i}.f32", noise_pred[0].numpy())
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            write(a.out, f"latents{i + 1}.f32", latents[0].numpy())
            print(f"step {i}: t {float(t):.2f}, sigma {float(sigmas[i]):.4f} -> {float(sigmas[i + 1]):.4f}", flush=True)

        # the decode (the pipeline's): the batch-norm denormalises the packed channels, then unpatchify, then vae.decode
        x = latents * bn_std + bn_mean
        x = x.reshape(1, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * h, 2 * w)
        image = vae.decode(x, return_dict=False)[0]

    write(a.out, "ref_pix.f32", pix[0].numpy())
    write(a.out, "ref_packed.f32", packed_ref[0].numpy())
    write(a.out, "noise.f32", noise[0].numpy())
    write(a.out, "sigmas.f32", sigmas.numpy())
    write(a.out, "timesteps.f32", timesteps.numpy())
    write(a.out, "velocity0.f32", velocity0.numpy())
    write(a.out, "latents.f32", latents[0].numpy())
    write(a.out, "image.f32", image[0].numpy())
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"variant {a.variant}\nref_orig {orig_w} {orig_h}\n")
        f.write(f"ph {ph}\npw {pw}\nrh {rh}\nrw {rw}\nh {h}\nw {w}\nN {N}\nT {TXT_T}\nsteps {a.steps}\nguidance {a.guidance if guidance is not None else 0}\nseed {a.seed}\nmu {mu:.9f}\n")
        f.write(f"native_bf16 {int(a.native_bf16)}\nfloat_linears {int(a.float_linears)}\nsampler_attn {a.sampler_attn}\n")
    print(f"reference {ph}x{pw} -> {rh}x{rw} tokens, output {16 * h}x{16 * w}, image {tuple(image.shape)}, written to {a.out}")


if __name__ == "__main__":
    main()
