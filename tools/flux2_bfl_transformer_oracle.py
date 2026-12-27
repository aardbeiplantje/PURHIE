#!/usr/bin/env python3
"""FLUX.2's transformer in BFL's layout (diffusers' Flux2Transformer2DModel, the checkpoint's weights converted by diffusers'
convert_flux2_transformer_checkpoint_to_diffusers) for the engine's stage check (tests/flux2_dit_verify.cpp): one denoising call on a
seeded latent and a seeded text conditioning, with the taps the engine exposes (token-major float32 files in OUT):
  packed.f32   [128][h][w]   the packed latent (the input)
  text.f32     [T][CTX]      the text conditioning (seeded)
  img_embed    [N][D]        x_embedder(tokens)
  txt_embed    [T][D]        context_embedder(text)
  temb         [D]           the timestep (and guidance) embedding after its linears
  dbl0_img, dbl0_txt         after double block 0
  dbl0_attn, dbl0_ff         double block 0's attention and feed-forward outputs (the image stream)
  sgl0         [S][D]        after single block 0 (the joint [text; image] stream, S = T + N)
  norm_out     [N][D]        the output's AdaLN (the projection's input)
  dblN_img, dblN_txt, sglN   after the last double and single block run (written for klein9b; the dev check runs one block of each)
  out          [128][h][w]   the output
Variants: dev (the dev checkpoint: FP8 E4M3 MLP and single linears with a per-tensor scale, 48 heads, a guidance embedding, a 15360-wide
text conditioning) and klein9b (FLUX.2 klein 9B: NVFP4 block linears, BF16 elsewhere, 32 heads, no guidance, a 12288-wide text).
Quantised weights are dequantised to float32: FP8 as fp8 * weight_scale, NVFP4 by flux2_nvfp4_decode.dequantize (the checkpoint's high-first
codes and blocked scales; diffusers' dequantize_nvfp4 reads both wrongly). Only the tensors of
the blocks run are read. --bf16-linear-inputs rounds the input of each linear stored as BF16 to BF16 (the engine's BF16 products take
BF16 activations); the quantised layers keep float32 inputs, as the engine's FP8 and NVFP4 products do.
Usage: flux2_bfl_transformer_oracle.py OUT [--variant dev|klein9b] [--double N] [--single N] [--h 8] [--w 8] [--t 0.7]
                                       [--guidance 4.0] [--seed 0] [--weights FILE] [--bf16-linear-inputs] [--float64]
"""
import argparse
import os
import sys

from concurrent.futures import ThreadPoolExecutor

if "--stream" in sys.argv:  # (its linears run on their own threads, one BLAS thread each: far faster than OpenBLAS's inside torch's)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flux2_nvfp4_decode import dequantize as dequantize_nvfp4  # noqa: E402
from flux2_attn_roundings import ATTN  # noqa: E402  (the engine's flash kernel's attention roundings, --attn)

TXT_T = 26  # the text tokens of the check (seeded)
VARIANTS = {
    "dev": {"weights": "/comfyui/diffusion_models/flux2_dev_fp8mixed.safetensors", "heads": 48, "ctx": 15360,
            "guidance": True, "double": 1, "single": 1},
    "klein9b": {"weights": "/models/FLUX.2-klein-9b/flux-2-klein-9b.safetensors", "heads": 32, "ctx": 12288,
                "guidance": False, "double": 8, "single": 24},  # BF16 (the default: the native checkpoint)
    "klein9b-nvfp4": {"weights": "/models/FLUX.2-klein-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors", "heads": 32, "ctx": 12288,
                      "guidance": False, "double": 8, "single": 24},
    # BF16, in diffusers' own tensor names (no conversion): --stream only
    "klein4b": {"weights": "/models/flux2-klein-4b/transformer.safetensors", "heads": 24, "ctx": 7680,
                "guidance": False, "double": 5, "single": 20, "diffusers": True},
}


def write(out, name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name))


def needed_keys(double, single, guidance):
    keys = ["img_in.weight", "txt_in.weight", "time_in.in_layer.weight", "time_in.out_layer.weight",
            "double_stream_modulation_img.lin.weight", "double_stream_modulation_txt.lin.weight",
            "single_stream_modulation.lin.weight", "final_layer.adaLN_modulation.1.weight", "final_layer.linear.weight"]
    if guidance:
        keys += ["guidance_in.in_layer.weight", "guidance_in.out_layer.weight"]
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


def load_bfl(path, keys, dtype=torch.float32):
    """The named tensors as dtype, and the set of the keys stored quantised (FP8 or NVFP4)."""
    out, quantised = {}, set()
    with safe_open(path, framework="pt") as f:
        present = set(f.keys())
        for k in keys:
            if k not in present:
                raise SystemExit(f"{path}: no tensor {k}")
            t = f.get_tensor(k)
            base = k[: -len(".weight")] if k.endswith(".weight") else k
            if t.dtype == torch.float8_e4m3fn:
                t = t.to(torch.float32) * f.get_tensor(base + ".weight_scale").to(torch.float32)
                quantised.add(k)
            elif t.dtype == torch.uint8:  # NVFP4: packed E2M1 codes, E4M3 block scales, an F32 per-tensor scale
                t = dequantize_nvfp4(t, f.get_tensor(base + ".weight_scale"), f.get_tensor(base + ".weight_scale_2"))
                quantised.add(k)
            out[k] = t.to(dtype)
    return out, quantised


def merge_lora(bfl, path, dim, dtype):
    """Merge a LoRA into the BFL tensors in float32 (or float64): W += B A for each module, before the conversion to diffusers' layout.
    A diffusers q, k, v (or add_ q, k, v) module is the rows [k D, (k + 1) D) of the fused qkv tensor; to_out.0 and to_add_out are the
    img and txt attention projections; a BFL module is its own tensor. Returns (merged, skipped): a module whose tensor is not among bfl
    (a block the run does not take) is skipped and counted."""
    merged, skipped = 0, 0
    with safe_open(path, framework="pt") as f:
        names = set(f.keys())
        modules = sorted(k[: -len(".lora_A.weight")] for k in names
                         if k.endswith(".lora_A.weight") and k[: -len(".lora_A.weight")] + ".lora_B.weight" in names)
        for m in modules:
            A = f.get_tensor(m + ".lora_A.weight").to(dtype)
            B = f.get_tensor(m + ".lora_B.weight").to(dtype)
            delta = B @ A  # alpha is absent: the scale is 1
            if m.startswith("transformer.transformer_blocks."):
                parts = m[len("transformer.transformer_blocks."):].split(".attn.")
                n, tail = parts[0], parts[1]
                qkv = {"to_q": 0, "to_k": 1, "to_v": 2, "add_q_proj": 0, "add_k_proj": 1, "add_v_proj": 2}
                if tail in qkv:
                    w = f"double_blocks.{n}.{'img' if tail.startswith('to_') else 'txt'}_attn.qkv.weight"
                    rows = slice(qkv[tail] * dim, (qkv[tail] + 1) * dim)
                    target = (bfl[w], rows) if w in bfl else None
                else:
                    w = f"double_blocks.{n}.{'img_attn.proj' if tail == 'to_out.0' else 'txt_attn.proj'}.weight"
                    target = (bfl[w], slice(None)) if w in bfl and tail in ("to_out.0", "to_add_out") else None
            else:
                base = m[len("diffusion_model."):] if m.startswith("diffusion_model.") else m
                w = base + ".weight"
                target = (bfl[w], slice(None)) if w in bfl else None
            if target is None:
                skipped += 1
                continue
            target[0][target[1]] += delta
            merged += 1
    return merged, skipped


def bf16_modules(shapes, quantised):
    """The diffusers modules' weights (name.weight) stored BF16 in the checkpoint: the converter run on markers (one column, the first
    dimension as the BFL tensor's rows, 1 where the BFL tensor is quantised), so the BF16 layers are the ones it renames."""
    markers = {k: torch.full((shape[0], 1), 1.0 if k in quantised else 0.0) for k, shape in shapes.items()}
    conv = convert_flux2_transformer_checkpoint_to_diffusers(markers)
    return {k for k, v in conv.items() if k.endswith(".weight") and float(v[0, 0]) < 0.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="dev")
    ap.add_argument("--double", type=int, default=None, help="double-stream blocks run (default: the variant's full model)")
    ap.add_argument("--single", type=int, default=None, help="single-stream blocks run (default: the variant's full model)")
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--t", type=float, default=0.7, help="the pipeline's timestep / 1000 (the transformer multiplies by 1000)")
    ap.add_argument("--guidance", type=float, default=4.0, help="the guidance (dev only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refs-h", type=int, default=0, help="an edit: the reference latent's packed height (0: none); its tokens follow "
                                                       "the noise's at the time coordinate 10, and out is the noise rows only")
    ap.add_argument("--refs-w", type=int, default=0, help="an edit: the reference latent's packed width")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--lora", default=None, help="a LoRA (ComfyUI or diffusers names) merged into the weights in float32 before the run")
    ap.add_argument("--bf16-linear-inputs", action="store_true")
    ap.add_argument("--text", default=None, help="the text conditioning: a float32 [T][ctx] raw file (default: seeded random text)")
    ap.add_argument("--float64", action="store_true",
                    help="the whole check in float64: the conditioning floor (the same weights and inputs, twice the precision)")
    ap.add_argument("--stream", action="store_true",
                    help="float32 with the weights left as the file's BF16 (mapped): each linear expands its weight for its own product, "
                         "so a full klein 9B needs the file's page cache and a few GB instead of 36 GB")
    ap.add_argument("--native-bf16", action="store_true",
                    help="the whole model in BF16 as diffusers' pipeline runs it (the weights, every activation, the timestep cast to "
                         "BF16 by the model): the native precision, to measure against the float64 reference")
    ap.add_argument("--attn", choices=["none", "qkv", "qkvp", "qkvpt"], default="none",
                    help="the attention with the engine's flash kernel's BF16 roundings (flux2_edit_oracle.py's ATTN): none is the "
                         "float32 attention, qkv rounds the query, key and value, qkvp also the probabilities, qkvpt the probabilities "
                         "in the kernel's 64-key tiles")
    a = ap.parse_args()
    ATTN["mode"] = a.attn
    v = VARIANTS[a.variant]
    dtype = torch.float64 if a.float64 else (torch.bfloat16 if a.native_bf16 else torch.float32)
    double = a.double if a.double is not None else v["double"]
    single = a.single if a.single is not None else v["single"]
    weights = a.weights or v["weights"]
    dim = v["heads"] * 128
    os.makedirs(a.out, exist_ok=True)

    # the config: 128 channels in and out, 128-wide heads, mlp ratio 3, 4-axis RoPE with theta 2000, eps 1e-6
    config = dict(patch_size=1, in_channels=128, out_channels=None, num_layers=double, num_single_layers=single,
                  attention_head_dim=128, num_attention_heads=v["heads"], joint_attention_dim=v["ctx"],
                  timestep_guidance_channels=256, mlp_ratio=3.0, axes_dims_rope=(32, 32, 32, 32), rope_theta=2000, eps=1e-6,
                  guidance_embeds=v["guidance"])
    # built on the meta device: the weights are assigned from the converted state dict, so the model is not allocated twice
    with torch.device("meta"):
        model = Flux2Transformer2DModel(**config)
    model.eval()

    if v.get("diffusers"):
        if not a.stream or a.bf16_linear_inputs or (double, single) != (v["double"], v["single"]):
            raise SystemExit(f"{a.variant}: the whole model in float32, with --stream")
        with safe_open(weights, framework="pt") as f:
            keys = sorted(f.keys())
    else:
        keys = needed_keys(double, single, v["guidance"])
    bfl, quantised = load_bfl(weights, keys, torch.bfloat16 if a.stream else dtype)
    if a.lora:
        merged, skipped = merge_lora(bfl, a.lora, dim, dtype)
        print(f"lora {a.lora}: {merged} modules merged, {skipped} for blocks the run does not take", flush=True)
    shapes = {k: tuple(bfl[k].shape) for k in keys}
    diffusers_sd = bfl if v.get("diffusers") else convert_flux2_transformer_checkpoint_to_diffusers(bfl)
    del bfl
    missing, unexpected = model.load_state_dict(diffusers_sd, strict=False, assign=True)
    if missing or unexpected:
        raise SystemExit(f"weights do not match the transformer: missing {missing[:5]} unexpected {unexpected[:5]}")
    del diffusers_sd
    if any(p.is_meta for p in model.parameters()):
        raise SystemExit("some parameters were not loaded")

    if a.stream:
        if quantised or a.float64 or a.native_bf16 or a.lora:
            raise SystemExit("--stream: an all-BF16 file, in float32, without a LoRA")
        cores = os.cpu_count() or 1
        workers = ThreadPoolExecutor(cores)
        linears = {id(p) for m in model.modules() if isinstance(m, torch.nn.Linear) for p in m.parameters()}
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                assert m.bias is None
                m.forward = lambda x, m=m: torch.cat(list(workers.map(  # (the output's columns in pieces, a thread each: the same values)
                    lambda w: torch.nn.functional.linear(x, w.float()), m.weight.chunk(cores))), -1)
        for p in model.parameters():  # the norms: small, in float32
            if id(p) not in linears:
                p.data = p.data.float()

    if a.bf16_linear_inputs:
        def round_input(module, inputs):
            return (inputs[0].to(torch.bfloat16).to(dtype),) + tuple(inputs[1:])

        stored_bf16 = bf16_modules(shapes, quantised)
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and f"{name}.weight" in stored_bf16:
                mod.register_forward_pre_hook(round_input)

    h, w = a.h, a.w
    N = h * w
    g = torch.Generator().manual_seed(a.seed)
    packed = torch.randn(1, 128, h, w, generator=g).to(dtype)
    tokens = packed.permute(0, 2, 3, 1).reshape(1, N, 128)  # token (i, j) = packed[:, i, j]
    if a.text:  # the text conditioning of a prompt (the text stage's stack, float32 [T][ctx] raw), as the sampler gets it
        text = torch.from_numpy(np.fromfile(a.text, dtype=np.float32)).reshape(1, -1, v["ctx"]).to(dtype)
    else:
        text = (torch.randn(1, TXT_T, v["ctx"], generator=g) * 0.1).to(dtype)
    T = text.shape[1]
    # the pipeline's position ids: image (0, i, j, 0), text (0, 0, 0, l)
    img_ids = torch.zeros(1, N, 4, dtype=dtype)
    ii, jj = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    img_ids[0, :, 1] = ii.reshape(-1).to(dtype)
    img_ids[0, :, 2] = jj.reshape(-1).to(dtype)
    txt_ids = torch.zeros(1, T, 4, dtype=dtype)
    txt_ids[0, :, 3] = torch.arange(T).to(dtype)
    # an edit: the reference latent's tokens after the noise's, at the time coordinate 10 (the pipeline's first reference image)
    R = a.refs_h * a.refs_w
    if R:
        refpacked = torch.randn(1, 128, a.refs_h, a.refs_w, generator=g).to(dtype)
        ref_tokens = refpacked.permute(0, 2, 3, 1).reshape(1, R, 128)
        ref_ids = torch.zeros(1, R, 4, dtype=dtype)
        ri, rj = torch.meshgrid(torch.arange(a.refs_h), torch.arange(a.refs_w), indexing="ij")
        ref_ids[0, :, 0] = 10.0
        ref_ids[0, :, 1] = ri.reshape(-1).to(dtype)
        ref_ids[0, :, 2] = rj.reshape(-1).to(dtype)
        hidden, ids = torch.cat([tokens, ref_tokens], dim=1), torch.cat([img_ids, ref_ids], dim=1)
    else:
        hidden, ids = tokens, img_ids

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
    if a.variant.startswith("klein"):
        model.transformer_blocks[-1].register_forward_hook(keep("dblN"))
        model.single_transformer_blocks[-1].register_forward_hook(keep("sglN"))

    with torch.no_grad():
        out = model(
            hidden_states=hidden,
            encoder_hidden_states=text,
            timestep=torch.tensor([a.t], dtype=dtype),
            img_ids=ids,
            txt_ids=txt_ids,
            guidance=torch.tensor([a.guidance], dtype=dtype) if v["guidance"] else None,
            return_dict=False,
        )[0]
    write(a.out, "packed.f32", packed[0].float().numpy())
    write(a.out, "text.f32", text[0].float().numpy())
    write(a.out, "img_embed", taps["img_embed"][0].float().numpy())
    write(a.out, "txt_embed", taps["txt_embed"][0].float().numpy())
    write(a.out, "temb", taps["temb"][0].float().numpy())
    write(a.out, "dbl0_img", taps["dbl0_img"][0].float().numpy())
    write(a.out, "dbl0_txt", taps["dbl0_txt"][0].float().numpy())
    write(a.out, "dbl0_attn", taps["dbl0_attn_txt"][0].float().numpy())
    write(a.out, "dbl0_ff", taps["dbl0_ff"][0].float().numpy())
    write(a.out, "sgl0", taps["sgl0"][0].float().numpy())
    write(a.out, "norm_out", taps["norm_out"][0, :N].float().numpy())  # the noise rows (the projection's input, as the engine's tap)
    if a.variant.startswith("klein"):
        write(a.out, "dblN_img", taps["dblN_img"][0].float().numpy())
        write(a.out, "dblN_txt", taps["dblN_txt"][0].float().numpy())
        write(a.out, "sglN", taps["sglN"][0].float().numpy())
    if R:
        write(a.out, "refpacked.f32", refpacked[0].float().numpy())
    write(a.out, "out", out[0, :N].reshape(h, w, 128).permute(2, 0, 1).float().numpy())  # the noise rows (the velocity)
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"h {h}\nw {w}\nN {N}\nT {T}\nt {a.t}\n" + (f"refs_h {a.refs_h}\nrefs_w {a.refs_w}\n" if R else ""))
        if v["guidance"]:
            f.write(f"guidance {a.guidance}\n")
        f.write(f"seed {a.seed}\ndouble {double}\nsingle {single}\nbf16_linear_inputs {int(a.bf16_linear_inputs)}\n")
        f.write(f"variant {a.variant}\nweights {weights}\ndim {dim}\nprecision {'float64' if a.float64 else ('bfloat16' if a.native_bf16 else 'float32')}\n")
    print(f"{a.variant}: tokens {N} image + {T} text, {double} double and {single} single blocks, out {tuple(out.shape)}, "
          f"written to {a.out}")


if __name__ == "__main__":
    main()
