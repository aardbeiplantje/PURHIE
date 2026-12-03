#!/usr/bin/env python3
"""FLUX.2 klein 9B NVFP4's linear layers for the engine's stage check (tests/flux2_nvfp4_verify.cpp): for each named layer of the
NVFP4 checkpoint, the reference output of its dequantisation (flux2_nvfp4_decode.dequantize: the high-first codes and the blocked scales,
as the file stores them) and y = x W^T in float64 for T seeded random inputs. Writes OUT/NAME/x.f32 ([T][in] float32), OUT/NAME/y.f32
([T][out] float32) and OUT/NAME/meta.txt.

Usage: flux2_nvfp4_linear_oracle.py OUT [--file FILE] [--tokens 8] [--seed 0] NAME...
"""
import argparse
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flux2_nvfp4_decode import dequantize as dequantize_nvfp4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--file", default="/models/FLUX.2-klein-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    with safe_open(a.file, framework="pt") as f:
        for name in a.names:
            packed = f.get_tensor(name + ".weight")  # uint8 [out, in / 2]
            scale = f.get_tensor(name + ".weight_scale")  # float8_e4m3fn [out, in / 16]
            scale2 = f.get_tensor(name + ".weight_scale_2")  # float32 scalar
            W = dequantize_nvfp4(packed, scale, scale2).to(torch.float64)  # [out, in]
            out_f, in_f = W.shape
            g = torch.Generator().manual_seed(a.seed)
            x = torch.randn(a.tokens, in_f, generator=g, dtype=torch.float32)
            y = (x.to(torch.float64) @ W.T).to(torch.float32)
            d = os.path.join(a.out, name)
            os.makedirs(d, exist_ok=True)
            x.numpy().astype(np.float32).tofile(os.path.join(d, "x.f32"))
            y.numpy().astype(np.float32).tofile(os.path.join(d, "y.f32"))
            with open(os.path.join(d, "meta.txt"), "w") as fh:
                fh.write(f"tokens {a.tokens}\nin {in_f}\nout {out_f}\nscale2 {float(scale2):.9g}\nseed {a.seed}\n")
            print(f"{name}: in {in_f} out {out_f}, scale2 {float(scale2):.6g}, |W| rms {float(W.pow(2).mean().sqrt()):.4g}, "
                  f"y rms {float(y.pow(2).mean().sqrt()):.4g} -> {d}")


if __name__ == "__main__":
    main()
