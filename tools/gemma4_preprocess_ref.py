#!/usr/bin/env python3
# The Gemma 4 image processor's input and output for one picture, for the C++ preprocessing check (src/gemma4_preprocess.cpp,
# tests/gemma4_preprocess_verify.cpp). Writes into OUT_DIR:
#   input.u8                the picture as the processor reads it: uint8, [channels][height][width], raw
#   input.txt               "channels height width" on one line
#   pixel_values.f32        the processor's pixel_values [max_patches][768] (after resize, rescale and patchify), raw float32
#   image_position_ids.f32  its positions [max_patches][2] (float32, -1 for padding), raw
#
#   tools/gemma4_preprocess_ref.py CHECKPOINT_DIR IMAGE OUT_DIR
import os
import sys

import numpy as np
from PIL import Image
from transformers import AutoImageProcessor


def main():
    ckpt, image_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()  # [C][H][W]
    arr.tofile(os.path.join(out_dir, "input.u8"))
    c, h, w = arr.shape
    with open(os.path.join(out_dir, "input.txt"), "w") as f:
        f.write(f"{c} {h} {w}\n")

    proc = AutoImageProcessor.from_pretrained(ckpt)
    out = proc(images=[img], return_tensors="pt")
    pv = out["pixel_values"][0].numpy().astype("<f4")
    pos = out["image_position_ids"][0].numpy().astype("<f4")
    pv.tofile(os.path.join(out_dir, "pixel_values.f32"))
    pos.tofile(os.path.join(out_dir, "image_position_ids.f32"))
    print(f"input {c}x{h}x{w}; pixel_values {pv.shape}; soft tokens {int(out['num_soft_tokens_per_image'][0])}")


if __name__ == "__main__":
    main()
