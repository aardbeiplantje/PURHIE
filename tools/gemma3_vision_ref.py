#!/usr/bin/env python3
# Reference dump for the Gemma 3 vision tower (SigLIP, transformers' SiglipVisionModel) and its projector
# (Gemma3MultiModalProjector), on CPU in float32: TranslateGemma, Gemma 3 27B.
#
# Loads only the vision tensors from the checkpoint (read-only), runs the image processor on one picture, and writes each
# stage as raw little-endian float32 with a line per file in manifest.txt (name, rank, shape). The engine's tower
# (src/gemma3_vision.cpp, tests/gemma3_vision_verify.cpp) checks its stages against these files.
#
#   tools/gemma3_vision_ref.py CHECKPOINT_DIR IMAGE OUT_DIR
#
# Stages: pixel_values [3][896][896] (resized, rescaled, normalized), patch_embed (the patch convolution and the position
# embedding) [4096][1152], layer_NN after each encoder layer, post_ln (the tower's output), soft_tokens (the projector:
# 4 x 4 average pooling, the RMS norm, the projection) [256][text width].
import json
import os
import sys

import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoImageProcessor
from transformers.models.gemma3.configuration_gemma3 import Gemma3Config
from transformers.models.gemma3.modeling_gemma3 import Gemma3MultiModalProjector
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
from transformers.models.siglip.modeling_siglip import SiglipVisionModel


def write_f32(out_dir, manifest, name, tensor):
    t = tensor.detach().to(torch.float32).contiguous().cpu().numpy()
    t.astype("<f4").tofile(os.path.join(out_dir, name + ".f32"))
    manifest.append(f"{name} {t.ndim} {' '.join(str(d) for d in t.shape)}")


def load_vision_tensors(ckpt):
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    strip = lambda k: k[len("model."):] if k.startswith("model.") else k
    wanted = {k: v for k, v in index.items() if strip(k).startswith(("vision_tower.", "multi_modal_projector."))}
    tensors = {}
    for shard in sorted(set(wanted.values())):
        with safe_open(os.path.join(ckpt, shard), framework="pt") as f:
            for k, s in wanted.items():
                if s == shard:
                    tensors[strip(k)] = f.get_tensor(k).float()
    return tensors


def main():
    ckpt, image_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    cfg = Gemma3Config(**json.load(open(os.path.join(ckpt, "config.json"))))
    vcfg = cfg.vision_config
    vcfg._attn_implementation = "eager"
    tower = SiglipVisionModel(vcfg).float().eval()
    proj = Gemma3MultiModalProjector(cfg).float().eval()
    raw = load_vision_tensors(ckpt)
    tsd = {k[len("vision_tower."):]: v for k, v in raw.items() if k.startswith("vision_tower.")}
    psd = {k[len("multi_modal_projector."):]: v for k, v in raw.items() if k.startswith("multi_modal_projector.")}
    missing, unexpected = tower.load_state_dict(tsd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"tower keys: missing {missing} unexpected {unexpected}")
    missing, unexpected = proj.load_state_dict(psd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"projector keys: missing {missing} unexpected {unexpected}")

    proc = AutoImageProcessor.from_pretrained(ckpt)
    image = Image.open(image_path).convert("RGB")
    pv = proc(images=[image], return_tensors="pt")["pixel_values"]
    manifest = []
    write_f32(out_dir, manifest, "pixel_values", pv[0])
    with torch.no_grad():
        vm = tower.vision_model
        h = vm.embeddings(pv)
        write_f32(out_dir, manifest, "patch_embed", h[0])
        for i, layer in enumerate(vm.encoder.layers):
            out = layer(h, attention_mask=None)
            h = out[0] if isinstance(out, tuple) else out
            write_f32(out_dir, manifest, f"layer_{i:02d}", h[0])
        h = vm.post_layernorm(h)
        write_f32(out_dir, manifest, "post_ln", h[0])
        soft = proj(h)
        write_f32(out_dir, manifest, "soft_tokens", soft[0])
    with open(os.path.join(out_dir, "manifest.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print(f"wrote {len(manifest)} stages to {out_dir}; soft tokens {tuple(soft.shape)}")


if __name__ == "__main__":
    main()
