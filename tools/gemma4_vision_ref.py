#!/usr/bin/env python3
# Reference dump for the Gemma 4 vision tower (transformers' Gemma4VisionModel and its embedder), on CPU in float32.
#
# Loads only the vision tensors from the official checkpoint (the safetensors shard that holds them; read-only), runs the
# image processor on one picture, and writes each stage as raw little-endian float32 with a header line per file in
# manifest.txt: name, rank and shape. The engine's vision code checks its stages against these files.
#
#   tools/gemma4_vision_ref.py CHECKPOINT_DIR IMAGE OUT_DIR
#
# Stages: pixel_values (after the processor: resized, rescaled to [0, 1], patchified, padded), pixel_position_ids,
# patch_embed (the patch embedder's output), layer_NN (the encoder's output after layer NN, for every layer), pooled
# (the pooler and the standardization, the tower's output), soft_tokens (the embedder: the tokens the language model reads).
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoImageProcessor
from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel
from PIL import Image


def write_f32(out_dir, manifest, name, tensor):
    t = tensor.detach().to(torch.float32).contiguous().cpu().numpy()
    t.astype("<f4").tofile(os.path.join(out_dir, name + ".f32"))
    manifest.append(f"{name} {t.ndim} {' '.join(str(d) for d in t.shape)}")


def load_vision_tensors(ckpt):
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    wanted = {k: v for k, v in index.items() if k.startswith("model.vision_tower.") or k.startswith("model.embed_vision.")}
    tensors = {}
    for shard in sorted(set(wanted.values())):
        with safe_open(os.path.join(ckpt, shard), framework="pt") as f:
            for k, shard_name in wanted.items():
                if shard_name == shard:
                    tensors[k] = f.get_tensor(k)
    return tensors


def main():
    ckpt, image_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    vcfg = Gemma4VisionConfig(**cfg["vision_config"])
    vcfg._attn_implementation = "eager"
    text_hidden = cfg["text_config"]["hidden_size"]

    tower = Gemma4VisionModel(vcfg).float().eval()
    embedder = Gemma4MultimodalEmbedder(vcfg, type("T", (), {"hidden_size": text_hidden})()).float().eval()
    raw = load_vision_tensors(ckpt)
    tower_sd, emb_sd = {}, {}
    for k, v in raw.items():
        if k.startswith("model.vision_tower."):
            tower_sd[k[len("model.vision_tower."):]] = v.float()
        elif k.startswith("model.embed_vision."):
            emb_sd[k[len("model.embed_vision."):]] = v.float()
    missing, unexpected = tower.load_state_dict(tower_sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"tower keys: missing {missing} unexpected {unexpected}")
    embedder.load_state_dict(emb_sd, strict=False)

    proc = AutoImageProcessor.from_pretrained(ckpt)
    image = Image.open(image_path).convert("RGB")
    inputs = proc(images=[image], return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    positions = inputs["image_position_ids"]

    manifest = []
    write_f32(out_dir, manifest, "pixel_values", pixel_values)
    write_f32(out_dir, manifest, "pixel_position_ids", positions.float())

    with torch.no_grad():
        padding = (positions == -1).all(dim=-1)
        embeds = tower.patch_embedder(pixel_values, positions, padding)
        write_f32(out_dir, manifest, "patch_embed", embeds)

        # the encoder, one layer at a time, as Gemma4VisionEncoder.forward does it
        from transformers.models.gemma4.modeling_gemma4 import create_bidirectional_mask
        enc = tower.encoder
        mask = create_bidirectional_mask(config=vcfg, inputs_embeds=embeds, attention_mask=~padding)
        pos_emb = enc.rotary_emb(embeds, positions)
        h = embeds
        for i, layer in enumerate(enc.layers):
            h = layer(h, attention_mask=mask, position_embeddings=pos_emb, position_ids=positions)
            write_f32(out_dir, manifest, f"layer_{i:02d}", h)

        pooled, pmask = tower.pooler(hidden_states=h, pixel_position_ids=positions, padding_positions=padding,
                                     output_length=pixel_values.shape[-2] // (vcfg.pooling_kernel_size ** 2))
        pooled = pooled[pmask]
        if vcfg.standardize:
            pooled = (pooled - tower.std_bias) * tower.std_scale
        write_f32(out_dir, manifest, "pooled", pooled)

        soft = embedder(pooled)
        write_f32(out_dir, manifest, "soft_tokens", soft)

    with open(os.path.join(out_dir, "manifest.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print(f"wrote {len(manifest)} stages to {out_dir}; soft tokens {tuple(soft.shape)}")


if __name__ == "__main__":
    main()
