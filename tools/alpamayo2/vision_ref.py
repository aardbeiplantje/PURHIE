"""Stage 3 of the Alpamayo 2 Super port, the vision tower: a reference (fp32, on the GPU) from transformers' Qwen3-VL vision model with the
checkpoint's vlm.model.visual.* tensors (shard 1), on a seeded synthetic picture of grid 16 x 16 patches (256 x 256 pixels).

Writes raw FP32 files for the engine's check: pixels [N][1536] (the processor's rows: 3 channels x 2 frames x 16 x 16, in the order
the vision model takes them), grid, merged [N/4][5120] (the merger's output: the backbone's image tokens), and the three deepstack
features [3][N/4][5120] (after blocks 8, 16 and 24). usage: vision_ref.py OUTDIR  (needs the shard in ALP_DIR)"""

import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

DIR = os.environ.get("ALP_DIR", "/data/alpamayo2-super")
SEED = int(os.environ.get("SEED", "3"))
GH = GW = int(os.environ.get("GRID", "16"))  # the picture's patches per side (even: the 2 x 2 merge)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

vc = json.load(open(f"{DIR}/config.json"))["vlm_config"]["vision_config"]
cfg = Qwen3VLVisionConfig(
    depth=vc["depth"], hidden_size=vc["hidden_size"], hidden_act=vc["hidden_act"], intermediate_size=vc["intermediate_size"],
    num_heads=vc["num_heads"], in_channels=vc["in_channels"], patch_size=vc["patch_size"],
    spatial_merge_size=vc["spatial_merge_size"], temporal_patch_size=vc["temporal_patch_size"],
    out_hidden_size=vc["out_hidden_size"], num_position_embeddings=vc["num_position_embeddings"],
    deepstack_visual_indexes=vc["deepstack_visual_indexes"])
model = Qwen3VLVisionModel(cfg).to("cuda", torch.float32).eval()

sd = {}
with safe_open(f"{DIR}/vision-only.safetensors", "pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith("vlm.model.visual."):
            sd[k[len("vlm.model.visual."):]] = sf.get_tensor(k).to("cuda", torch.float32)
miss, unexp = model.load_state_dict(sd, strict=False)
assert not unexp and not miss, (miss[:5], unexp[:5])
print("vision tensors loaded:", len(sd), flush=True)

g = torch.Generator(device="cuda").manual_seed(SEED)
n = GH * GW
pixels = torch.randn(n, 3 * 2 * 16 * 16, generator=g, device="cuda", dtype=torch.float32)
grid = torch.tensor([[1, GH, GW]], device="cuda", dtype=torch.long)
with torch.no_grad():
    res = model(pixels, grid)
merged = res.pooler_output.float().cpu().numpy()
ds = np.stack([x.float().cpu().numpy() for x in res.deepstack_features])
print("merged", merged.shape, "deepstack", ds.shape, "max |merged|", np.abs(merged).max(), flush=True)

def raw(name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name + ".f32"))
raw("pixels", pixels.cpu().numpy())
raw("merged", merged)
raw("deepstack", ds)
open(os.path.join(out, "meta.txt"), "w").write(f"N {n} M {merged.shape[0]} GH {GH} GW {GW} D {merged.shape[1]}\n")
print("wrote", out)
