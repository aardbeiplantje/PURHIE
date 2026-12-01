"""Stage 3 of the Alpamayo 2 Super port, the backbone's first layer: a reference (fp32, on the GPU) from transformers' Qwen3-VL text model
with one decoder layer (layer 0 of nvidia/Alpamayo2-Super's vlm.model.language_model, read from layer0.safetensors) and the final norm
(from shard 14), on a seeded random input of T tokens. The tokens are text, and one image block of 16 tokens (a grid of 8 x 8 patches,
merged 2 x 2 to 4 x 4) between them, so the M-RoPE positions are the image's grid (transformers' get_rope_index is the reference for them).

Writes raw FP32: x [T][5120], y [T][5120] (the output after the final norm), k and v [T][8][128] (layer 0's keys after the RoPE and
the norm, and its values), positions [3][T] (int32), and meta.txt. usage: lm_layer_ref.py OUTDIR
TOKENS (default 24) with the image block; TOKENS=0 for a text-only sequence of 24 tokens."""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLTextModel

DIR = os.environ.get("ALP_DIR", "/data/alpamayo2-super")
SEED = int(os.environ.get("SEED", "4"))
T = int(os.environ.get("TOKENS", "24"))
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

full = json.load(open(f"{DIR}/config.json"))
tc = full["vlm_config"]["text_config"]
keys = ["hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps", "rope_theta",
        "rope_scaling", "attention_bias", "hidden_act", "vocab_size", "max_position_embeddings"]
cfg = Qwen3VLTextConfig(**{k: tc[k] for k in keys}, num_hidden_layers=1)
model = Qwen3VLTextModel(cfg).to("cuda", torch.float32).eval()

sd = {}
with safe_open(f"{DIR}/layer0.safetensors", "pt", device="cpu") as sf:
    for k in sf.keys():
        sd[k[len("vlm.model.language_model."):]] = sf.get_tensor(k).to("cuda", torch.float32)
with safe_open(f"{DIR}/model-00014-of-00015.safetensors", "pt", device="cpu") as sf:
    sd["norm.weight"] = sf.get_tensor("vlm.model.language_model.norm.weight").to("cuda", torch.float32)
miss, unexp = model.load_state_dict(sd, strict=False)
assert not unexp and all(m.endswith("embed_tokens.weight") for m in miss), (miss, unexp)
print("layer 0 and the final norm loaded:", len(sd), "tensors", flush=True)

# the M-RoPE positions: transformers' get_rope_index on the sequence's modality types (text 0, image 1) and the image grid
if T == 0:
    T = 24
    types = [0] * T
    grids = []
else:
    types = [0] * 4 + [1] * 16 + [0] * (T - 20)
    grids = [[1, 8, 8]]
ids = torch.zeros(1, T, dtype=torch.long)
fake = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
fake.get_vision_position_ids = lambda *a, **k: Qwen3VLModel.get_vision_position_ids(fake, *a, **k)
pos, _ = Qwen3VLModel.get_rope_index(fake, ids, mm_token_type_ids=torch.tensor([types], dtype=torch.int64),
                                     image_grid_thw=torch.tensor(grids, dtype=torch.long) if grids else None)
pos = pos.to("cuda")

g = torch.Generator(device="cuda").manual_seed(SEED)
x = torch.randn(1, T, tc["hidden_size"], generator=g, device="cuda", dtype=torch.float32) * 0.5
with torch.no_grad():
    res = model(inputs_embeds=x, position_ids=pos, use_cache=True)
y = res.last_hidden_state
cache = res.past_key_values
k = cache.layers[0].keys[0].transpose(0, 1)  # [T][8][128]
v = cache.layers[0].values[0].transpose(0, 1)
print("output", tuple(y.shape), "max |y|", y.abs().max().item(), "keys", tuple(k.shape), flush=True)

def raw(name, arr, dt=np.float32):
    np.ascontiguousarray(arr, dtype=dt).tofile(os.path.join(out, name + ".f32" if dt is np.float32 else name + ".i32"))
raw("x", x[0].cpu().numpy())
raw("y", y[0].cpu().numpy())
raw("k", k.cpu().numpy())
raw("v", v.cpu().numpy())
raw("pos", pos[:, 0].cpu().numpy(), np.int32)
open(os.path.join(out, "meta.txt"), "w").write(f"T {T} D {tc['hidden_size']} GRIDS {len(grids)} TYPES {' '.join(map(str, types))} "
                                              f"GRID {' '.join(map(str, grids[0])) if grids else '0 0 0'}\n")
print("wrote", out, "image tokens:", sum(types))
