"""Stage 3 of the Alpamayo 2 Super port, the backbone's first layer: a reference (fp32, on the GPU) from transformers' Qwen3-VL text model
with one decoder layer (layer 0 of nvidia/Alpamayo2-Super's vlm.model.language_model, read from layer0.safetensors: the file with
its eleven tensors) and the final norm (from shard 14), on a seeded random input of T tokens at text positions 0..T-1 (causal).

Writes raw FP32: x [T][5120] (the layer's input), y [T][5120] (the output after the final norm), and meta.txt. usage: lm_layer_ref.py OUTDIR"""

import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

DIR = os.environ.get("ALP_DIR", "/data/alpamayo2-super")
SEED = int(os.environ.get("SEED", "4"))
T = int(os.environ.get("TOKENS", "24"))
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

tc = json.load(open(f"{DIR}/config.json"))["vlm_config"]["text_config"]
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

g = torch.Generator(device="cuda").manual_seed(SEED)
x = torch.randn(1, T, tc["hidden_size"], generator=g, device="cuda", dtype=torch.float32) * 0.5
pos = torch.arange(T, device="cuda").view(1, 1, T).expand(3, 1, T)
with torch.no_grad():
    y = model(inputs_embeds=x, position_ids=pos, use_cache=False).last_hidden_state
print("output", tuple(y.shape), "max |y|", y.abs().max().item(), flush=True)

def raw(name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name + ".f32"))
raw("x", x[0].cpu().numpy())
raw("y", y[0].cpu().numpy())
open(os.path.join(out, "meta.txt"), "w").write(f"T {T} D {tc['hidden_size']}\n")
print("wrote", out)
