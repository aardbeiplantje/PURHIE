"""Stage 1 of the Alpamayo 2 Super port: the action expert, as a reference (fp32, on the GPU).

Two implementations of one expert step, checked against each other:
  ref_step: transformers' Qwen3-VL text model with the expert's weights, the way alpamayo2_super.py runs it;
  man_step: the same layers written out by hand (RMSNorm, per-head QK norm, interleaved M-RoPE, GQA, SDPA with no causal mask,
            SwiGLU), the arithmetic the HIP port has to reproduce.
Then the 10 Euler steps of the flow-matching sampler (FlowMatching._euler) with ref_step, the outputs saved as the oracle.

The prefix KV cache is synthetic (seeded): the real one comes from the 32B backbone, which is not on this host. The expert's
arithmetic does not depend on where the cache came from.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import DynamicCache
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, apply_rotary_pos_emb

DIR = os.environ.get("ALP_DIR", "/data/alpamayo2-super")  # the shards and config.json of nvidia/Alpamayo2-Super
# the code, cloned when needed (PLAN.md, "Reference code"): github.com/aardbeiplantje/alpamayo2 at 5977692
REPO = os.environ.get("ALP_REPO", "/work/rocm-hip/alpamayo2/src/alpamayo2_super")
SEED = int(os.environ.get("SEED", "1"))
P = int(os.environ.get("PREFIX", "256"))  # the prefix (cache) length
DELTA = int(os.environ.get("DELTA", "0"))  # the prompt's M-RoPE delta (lm_layer_ref's positions: max + 1 - length; 0 for text only)
OFFSET = P  # the expert's first position: the cache length, plus the M-RoPE delta
NA = 64  # the waypoints: the expert's tokens
NSTEPS = 10
DEV = "cuda"
DT = torch.float32
NH, NKV, HD = 16, 8, 128

# the action input projection: the repo's module, which imports nothing but torch
spec = importlib.util.spec_from_file_location("action_in_proj", f"{REPO}/models/action_in_proj.py")
aip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aip)

llm = json.load(open(f"{DIR}/config.json"))["expert_config"]["llm_config"]
cfg = Qwen3VLTextConfig(**{k: llm[k] for k in [
    "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers",
    "rms_norm_eps", "rope_theta", "rope_scaling", "max_position_embeddings", "attention_bias", "hidden_act", "vocab_size"]})

W = {}
for f in ["model-00014-of-00015.safetensors", "model-00015-of-00015.safetensors"]:
    with safe_open(f"{DIR}/{f}", "pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("expert."):
                W[k] = sf.get_tensor(k)
print("expert tensors read:", len(W), flush=True)
assert len(W) == 717, len(W)

text = Qwen3VLTextModel(cfg).to(DEV, DT).eval()
sd = {k[len("expert.expert."):]: v.to(DEV, DT) for k, v in W.items() if k.startswith("expert.expert.")}
miss, unexp = text.load_state_dict(sd, strict=False)
assert not unexp, unexp
print("text model missing (expected: embed_tokens only):", miss, flush=True)

inp = aip.PerWaypointActionInProjV2(in_dims=[NA, 2], out_dim=1536, num_enc_layers=2, hidden_size=512, max_freq=100.0,
                                    num_fourier_feats=20).to(DEV, DT).eval()
miss, unexp = inp.load_state_dict({k[len("expert.action_in_proj."):]: v.to(DEV, DT) for k, v in W.items()
                                   if k.startswith("expert.action_in_proj.")}, strict=False)
assert not unexp and all(m.endswith("freqs") for m in miss), (miss, unexp)

out = torch.nn.Linear(1536, 2).to(DEV, DT).eval()
out.weight.data = W["expert.action_out_proj.weight"].to(DEV, DT)
out.bias.data = W["expert.action_out_proj.bias"].to(DEV, DT)

g = torch.Generator().manual_seed(SEED)
Kp = [(torch.randn(1, NKV, P, HD, generator=g) * 0.5).to(DEV, DT) for _ in range(cfg.num_hidden_layers)]
Vp = [(torch.randn(1, NKV, P, HD, generator=g) * 0.5).to(DEV, DT) for _ in range(cfg.num_hidden_layers)]


def pos_ids():
    return (torch.arange(NA, device=DEV) + OFFSET + DELTA).view(1, 1, NA).expand(3, 1, NA)


def ref_step(x, t):
    """transformers' text model with the synthetic cache and the expert's non-causal mask (all zeros: attend to everything)."""
    emb = inp(x, t)
    mask = torch.zeros(1, 1, NA, P + NA, device=DEV, dtype=DT)
    cache = DynamicCache()
    for l in range(cfg.num_hidden_layers):
        cache.update(Kp[l], Vp[l], l)
    h = text(inputs_embeds=emb, position_ids=pos_ids(), past_key_values=cache, attention_mask=mask, use_cache=True,
             is_causal=False).last_hidden_state
    return out(h)


def rms(x, w, eps=1e-6):
    """Qwen3RMSNorm: the fp32 normalization, cast back to the input's dtype, then the weight."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * y.to(x.dtype)


def man_step(x, t):
    emb = inp(x, t)
    cos, sin = text.rotary_emb(emb, pos_ids())  # (1, NA, HD): the interleaved M-RoPE, from transformers' rotary module
    h = emb
    mask = torch.zeros(1, 1, NA, P + NA, device=DEV, dtype=DT)
    for l in range(cfg.num_hidden_layers):
        L = text.layers[l]
        A = L.self_attn
        a = rms(h, L.input_layernorm.weight)
        q = rms(A.q_proj(a).view(1, NA, NH, HD), A.q_norm.weight).transpose(1, 2)
        k = rms(A.k_proj(a).view(1, NA, NKV, HD), A.k_norm.weight).transpose(1, 2)
        v = A.v_proj(a).view(1, NA, NKV, HD).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        K = torch.cat([Kp[l], k], dim=2).repeat_interleave(NH // NKV, dim=1)  # GQA: kv head j serves q heads 2j, 2j+1
        V = torch.cat([Vp[l], v], dim=2).repeat_interleave(NH // NKV, dim=1)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, is_causal=False)
        h = h + A.o_proj(o.transpose(1, 2).reshape(1, NA, NH * HD))
        m = rms(h, L.post_attention_layernorm.weight)
        h = h + L.mlp.down_proj(F.silu(L.mlp.gate_proj(m)) * L.mlp.up_proj(m))
    return out(rms(h, text.norm.weight))


if __name__ == "__main__":
    torch.manual_seed(SEED)
    with torch.no_grad():
        x = torch.randn(1, NA, 2, generator=torch.Generator(device=DEV).manual_seed(SEED), device=DEV, dtype=DT)
        t0 = torch.zeros(1, 1, 1, device=DEV, dtype=DT)
        a = ref_step(x, t0)
        b = man_step(x, t0)
        err = (a - b).abs().max().item()
        print(f"step 0, transformers vs hand-written: max abs diff {err:.3e}, max |out| {a.abs().max().item():.3e}", flush=True)
        assert err < 1e-3, err

        # the Euler loop of FlowMatching._euler: x ~ N(0, 1) (B, 64, 2), 10 steps over linspace(0, 1, 11)
        x0 = x.clone()
        ts = torch.linspace(0.0, 1.0, NSTEPS + 1, device=DEV)
        vs, emb0 = [], inp(x0, torch.zeros(1, 1, 1, device=DEV, dtype=DT)).clone()
        for i in range(NSTEPS):
            dt = ts[i + 1] - ts[i]
            t = ts[i].view(1, 1, 1)
            v = ref_step(x, t)
            vs.append(v.clone().cpu().numpy())
            x = x + dt * v
        os.makedirs(f"{DIR}/ref", exist_ok=True)
        np.savez(f"{DIR}/ref/expert_stage1_seed{SEED}_p{P}_d{DELTA}.npz", x0=x0.cpu().numpy(), x_final=x.cpu().numpy(),
                 v=np.stack(vs), t=ts.cpu().numpy(), emb0=emb0.cpu().numpy(),
                 Kp=np.stack([k.cpu().numpy() for k in Kp]), Vp=np.stack([v_.cpu().numpy() for v_ in Vp]), delta=DELTA)
        print("x_final: min", x.min().item(), "max", x.max().item(), "std", x.std().item(), flush=True)
        print("saved", f"{DIR}/ref/expert_stage1_seed{SEED}_p{P}_d{DELTA}.npz", flush=True)
