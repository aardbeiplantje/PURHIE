#!/usr/bin/env python3
"""FLUX.2 dev's text conditioning for the engine's stage check (tests/flux2_mistral_verify.cpp): the prompt's chat-formatted
token ids in BFL's format (the pipeline's system message, then the prompt as the user turn), padded on the right to 512 tokens
as the pipeline pads, and the Mistral-Small-3.1 text stack of diffusers' Flux2Pipeline: the hidden states after layers 10 and 20
(HF's hidden_states[10] and [20]: the output of those layers, before any norm) and after layer 30 through the final RMSNorm
(HF's hidden_states[30]: transformers 5.5.1 norms the last entry), stacked per token: [T][3][5120], the pipeline's order.

The weights are the 30 text layers of ComfyUI's mistral_3_small_flux2_bf16 (BF16), read one layer at a time and computed in
float32 on the CPU. The attention is causal and keeps only the real (non-pad) keys, the pipeline's attention mask; the pad rows
attend the real keys too (right padding: no row is fully masked). The tokenizer and the chat template are the public
Mistral-Small-3.1-24B-Instruct-2503 files in DIR (the tekken vocabulary is identical to the one embedded in the FLUX.2 file);
FLUX.2's own tokenizer folder is gated and was not read.

Writes OUT/ids.i32 (int32 [T]), OUT/stack.f32 (float32, [T][3][5120] row-major) and OUT/meta.txt (tokens, real, layers, hidden).
Usage: flux2_dev_text_oracle.py PROMPT OUT [--weights FILE] [--tokenizer DIR] [--bf16-linear-inputs] [--float64]
The reference used by tests/flux2_mistral_verify.cpp: --bf16-linear-inputs (OUT text-b) and the same with --float64 (OUT text-b64, the
noise floor the check's tolerance is measured from).
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.flux2.system_messages import SYSTEM_MESSAGE
from safetensors import safe_open
from transformers import AutoTokenizer

T_MAX = 512
LAYERS = 30  # the text layers in the file
TAPS = (10, 20, 30)
EPS = 1e-5
THETA = 1e9
HEADS, KV_HEADS, HEAD = 32, 8, 128
D = 5120


def rms(x, w):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def rotate_half(t):
    return torch.cat([-t[..., HEAD // 2:], t[..., : HEAD // 2]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("out")
    ap.add_argument("--weights", default="/comfyui/text_encoders/mistral_3_small_flux2_bf16.safetensors")
    ap.add_argument("--tokenizer", default="/data/mistral-small-3.1-tokenizer")
    ap.add_argument("--bf16-linear-inputs", action="store_true",
                    help="round each linear layer's input to BF16 (the engine's tensor-core products take BF16 activations)")
    ap.add_argument("--float64", action="store_true",
                    help="compute in float64 instead of float32 (the noise floor of the float32 reference: same roundings, other sums)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    DT = torch.float64 if a.float64 else torch.float32

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
        {"role": "user", "content": [{"type": "text", "text": a.prompt}]},
    ]
    enc = tok.apply_chat_template(messages, add_generation_prompt=False, tokenize=True, return_dict=True,
                                  return_tensors="pt", padding="max_length", truncation=True, max_length=T_MAX)
    ids = enc["input_ids"][0]
    am = enc["attention_mask"][0]
    n = int(am.sum())
    if not (bool((am[:n] == 1).all()) and bool((am[n:] == 0).all())):
        raise SystemExit("the padding is not on the right: the engine's stage assumes the real tokens are a prefix")
    T = int(ids.shape[0])

    def lin_in(t):
        return t.to(torch.bfloat16).to(DT) if a.bf16_linear_inputs else t

    causal = torch.ones(T, T, dtype=torch.bool).tril()
    keep = causal & am.bool()[None, :]
    bias = torch.zeros(T, T, dtype=DT).masked_fill(~keep, float("-inf"))[None, None]

    inv = THETA ** (-torch.arange(0, HEAD, 2, dtype=torch.float64) / HEAD)
    fr = torch.outer(torch.arange(T, dtype=torch.float64), inv)
    emb = torch.cat([fr, fr], -1)
    cos = emb.cos().to(DT)[None, None]
    sin = emb.sin().to(DT)[None, None]

    taps = {}
    with safe_open(a.weights, framework="pt") as f:
        table = f.get_tensor("model.embed_tokens.weight")  # BF16 [131072, 5120]
        x = table[ids].to(DT)[None]
        del table
        for l in range(LAYERS):
            p = f"model.layers.{l}."

            def get(name):
                return f.get_tensor(p + name).to(DT)

            h = rms(x, get("input_layernorm.weight"))
            hi = lin_in(h)
            q = F.linear(hi, get("self_attn.q_proj.weight")).view(1, T, HEADS, HEAD).transpose(1, 2)
            k = F.linear(hi, get("self_attn.k_proj.weight")).view(1, T, KV_HEADS, HEAD).transpose(1, 2)
            v = F.linear(hi, get("self_attn.v_proj.weight")).view(1, T, KV_HEADS, HEAD).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            rep = HEADS // KV_HEADS
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            s = q @ k.transpose(-1, -2) / math.sqrt(HEAD) + bias
            o = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(1, T, HEADS * HEAD)
            x = x + F.linear(lin_in(o), get("self_attn.o_proj.weight"))
            h2 = rms(x, get("post_attention_layernorm.weight"))
            h2i = lin_in(h2)
            g = F.linear(h2i, get("mlp.gate_proj.weight"))
            u = F.linear(h2i, get("mlp.up_proj.weight"))
            m = F.silu(g) * u
            x = x + F.linear(lin_in(m), get("mlp.down_proj.weight"))
            if l + 1 in (10, 20):
                taps[l + 1] = x[0].clone()
            print(f"layer {l} done", flush=True)
        normed = rms(x, f.get_tensor("model.norm.weight").to(DT))
        taps[30] = normed[0].clone()

    stack = torch.stack([taps[k] for k in TAPS], dim=1).contiguous()  # [T][3][D]
    arr = stack.numpy().astype(np.float32)
    ids.numpy().astype(np.int32).tofile(os.path.join(a.out, "ids.i32"))
    arr.tofile(os.path.join(a.out, "stack.f32"))
    with open(os.path.join(a.out, "meta.txt"), "w") as fh:
        fh.write(f"tokens {T}\nreal {n}\nlayers {' '.join(map(str, TAPS))}\nhidden {D}\n")
        fh.write(f"bf16_linear_inputs {int(a.bf16_linear_inputs)}\n")
        fh.write(f"max_abs {float(np.abs(arr).max()):.6f}\nprompt {a.prompt}\n")
    print(f"{T} tokens ({n} real), stack {arr.shape}, max |x| {float(np.abs(arr).max()):.4f}, written to {a.out}")


if __name__ == "__main__":
    main()
