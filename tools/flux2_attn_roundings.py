"""The engine's attention roundings for the FLUX.2 oracles (flux2_edit_oracle.py, flux2_bfl_transformer_oracle.py).

Importing this module replaces torch.nn.functional.scaled_dot_product_attention with a wrapper that follows ATTN["mode"]:
  none   the float32 attention (the wrapper hands the call to the original)
  qkv    the query, key and value rounded to BF16 (the engine's flash kernel takes BF16 inputs)
  qkvp   also the probabilities, rounded to BF16 after their float sum over all keys (the kernel sums the unrounded values)
  qkvpt  the probabilities in the kernel's 64-key tiles, each rounded with its tile's running maximum
The oracle's default is "none"; the variants are for diagnosis (where the engine's BF16 attention differs from the float32 one).
"""
import math

import torch

ATTN = {"mode": "none"}
_SDPA = torch.nn.functional.scaled_dot_product_attention


def _sdpa_variant(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    if ATTN["mode"] == "none" or attn_mask is not None or is_causal:
        return _SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
    q, k, v = (t.to(torch.bfloat16).float() for t in (query, key, value))  # [B][H][S][D], as diffusers' native backend passes them
    logits = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]) if scale is None else scale)
    if ATTN["mode"] == "qkvpt":  # the kernel's way: keys in tiles of 64, a running maximum per row, the probabilities of each tile rounded
        m = torch.full(logits.shape[:-1] + (1,), float("-inf"))
        l = torch.zeros(logits.shape[:-1] + (1,))
        acc = torch.zeros(q.shape)
        for t0 in range(0, logits.shape[-1], 64):
            st = logits[..., t0:t0 + 64]
            mn = torch.maximum(m, st.amax(dim=-1, keepdim=True))
            alpha = torch.exp(m - mn)
            p = torch.exp(st - mn)
            l = l * alpha + p.sum(dim=-1, keepdim=True)
            acc = acc * alpha + p.to(torch.bfloat16).float() @ v[..., t0:t0 + 64, :]
            m = mn
        return acc / l
    p = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    denom = p.sum(dim=-1, keepdim=True)  # the float sum, before the rounding (the kernel sums the unrounded values)
    if ATTN["mode"] == "qkvp":
        p = p.to(torch.bfloat16).float()
    return (p @ v) / denom


torch.nn.functional.scaled_dot_product_attention = _sdpa_variant
