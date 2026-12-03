#!/usr/bin/env python3
"""FLUX.2 klein's text conditioning for the engine's stage check (tests/flux2_text_verify.cpp): the prompt's chat-templated
token ids and the Qwen3 stack of diffusers' Flux2KleinPipeline, the hidden states after layers 9, 18 and 27 (HF's
hidden_states[k]) stacked on the feature axis per token, before the transformer's context_embedder: [T][3 * D].

Klein 4B (the default): the Qwen3-4B safetensors the engine reads (ComfyUI's qwen_3_4b), in float32 on the CPU, with the klein
repo's tokenizer/ folder. Klein 9B: --hf /models/Qwen3-8B, a Hugging Face model folder (config.json, the shards, the tokenizer),
loaded in float32. The tokenizer and its chat template are the folder's (enable_thinking=False, as the pipeline passes).

Writes OUT/ids.i32 (int32), OUT/stack.f32 (float32, [T][3][D] row-major) and OUT/meta.txt.
Usage: flux2_klein_text_oracle.py PROMPT OUT [--hf DIR | --weights FILE] [--tokenizer DIR] [--bf16-linear-inputs]
"""
import argparse
import os

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

LAYERS = (9, 18, 27)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("out")
    ap.add_argument("--hf", default=None,
                    help="a Hugging Face Qwen3 folder (config.json, shards, tokenizer): the klein 9B's Qwen3-8B")
    ap.add_argument("--weights", default="/comfyui/text_encoders/qwen_3_4b.safetensors")
    ap.add_argument("--tokenizer", default=None, help="default: the --hf folder, else the klein 4B repo's tokenizer/ folder")
    ap.add_argument("--bf16-linear-inputs", action="store_true",
                    help="round each linear layer's input to BF16 (the engine's tensor-core products take BF16 activations)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tokenizer_dir = a.tokenizer or a.hf or "/data/flux2-klein-4b/tokenizer"
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    messages = [{"role": "user", "content": a.prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids

    if a.hf:
        # the folder's own config and BF16 shards, read into float32 parameters
        model = Qwen3ForCausalLM.from_pretrained(a.hf, dtype=torch.float32).eval()
    else:
        # Qwen3-4B (the klein repo's text_encoder/config.json)
        cfg = Qwen3Config(
            vocab_size=151936,
            hidden_size=2560,
            intermediate_size=9728,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=40960,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            attention_bias=False,
            hidden_act="silu",
        )
        model = Qwen3ForCausalLM(cfg).float().eval()
        sd = load_file(a.weights)  # BF16 tensors, copied into the float32 parameters below
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or any(k != "lm_head.weight" for k in missing):
            raise SystemExit(f"weights do not match the Qwen3-4B layout: missing {missing[:5]} unexpected {unexpected[:5]}")
        del sd

    if a.bf16_linear_inputs:
        # the input of every linear layer rounded to BF16 (its weights are BF16 already: the product is then the engine's)
        def round_input(module, inputs):
            return (inputs[0].to(torch.bfloat16).to(torch.float32),) + tuple(inputs[1:])

        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.register_forward_pre_hook(round_input)

    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states  # hs[k]: the stream after k layers (hs[0] the embeddings)
    stack = torch.stack([hs[k][0] for k in LAYERS], dim=1).contiguous()  # [T, 3, D]
    arr = stack.numpy().astype(np.float32)
    ids_np = ids[0].numpy().astype(np.int32)
    ids_np.tofile(os.path.join(a.out, "ids.i32"))
    arr.tofile(os.path.join(a.out, "stack.f32"))
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"tokens {len(ids_np)}\nlayers {' '.join(map(str, LAYERS))}\nhidden {arr.shape[2]}\n")
        f.write(f"max_abs {float(np.abs(arr).max()):.6f}\nprompt {a.prompt}\n")
    print(f"{len(ids_np)} tokens, stack {arr.shape}, max |x| {float(np.abs(arr).max()):.4f}, written to {a.out}")


if __name__ == "__main__":
    main()
