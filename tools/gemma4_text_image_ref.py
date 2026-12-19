#!/usr/bin/env python3
# Reference for Gemma 4's language model with one picture in the prompt (transformers, CPU, bfloat16 weights as the checkpoint
# has them). Writes into OUT_DIR:
#   input_ids.txt        the prompt's token ids, one per line (the picture's placeholder already expanded)
#   image_positions.txt  "start count": the image block's first position and its soft tokens
#   logits_last.f32      the logits of the last prompt position (vocab floats, raw float32)
#   topk.txt             the 20 most likely next tokens: id, logit
#   greedy.txt           the greedy continuation (ids and text), the number of tokens given by --new
#
#   tools/gemma4_text_image_ref.py CHECKPOINT_DIR IMAGE OUT_DIR [--new N] [--question TEXT]
import argparse
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--question", default="Describe this picture in one sentence.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    torch.set_num_threads(os.cpu_count())
    proc = AutoProcessor.from_pretrained(a.ckpt)
    model = Gemma4ForConditionalGeneration.from_pretrained(a.ckpt, dtype=torch.bfloat16).eval()
    img = Image.open(a.image).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": a.question}]}]
    inputs = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt")
    ids = inputs["input_ids"]
    with open(os.path.join(a.out, "input_ids.txt"), "w") as f:
        f.write("\n".join(str(int(t)) for t in ids[0]) + "\n")
    image_id = model.config.image_token_id
    pos = (ids[0] == image_id).nonzero().flatten().tolist()
    with open(os.path.join(a.out, "image_positions.txt"), "w") as f:
        f.write(f"{pos[0]} {len(pos)}\n")

    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits[0, -1].float()
        logits.numpy().astype("<f4").tofile(os.path.join(a.out, "logits_last.f32"))
        top = torch.topk(logits, 20)
        with open(os.path.join(a.out, "topk.txt"), "w") as f:
            for v, i in zip(top.values.tolist(), top.indices.tolist()):
                f.write(f"{i} {v:.6f}\n")
        gen = model.generate(**inputs, max_new_tokens=a.new, do_sample=False)
    new_ids = gen[0, ids.shape[1]:].tolist()
    with open(os.path.join(a.out, "greedy.txt"), "w") as f:
        f.write(" ".join(str(i) for i in new_ids) + "\n")
        f.write(proc.decode(new_ids, skip_special_tokens=True) + "\n")
    print(f"prompt {ids.shape[1]} tokens, image at {pos[0]} x {len(pos)}; greedy: {proc.decode(new_ids, skip_special_tokens=True)!r}")


if __name__ == "__main__":
    main()
