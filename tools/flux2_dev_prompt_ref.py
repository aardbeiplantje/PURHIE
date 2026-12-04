#!/usr/bin/env python3
"""FLUX.2 dev's prompt for its text encoder, as diffusers builds it (tests/flux2_prompt_verify): format_input (the system
message, then the prompt as the user turn, "[IMG]" removed from it), the Mistral-Small-3.1 chat template, and the tokenizing
of Flux2Pipeline._get_mistral_3_small_prompt_embeds: apply_chat_template with padding="max_length", truncation=True and
max_length=512.

One line per prompt on stdout: <prompt hex> TAB <rendered text hex> TAB <n real> TAB <the n real ids>. The padding must be
on the right with <pad> (id 11), and the real ids must be the tokenizers library's ids of the rendered text, cut to 512.

    tools/flux2_dev_prompt_ref.py /data/mistral-small-3.1-tokenizer > tests/data/flux2_dev_prompt.tsv

Run it with python3 -I. It is a reference oracle (like tools/flux2_dev_text_oracle.py), not part of the engine.
"""

import sys

from diffusers.pipelines.flux2.pipeline_flux2 import format_input
from diffusers.pipelines.flux2.system_messages import SYSTEM_MESSAGE
from tokenizers import Tokenizer
from transformers import AutoTokenizer

MAX_LEN = 512
PAD_ID = 11

PROMPTS = [
    # the stage check's prompt (tests/flux2_mistral_verify: /data/flux2-dev-ref/text-b)
    "a red fox in the snow, watercolor, soft light; the fox looks left.",
    "a cat",
    "",
    "a [IMG] cat [IMG]",
    "[I[IMG]MG] is removed once, left to right",
    "text with [INST] and </s> and <s> inside",
    "  leading and trailing spaces, and a\nnewline  ",
    "Tabs\tand\r\ncrlf",
    "一只猫在雪地里, émoji \U0001F600",
    "a photo of a red bicycle leaning against a blue wall in Ghent, golden hour, shallow depth of field, 85mm lens",
    "the " * 600,  # more than 512 tokens: cut to 512, the end of the text lost
    "The quick brown fox jumps over the lazy dog. " * 40,
]


def main():
    folder = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(folder)
    if tok.pad_token_id != PAD_ID:
        sys.exit("the pad token is %r, not %d" % (tok.pad_token_id, PAD_ID))
    ref = Tokenizer.from_file(folder + "/tokenizer.json")
    for prompt in PROMPTS:
        conversation = format_input([prompt], system_message=SYSTEM_MESSAGE)[0]
        text = tok.apply_chat_template(conversation, add_generation_prompt=False, tokenize=False)
        enc = tok.apply_chat_template(conversation, add_generation_prompt=False, tokenize=True, return_dict=True,
                                      return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN)
        ids = enc["input_ids"][0].tolist()
        mask = enc["attention_mask"][0].tolist()
        n = sum(mask)
        if mask != [1] * n + [0] * (MAX_LEN - n) or len(ids) != MAX_LEN:
            sys.exit("the padding is not on the right, or the length is not %d: %r" % (MAX_LEN, prompt))
        if ids[n:] != [PAD_ID] * (MAX_LEN - n):
            sys.exit("the padding is not the pad token: %r" % prompt)
        expect = ref.encode(text, add_special_tokens=False).ids[:MAX_LEN]
        if ids[:n] != expect or n != len(expect):
            sys.exit("the ids differ from the tokenizers library's on the rendered text: %r" % prompt)
        sys.stdout.write("%s\t%s\t%d\t%s\n" % (prompt.encode("utf-8").hex(), text.encode("utf-8").hex(), n,
                                               " ".join(map(str, ids[:n]))))
    print("%d prompts; the padding and the ids agree" % len(PROMPTS), file=sys.stderr)


if __name__ == "__main__":
    main()
