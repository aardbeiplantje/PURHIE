#!/usr/bin/env python3
"""Record reference token IDs for tests/tokenizer_hf_verify (the Hugging Face tokenizer.json reader).

The reference is the Hugging Face tokenizers library on the same tokenizer.json, with no special tokens added: the
caller adds BOS and EOS. transformers' PreTrainedTokenizerFast on that file must agree on every prompt, or this stops.
One line per prompt: <prompt as hex bytes> TAB <space-separated token ids>. Hex keeps CR/LF, tabs and unicode intact.

    tools/gen_tokenizer_hf_ref.py /data/mistral-small-3.1-tokenizer/tokenizer.json > tests/data/mistral_small31_tokenizer.tsv

Run it with python3 -I. It is a reference oracle (like the PyTorch and diffusers ones), not part of the engine.
"""

import random
import sys

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

FIXED = [
    "",
    "The capital of France is",
    "Hello, world!",
    "  leading spaces and trailing spaces   ",
    "I'm sure they'll say it's fine; we've done what we'd planned. DON'T SHOUT, I'D SAY",
    "Numbers: 12345 3.14159 -42 1,000,000 2026-10-16 1234567890",
    "line one\nline two\r\nline three\n\n\nend",
    "tabs\tand\t\tmixed \t whitespace\x0b\x0c",
    "café naïve résumé Über straße",
    "combining: é å ño",
    "你好，世界！ こんにちは",
    "Привет мир Γειά مرحبا",
    "emoji \U0001F600\U0001F680 and flags \U0001F1F3\U0001F1F1",
    "def f(x):\n    return x ** 2  # square\n\nprint(f(3))",
    "!!!??? ... --- *** ((( )))",
    "URL: https://example.com/path?q=1&r=two#frag",
    "x",
    " ",
    "\n",
    "a\n\n\n\n\nb\n\n c   d    e",
    " leading space, two  spaces,   three",
    "antidisestablishmentarianism supercalifragilisticexpialidocious",
    "Hello hello HELLO hElLo",
    # Mistral's control tokens: added tokens, split out of the text first
    "<s>[INST] What is 2+2? [/INST]</s>",
    "[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][INST]Describe a red bicycle.[/INST]",
    "<unk><pad>[IMG][IMG_BREAK][IMG_END]",
    "[INST and INST] foo[INST]bar [/INST][/INST]",
    "<SPECIAL_20><SPECIAL_21> <s> <s>",
    "[TOOL_CALLS][AVAILABLE_TOOLS][/AVAILABLE_TOOLS]",
    "text</s>more <eos> and <pad>",
    # a FLUX.2-style prompt: one long sentence about a photograph
    "A photo of a red bicycle leaning against a blue wall in Ghent, golden hour, shallow depth of field, 85mm lens, "
    "highly detailed, the paint is chipped near the pedals.",
]

# Pieces for the seeded random prompts: letters, digits, punctuation, contractions, whitespace, unicode, control tokens
ATOMS = (
    [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + list("0123456789")
    + list(" \t\n\r.,;:!?'\"()[]{}<>/\\-_=+*&^%$#@~`|")
    + ["'s", "'D", "n't", "'re", "'ll", "'VE", "'m", "123", "2026", "  ", "\n\n"]
    + ["é", "ü", "ß", "中", "文", "Ж", "ё", "Ω", "ع", "\U0001F600", "́",
       "̊", "，", "。", "‍", " ", "ﬁ", "ǅ", "Ⅷ", "٣", "١"]
    + ["[INST]", "[/INST]", "</s>", "<s>", "[IMG]", "<pad>", "<unk>", "[SYSTEM_PROMPT]", "<SPECIAL_20>", "[INST", "INST]"]
)


def random_prompts(seed, count):
    rng = random.Random(seed)
    return ["".join(rng.choice(ATOMS) for _ in range(rng.randint(0, 40))) for _ in range(count)]


def main():
    path = sys.argv[1]
    tok = Tokenizer.from_file(path)
    fast = PreTrainedTokenizerFast(tokenizer_file=path)
    prompts = FIXED + random_prompts(20261204, 300)
    for text in prompts:
        ids = tok.encode(text, add_special_tokens=False).ids
        ids_fast = fast.encode(text, add_special_tokens=False)
        if ids != ids_fast:
            sys.exit("tokenizers and transformers disagree on %r: %s vs %s" % (text, ids, ids_fast))
        sys.stdout.write("%s\t%s\n" % (text.encode("utf-8").hex(), " ".join(map(str, ids))))
    print("%d prompts; tokenizers and transformers agree" % len(prompts), file=sys.stderr)


if __name__ == "__main__":
    main()
