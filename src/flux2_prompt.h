/* flux2_prompt.h -- FLUX.2 dev's prompt for its text encoder, as diffusers builds it (format_input, then the chat template and the
 * tokenizing of Flux2Pipeline._get_mistral_3_small_prompt_embeds): the system message, then the prompt as the user turn with
 * "[IMG]" removed, "<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]", tokenized with the file's tokenizer (tokenizer.h's
 * tokenizer_load_hf_json), cut to 512 tokens and padded on the right with <pad>. tests/flux2_prompt_verify.cpp checks it against
 * transformers' apply_chat_template on the same files (tools/flux2_dev_prompt_ref.py). Host code: no device memory. */
#ifndef FLUX2_PROMPT_H
#define FLUX2_PROMPT_H

#include "tokenizer.h"

#include <string>

namespace flux2 {

/* The text encoder's sequence length (the pipeline's max_sequence_length) and the file's <pad> id (tokenizer_config's pad_token) */
constexpr int kDevMaxTokens = 512;
constexpr int kDevPadId = 11;

/* The chat-formatted text of a prompt: "<s>[SYSTEM_PROMPT]" + diffusers' SYSTEM_MESSAGE + "[/SYSTEM_PROMPT][INST]" + the prompt with
 * every "[IMG]" removed (left to right, once each, as Python's str.replace does) + "[/INST]". */
std::string dev_chat_text(const std::string& prompt);

/* The ids of a prompt: dev_chat_text tokenized (the added tokens split out first; no BOS added, the text has <s>), cut to T tokens
 * (the end is lost), padded on the right with kDevPadId to T. ids[T] receives them; returns the number of real tokens (the first
 * ones; the attention mask), or -1 on error (a NUL in the prompt, or a tokenizer error). */
int dev_prompt_ids(tokenizer_t* tok, const std::string& prompt, int T, int* ids);

}  // namespace flux2

#endif /* FLUX2_PROMPT_H */
