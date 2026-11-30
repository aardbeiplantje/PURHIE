/* Z-Image's text encoder (Qwen3-4B, from the ComfyUI safetensors file: BF16, HF names) on the device, AGENTS.md rules: the weights
 * read in place from the mapping, the activations in shared memory. The output is the hidden state before the last layer (the
 * pipeline's hidden_states[-2]) of the prompt's tokens (the chat-templated ids; no padding). */
#ifndef ZIMAGE_TEXT_H
#define ZIMAGE_TEXT_H

#include "zimage_dit.h"

namespace zimage {

/* ids [T] (1 to 64 tokens) -> out [T][2560] (host memory): the hidden state after 35 of the 36 layers, before the final norm */
bool dev_text_encode(const SafeTensors& st, const int* ids, int T, float* out);

/* FLUX.2 klein's text conditioning (the same Qwen3-4B file): the hidden states after the layers `layers` (1-based counts:
 * HF's hidden_states[k]), stacked per token as the pipeline does: out [T][nl][2560] (host memory), out[t][j] being layer
 * layers[j]'s state of token t. The stack runs up to the largest count. Returns false on an error. */
bool dev_text_encode_stack(const SafeTensors& st, const int* ids, int T, const int* layers, int nl, float* out);

}  // namespace zimage

#endif /* ZIMAGE_TEXT_H */
