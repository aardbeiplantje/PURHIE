/* Z-Image's and FLUX.2 klein's text encoder: a Qwen3 from its safetensors file (BF16, HF names) on the device, AGENTS.md rules: the
 * weights read in place from the mapping, the activations in shared memory. The sizes are the file's: Qwen3-4B (Z-Image, FLUX.2
 * klein 4B: width 2560) or Qwen3-8B (FLUX.2 klein 9B: width 4096); D below is that width. The prompt's ids are the chat-templated ids
 * (no padding). */
#ifndef ZIMAGE_TEXT_H
#define ZIMAGE_TEXT_H

#include "zimage_dit.h"

namespace zimage {

/* ids [T] (1 to 1024 tokens) -> out [T][D] (host memory): Z-Image's conditioning, the hidden state before the last layer (the
 * pipeline's hidden_states[-2]), i.e. the stream after all but the last layer, before the final norm */
bool dev_text_encode(const SafeTensors& st, const int* ids, int T, float* out);

/* FLUX.2 klein's text conditioning: the hidden states after the layers `layers` (1-based counts: HF's hidden_states[k]), stacked per
 * token as the pipeline does: out [T][nl][D] (host memory), out[t][j] being layer layers[j]'s state of token t. The stack runs up to
 * the largest count. Returns false on an error. */
bool dev_text_encode_stack(const SafeTensors& st, const int* ids, int T, const int* layers, int nl, float* out);

}  // namespace zimage

#endif /* ZIMAGE_TEXT_H */
