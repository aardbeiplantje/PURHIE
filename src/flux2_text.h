/* FLUX.2 dev's text conditioning on the device: Mistral-Small-3.1's text stack (30 layers of width 5120, 32 query and 8 key/value
 * heads of 128, RoPE at theta 1e9, RMS eps 1e-5, SwiGLU of 32768) from ComfyUI's mistral_3_small_flux2_bf16 file. The file is 35.6 GB:
 * the dev API registers it whole at load (kept in memory); without that, each layer's tensors are registered as the layer runs and
 * released once the device is idle (windowed: SafeTensors::register_tensors, as the FLUX.2 DiT's dev windows). AGENTS.md rules: the weights read in place, the activations in
 * shared memory. tests/flux2_mistral_verify.cpp checks it against diffusers' Flux2Pipeline (tools/flux2_dev_text_oracle.py). */
#ifndef FLUX2_TEXT_H
#define FLUX2_TEXT_H

#include "zimage_dit.h"

namespace flux2 {

/* ids [T] (the chat-formatted prompt, padded on the right to T tokens with the pad token; the first n_real are the real ones: the
 * pipeline's attention mask keeps only the real keys, so a pad row attends the real keys) -> out [T][3][5120] (host memory): token t's
 * [3][5120] is the hidden state after layer 10 and after layer 20 (before their norms), then after layer 30 (raw too: no final RMSNorm; the encoder has 40 layers, so hidden_states[30] is not the last entry)
 * (HF's hidden_states[10], [20] and [30] of transformers 5.5.1), stacked as the pipeline stacks them. windowed: each layer's tensors are
 * registered as the layer runs (the file not registered whole); else the whole file must be registered already
 * (SafeTensors::register_device), and a file that is not is refused. Returns false on an error. */
bool dev_mistral_stack(const zimage::SafeTensors& st, const int* ids, int T, int n_real, float* out, bool windowed = true);

}  // namespace flux2

#endif /* FLUX2_TEXT_H */
