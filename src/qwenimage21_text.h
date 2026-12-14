/* Qwen-Image 2.1's text encoder: the Qwen3-VL 8B language model (36 layers, width 4096, 32 query and 8 key/value heads of 128, QK
 * norms, rotate-half RoPE at theta 5e6, SwiGLU 12288) from the ComfyUI int8 ConvRot file (every linear and the embedding table
 * read in place as int8 with the row scales and the Hadamard rotation); with a condition image, its vision tower's tokens at the
 * image pads, the M-RoPE positions and the deepstack features (qwenimage21_vision.h). The output is the last decoder layer's hidden state
 * before the final norm (the pipeline's hidden_states[-1]) of every token; the caller drops the system tokens. */
#ifndef QWENIMAGE21_TEXT_H
#define QWENIMAGE21_TEXT_H

#include "zimage_dit.h"

#include <memory>

namespace qwenimage21 {

/* ids [T] (1 to 8192 tokens) -> out [T][4096] (host memory). Returns false on an error. */
bool dev_text21_encode(const zimage::SafeTensors& st, const int* ids, int T, float* out);

/* The edit's input (Qwen3VLModel with images): the image pad tokens (id 151655) take the vision tower's merged tokens img [n_img][4096]
 * in their order (the ids' pads must number n_img); pos [3][T] the M-RoPE positions (temporal, height, width: mrope.h's, interleaved
 * over the 64 frequencies as mrope_section [24, 20, 20] with mrope_interleaved); ds [3][n_img][4096] the deepstack features, added at
 * the pads after layers 0, 1 and 2. */
bool dev_text21_encode_vl(const zimage::SafeTensors& st, const int* ids, int T, const int* pos, const float* img, const float* ds,
                          int n_img, float* out);

/* The same encoder in pieces, for a caller that shares the device: begin the embedding rows and the RoPE tables (it reads ids, pos
 * and img; ds is read by run up to layer 2, so it must stay valid until then; with img null, the text alone), run(n) the next n
 * layers (each ends with the device idle), finish the rows [T][4096] into out once every layer has run. dev_text21_encode and
 * dev_text21_encode_vl are begin, run(layers()), finish: the same kernels in the same order. st must outlive it; begin returns null
 * on an error, run and finish false. */
class Text21Encode {
public:
    static std::unique_ptr<Text21Encode> begin(const zimage::SafeTensors& st, const int* ids, int T, const int* pos = nullptr,
                                               const float* img = nullptr, const float* ds = nullptr, int n_img = 0);
    ~Text21Encode();
    Text21Encode(const Text21Encode&) = delete;
    Text21Encode& operator=(const Text21Encode&) = delete;
    static int layers();
    int done() const;
    int tokens() const;
    bool run(int n);
    bool finish(float* out);
    struct State;  /* (qwenimage21_text.cpp's) */

private:
    Text21Encode();
    std::unique_ptr<State> s_;
};

}  // namespace qwenimage21

#endif /* QWENIMAGE21_TEXT_H */
