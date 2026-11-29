/* Nanonets-OCR2-3B's language model (Qwen2, with M-RoPE; transformers' Qwen2_5_VLForConditionalGeneration.model.language_model) on the
 * device: see qwen25vl_lm.cpp. The image tokens come from the vision tower (qwen25vl_vision.h); the weights are the checkpoint's model.*
 * tensors, BF16 in place (the checkpoint's two safetensors files hold them between them). */
#ifndef QWEN25VL_LM_H
#define QWEN25VL_LM_H

#include "zimage_dit.h"

#include <memory>
#include <vector>

namespace qwen25vl {

const int LM_HIDDEN = 2048;     /* the language model's width (the vision tower's merged tokens are this wide) */
const int LM_VOCAB = 151936;
const int IMAGE_PAD = 151655;   /* <|image_pad|>: the image's tokens in the prompt */
const int EOS = 151645;         /* <|im_end|> */

/* the M-RoPE positions [3][T] (temporal, height, width) of a prompt with one image of gh x gw patches (transformers' get_rope_index):
 * the text counts on from the previous position; the image's merged tokens (the run of IMAGE_PAD, raster over the merged grid) share
 * the position where the image starts and take their row and column, and the text after it starts at that position plus the larger of
 * the merged grid's sides. Returns false when the pads do not form the image's run. */
bool mrope_positions(const std::vector<int>& ids, int gh, int gw, std::vector<int>& pos);

class Lm {
public:
    struct Impl;  /* the weights and the cache (qwen25vl_lm.cpp) */

    /* the checkpoint's two safetensors files (registered for the device by the caller); max_tokens: the rows of the K and V cache */
    Lm(const zimage::SafeTensors& first, const zimage::SafeTensors& second, int max_tokens);
    ~Lm();
    Lm(const Lm&) = delete;
    Lm& operator=(const Lm&) = delete;
    bool ok() const;
    /* the cache's rows so far */
    int length() const;
    /* the input embeddings out [T][2048] (host) of ids (T): the embedding table's rows, the image pads (IMAGE_PAD) taking the vision
     * tower's merged tokens vis [M][2048] (host) in order */
    bool embed(const std::vector<int>& ids, const float* vis, int M, float* out) const;
    /* the rows h0 [T][2048] (host) at the M-RoPE positions pos [3][T] appended to the cache (the prefill, or a run of rows after it);
     * logits (host, LM_VOCAB) of the last row */
    bool prefill(const float* h0, int T, const std::vector<int>& pos, float* logits);
    /* one row after the cache: h0 [2048] at the positions pos3 [3]; logits as prefill's */
    bool step(const float* h0, const int pos3[3], float* logits);
    /* empties the cache (the next prefill starts at row 0) */
    void reset();

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace qwen25vl

#endif /* QWEN25VL_LM_H */
