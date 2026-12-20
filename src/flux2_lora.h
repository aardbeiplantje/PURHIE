/* FLUX.2 dev's LoRA adapters (ComfyUI or diffusers names): the mapping of each LoRA module to the dev transformer's tensor it
 * changes. A LoRA module "M" has M.lora_A.weight [r][in] and M.lora_B.weight [out][r]; its change to the layer is
 * y += scale * B (A x), with scale = alpha / r (alpha 1 when the file has no alpha, as for Flux_2-Turbo-LoRA).
 *
 * The file mixes two naming schemes: the BFL names of dev's checkpoint (single_blocks.N.linear1, img_in, ...; prefix
 * "diffusion_model.") and diffusers' names for the double-stream blocks (prefix "transformer.transformer_blocks.N.attn."), whose
 * q, k and v are separate in the file and fused in dev's qkv. A diffusers q, k or v module becomes a row slice of the fused qkv
 * weight (rows [0, D), [D, 2D), [2D, 3D)): the delta is applied to that slice only, which is exact for separate A matrices.
 *
 * Only the mapping is here (host, no device code): the device path takes the plan. The file is read in place (SafeTensors). */
#ifndef FLUX2_LORA_H
#define FLUX2_LORA_H

#include "zimage_dit.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace flux2 {

struct LoraTarget {
    std::string module;      /* the LoRA module's base name in the file ("diffusion_model.single_blocks.0.linear1") */
    std::string weight;      /* the dev tensor it changes ("single_blocks.0.linear1.weight") */
    bool slice = false;      /* true: the rows [row0, row0 + rows) of the weight (a diffusers q, k or v in the fused qkv) */
    size_t row0 = 0;
    size_t rows = 0;         /* the LoRA's output rows (the weight's rows when not a slice) */
    size_t in = 0;           /* the input width (the LoRA's A columns, the weight's columns) */
    size_t rank = 0;         /* r: the LoRA's A rows and B columns */
};

/* the plan for every module of the LoRA file against the dev checkpoint's tensors (the names and shapes read from the files, no data
 * read). Returns false with error set when a module has no target or its shapes do not fit; plan is filled in the file's order. */
bool lora_plan(const zimage::SafeTensors& lora, const zimage::SafeTensors& dit, std::vector<LoraTarget>& plan, std::string& error);

/* the LoRA module base names of a file (the modules with both lora_A.weight and lora_B.weight), sorted */
std::vector<std::string> lora_modules(const zimage::SafeTensors& lora);

/* one LoRA on a device layer: A [r][in] and B [rows][r] as BF16 bits, in place (the file's registered tensors; B is the rows of this
 * layer's output: a fused tensor's piece has its own rows of B) */
struct LoraAdapter {
    const uint16_t* A = nullptr;
    const uint16_t* B = nullptr;
    int r = 0;
    int rows = 0;
};

/* y [T][rows] += (x A^T) B^T on the device: x [T][in] (FP32, rounded to BF16 for the product as the layer's own), zeros: at least
 * max(r, rows) zeros, tA [T][r] and tB [T][rows]: device-accessible scratch */
void lora_delta(const float* x, int T, int in, const LoraAdapter& a, const float* zeros, float* tA, float* tB, float* y);

}  // namespace flux2

#endif /* FLUX2_LORA_H */
