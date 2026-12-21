/* FLUX.2's transformer on the device, for checkpoints read from their tensors: klein 4B (diffusers' names, BF16 linears, width 3072,
 * 5 double-stream and 20 single-stream blocks, no guidance) and the BFL layout (a fused qkv, single_blocks, SwiGLU feed-forwards): dev
 * (width 6144, 8 and 48 blocks, a guidance embedding) and klein 9B (width 4096, 8 and 24 blocks, no guidance). Each linear is read as
 * its tensor stores it, by dtype: BF16, E4M3 with a per-tensor scale (dev's feed-forwards), or NVFP4 (klein 9B's block linears, packed
 * codes with E4M3 block scales and an F32 per-tensor scale). AGENTS.md rules: the weights read in place from the mapping, the activations
 * in shared memory, the FP32 ops of the device library. */
#ifndef FLUX2_DIT_H
#define FLUX2_DIT_H

#include "zimage_dit.h"

#include <memory>
#include <string>
#include <vector>

namespace flux2 {

/* the streams a stage check compares (token-major, host memory; filled when a Taps pointer is given) */
struct Taps {
    std::vector<float> img_embed, txt_embed, temb;  /* [N][D], [T][D], [D] */
    std::vector<float> dbl0_img, dbl0_txt, dblN_img, dblN_txt;  /* after double block 0 and after the last one run */
    std::vector<float> sgl0, sglN;  /* [S][D]: the joint [text; image] stream after single block 0 and after the last one run */
    std::vector<float> norm_out;    /* [N][D]: the output's AdaLN (the projection's input) */
    std::vector<float> dbl0_attn, dbl0_ff;  /* [N][D]: double block 0, the image stream's attention output and feed-forward output */
};

/* a reference image's packed latent ([128][h][w], channel-major, as the noise's): an image edit's extra tokens. They follow the noise's
 * tokens in order, at the time coordinate 10 * (k + 1) for the k-th image (diffusers' Flux2KleinPipeline); the output is the noise's
 * velocity only. packed: host memory, read when the pass begins */
struct RefLatent {
    int h = 0, w = 0;
    const float* packed = nullptr;
};

/* the options of a run: the guidance (dev only: its guidance embedding's value, the pipeline's guidance scale), and how many blocks run
 * (0: all of them; a stage check at a smaller depth), and the reference images of an edit (none: a text to image) */
struct Options {
    float guidance = 0.f;
    int double_blocks = 0;
    int single_blocks = 0;
    std::vector<RefLatent> refs;
    /* windowed residency (dev, when the file is not registered whole; it was for the old per-process
     * registration limit, before amdgpu.no_system_mem_limit=1): the caller registers nothing; dev_dit
     * registers the tensors of each block just before it runs, and releases them after the device is idle */
    bool window = false;
    /* a LoRA on dev (flux2_lora.h): the file's tensors must be registered for the device (SafeTensors::register_device) before the
     * pass begins; each module's delta is added to its layer's product (the layers' weights stay as the checkpoint has them) */
    const zimage::SafeTensors* lora = nullptr;
};

/* the tensors a run reads (the names of the blocks it runs), for SafeTensors::register_tensors: a run that does not register the file
 * whole (windows) registers only these. */
std::vector<std::string> dit_tensor_names(const zimage::SafeTensors& st, const Options& opt = Options());

/* text [T][CTX] (the prompt's conditioning: the text stage's stack, host memory), packed latent [128][h][w] (host memory), t: the
 * pipeline's timestep / 1000 (the transformer multiplies it by 1000); out [128][h][w] (host memory): the velocity, channel-major.
 * The weights' tensors must be registered for the device (SafeTensors::register_device, or register_tensors with dit_tensor_names).
 * Returns false on an error. */
bool dev_dit(const zimage::SafeTensors& st, const float* text, int T, const float* packed, int h, int w, float t, float* out,
             Taps* taps = nullptr, const Options& opt = Options());

/* the same pass in pieces, for a caller that shares the device (the server runs another model's step between two pieces): begin runs
 * the embeddings and the modulations, run(n) the next n blocks (the double-stream ones, then the single-stream ones; each ends with
 * the device idle), finish the output's AdaLN and projection into out (as dev_dit's) once every block has run. dev_dit is begin,
 * run(blocks()), finish: the same kernels in the same order. The pass keeps references: st and the taps must outlive it; a windowed
 * pass keeps its last window registered until it ends. begin returns null on an error (as dev_dit's false); run and finish false. */
class DitPass {
public:
    static std::unique_ptr<DitPass> begin(const zimage::SafeTensors& st, const float* text, int T, const float* packed, int h, int w,
                                          float t, Taps* taps = nullptr, const Options& opt = Options());
    ~DitPass();
    DitPass(const DitPass&) = delete;
    DitPass& operator=(const DitPass&) = delete;
    int blocks() const;  /* the blocks of a pass: double-stream and single-stream */
    int done() const;    /* the blocks run so far */
    bool run(int n);
    bool finish(float* out);
    struct State;  /* (flux2_dit.cpp's) */

private:
    DitPass();
    std::unique_ptr<State> s_;
};

}  // namespace flux2

#endif /* FLUX2_DIT_H */
