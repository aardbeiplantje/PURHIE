/* Z-Image-Turbo's diffusion transformer (S3-DiT) in the engine, first the host (CPU) path: the weights are read from the
 * ComfyUI-format safetensors file (BF16, names as the file has them: x_embedder.weight, cap_embedder.1.weight, ...). The
 * stages so far are the timestep embedder, the patch embedding and the caption embedder. The host functions are the reference-only
 * path (the oracle check); the dev_ functions are the device path (AGENTS.md: the weights registered and read in place, the
 * activations in shared memory). tests/zimage_dit_verify.cpp checks both against diffusers' ZImageTransformer2DModel. */
#ifndef ZIMAGE_DIT_H
#define ZIMAGE_DIT_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace zimage {

/* A safetensors file, mapped: the tensors by name (BF16 or F32, read as float). A path ending in .index.json is a sharded set (the
 * Hugging Face index of model-0000N-of-0000M.safetensors): each shard is mapped, the tensors of all of them by name. */
class SafeTensors {
public:
    explicit SafeTensors(const std::string& path);
    ~SafeTensors();
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;
    bool ok() const { return !maps_.empty(); }
    /* whether the whole mapping is registered (register_device): a device kernel may then read any of its tensors in place */
    bool device_registered() const { return registered_; }
    const std::string& error() const { return error_; }
    bool has(const std::string& name) const { return t_.count(name) != 0; }
    /* every tensor's name, sorted (the file's order is its own: a caller that maps names reads them from here) */
    std::vector<std::string> names() const {
        std::vector<std::string> v;
        v.reserve(t_.size());
        for (const auto& kv : t_) v.push_back(kv.first);
        return v;
    }
    /* a tensor's dtype (its safetensors name: BF16, F32, F8_E4M3, U8, ...) and shape; false if absent */
    bool info(const std::string& name, std::string& dtype, std::vector<size_t>& shape) const {
        auto it = t_.find(name);
        if (it == t_.end()) return false;
        dtype = it->second.dtype;
        shape = it->second.shape;
        return true;
    }
    /* the tensor as float (BF16 converted), its shape; false if absent (host path) */
    bool get(const std::string& name, std::vector<float>& out, std::vector<size_t>& shape) const;
    /* device path: the mapping registered for the GPU (read in place, no copy); false if the registration fails. The registration
     * is released with the object (hipHostUnregister before the unmap: an unmapped range that stays registered stays with the
     * driver until the process ends). The file is read in first and locked in memory (sddev::register_weights, weights_pin.h): a
     * registration fails when there is not enough memory to lock it */
    bool register_device() const;
    /* the whole registration's release (register_device's), so the kernel may evict and move the pages again: each file is
     * unregistered and unlocked (sddev::unregister_weights), then mapped again over the same range (mmap MAP_FIXED). The remap is
     * needed here: hipHostRegister makes a driver SVM range that keeps its pages resident, and hipHostUnregister alone does not
     * release it (measured 2026-11-11). The pages stay in the page cache, so a register_device after this reads little from disk.
     * The device must be idle (sddev::wait_device) first, and no pointer into the file may be read by a kernel until it is
     * registered again. True when nothing is registered after it; false (logged) when a remap failed (the old mapping stays). */
    bool release_device() const;
    /* the registration of the named tensors only: the page-aligned runs of the mapping that hold them, merged (a window: for a file
     * that is not registered whole, as the text encoders' layers when the whole file does not fit). Released with the object, as register_device. False if a tensor is
     * absent or a registration fails (the runs this call registered are released again). Call it once per object. */
    bool register_tensors(const std::vector<std::string>& names) const;
    /* releases the runs register_tensors registered (a window); the device must be
     * idle (sddev::wait_device) first. The next window may register the same pages again. */
    void release_registered() const;
    /* a BF16 tensor's bits in the mapping (read in place by the GPU), its shape; false if absent or not BF16 */
    bool bf16_in_place(const std::string& name, const uint16_t*& ptr, std::vector<size_t>& shape) const;
    /* the same for an F16 tensor (raw bits, read in place) */
    bool f16_in_place(const std::string& name, const uint16_t*& ptr, std::vector<size_t>& shape) const;
    /* an I8 tensor's bytes in the mapping (read in place by the GPU's ConvRot linear), its shape; false if absent or not I8 */
    bool i8_in_place(const std::string& name, const int8_t*& ptr, std::vector<size_t>& shape) const;
    /* an F8_E4M3 tensor's bytes in the mapping (read in place by the GPU's FP8 linear), its shape; false if absent or not F8 */
    bool fp8_in_place(const std::string& name, const uint8_t*& ptr, std::vector<size_t>& shape) const;
    /* a U8 tensor's bytes in the mapping (the NVFP4 packed E2M1 weights, read in place by the GPU's FP4 linear), its shape; false if
     * absent or not U8 */
    bool u8_in_place(const std::string& name, const uint8_t*& ptr, std::vector<size_t>& shape) const;
    /* an F32 tensor's floats in the mapping (read in place by the GPU) */
    bool f32_in_place(const std::string& name, const float*& ptr, std::vector<size_t>& shape) const;

private:
    /* one mapped file: its base and size, and the offset of its data (after the header) */
    struct Map { const uint8_t* base; size_t size; size_t data; std::string path; };  /* path: for release_device's remap */
    struct Entry { std::string dtype; std::vector<size_t> shape; size_t begin, end; size_t file; };  /* file: the index into maps_ */
    bool map_file(const std::string& path, std::map<std::string, Entry>& into);
    /* the tensor's first byte in its mapping */
    const uint8_t* at(const Entry& e) const { const Map& m = maps_[e.file]; return m.base + m.data + e.begin; }
    std::vector<Map> maps_;
    std::map<std::string, Entry> t_;
    mutable bool registered_ = false;
    mutable std::vector<const void*> runs_;  /* the register_tensors runs' starts (released in the destructor) */
    std::string error_;
};

/* y[t][o] = b[o] + sum_i x[t][i] W[o][i]: x [T][in] (float), W [out][in], b [out] (both float: converted once by the caller) */
void linear(const float* x, int T, int in, const std::vector<float>& W, int out, const std::vector<float>& b, float* y);

/* RMSNorm over the last dimension: y = x / sqrt(mean(x^2) + eps) * w; x [T][C] */
void rms_norm(const float* x, int T, int C, const std::vector<float>& w, float eps, float* y);

/* The timestep embedding (cos, sin of t * freq) of width dim (256), then Linear(256, 1024), SiLU, Linear(1024, 256). */
void timestep_embed(const SafeTensors& st, float t, float* out256);

/* The patches of a latent [C][F = 1][H][W] (p = 2): tokens [N = (H/p)(W/p)][p*p*C], each token ordered (ph, pw, c) */
void patchify(const float* latent, int C, int H, int W, int p, std::vector<float>& tokens);

/* The caption embedder: RMSNorm(2560), then Linear(2560, 3840). cap [L][2560] padded to a multiple of 32 by repeating
 * its last row (as the reference does), out [Lpad][3840] */
void caption_embed(const SafeTensors& st, const float* cap, int L, std::vector<float>& out, int& Lpad);

/* The image's patch embedding: Linear(64, 3840) on the patches */
void patch_embed(const SafeTensors& st, const std::vector<float>& tokens, int N, std::vector<float>& out);

/* ---- The device path (AGENTS.md, Architecture): the file's mapping is registered (register_device) and its BF16
 * weights are read in place by the GPU's GEMM (sddev::linear_bf16); the activations are in sddev::alloc memory (shared
 * with the CPU, no copies); the host only writes small vectors into that memory (the timestep's frequencies, the
 * patches). Each returns false on an error (its message on stderr). */

/* the timestep embedding into out256 (sddev::alloc memory, 256 floats) */
bool dev_timestep_embed(const SafeTensors& st, float t, float* out256);

/* the patch embedding of a latent [C][1][H][W] (p = 2) into *out ([N][3840] in sddev::alloc memory; N set) */
bool dev_patch_embed(const SafeTensors& st, const float* latent, int C, int H, int W, float** out, int& N);

/* the caption embedder (RMS norm on the GPU, then the linear) of cap [L][2560] into *out ([Lpad][3840], Lpad = L padded
 * to 32 by repeating the last row) */
bool dev_caption_embed(const SafeTensors& st, const float* cap, int L, float** out, int& Lpad);

/* The RoPE table of the image tokens of an Ht x Wt patch grid (ids (start, h, w) as the reference: the time axis is start):
 * fr [N][64][2] = (cos, sin) per complex pair; axes (32, 48, 48) at theta 256 */
void rope_table_image(int Ht, int Wt, int start, float* fr);

/* the RoPE table of N tokens with ids (ids [N][3]: the time axis, h, w) */
void rope_table_ids(const int* ids, int N, float* fr);

/* the caption's pad rows (the rows from L on, of the padded [Lpad][3840] in shared memory) take the learned pad token
 * (cap_pad_token, BF16 [1][3840]) as the reference does before the refiner */
bool dev_caption_pad_rows(const SafeTensors& st, float* cap, int L, int Lpad);

/* One noise refiner block (the modulated attention and SwiGLU blocks, as the reference's ZImageTransformerBlock) on the
 * device: x [N][3840] in shared memory, updated in place; t256: the timestep embedding (shared memory); fr: the RoPE table
 * of the N tokens. prefix: "noise_refiner.0" (the file's names). */
bool dev_refiner_block(const SafeTensors& st, const std::string& prefix, float* x, int N, const float* t256, const float* fr,
                       bool modulated = true);


/* The output: the final layer (LayerNorm, the scale 1 + Linear(SiLU(t)), the linear to 64) over the image rows of J (the
 * first 256 rows of the joint sequence, [288][3840]), then unpatchify into lat [16][32][32] (host memory, the result) */
bool dev_output(const SafeTensors& st, const float* J, const float* t256, float* lat, int gh = 16, int gw = 16);

/* One forward of the DiT on the device: lat [16][32][32] (the latent: the sampler's), cap [L][2560] the caption's embeddings
 * (L 1 to 32; the rows past L take the pad token), t the model's timestep (1 - sigma), vel [16][32][32] the velocity (host) */
bool dev_dit_forward(const SafeTensors& st, const float* lat, const float* cap, int L, float t, float* vel, int gh = 16, int gw = 16);

/* The same forward in pieces, for a caller that shares the device: begin runs the embeddings (the patches, the timestep, the caption)
 * and the RoPE tables, run(n) the next n blocks (the two noise refiners, the two context refiners, the 30 layers: 34; each ends with
 * the device idle), finish the output into vel once every block has run. dev_dit_forward is begin, run(blocks()), finish: the same
 * result. begin reads lat and cap; st must outlive it. begin returns null on an error, run and finish false. */
class DitPass {
public:
    static std::unique_ptr<DitPass> begin(const SafeTensors& st, const float* lat, const float* cap, int L, float t, int gh, int gw);
    ~DitPass();
    DitPass(const DitPass&) = delete;
    DitPass& operator=(const DitPass&) = delete;
    int blocks() const;
    int done() const;
    bool run(int n);
    bool finish(float* vel);
    struct State;  /* (zimage_dit.cpp's) */

private:
    DitPass();
    std::unique_ptr<State> s_;
};

/* The sampler: the flow-matching Euler steps from the noise [16][32][32]; sigmas linspace(1, 1/steps, steps) shifted by shift,
 * then 0; each step's velocity is negated (the pipeline's convention) and x += (sigma_next - sigma) * (-velocity). out: the final
 * latent [16][32][32] */
bool dev_sample(const SafeTensors& st, const float* noise, const float* cap, int L, int steps, float shift, float* out, int gh = 16, int gw = 16);

}  // namespace zimage

#endif /* ZIMAGE_DIT_H */
