/* FLUX.2 klein's sampling (diffusers' Flux2KleinPipeline loop with its FlowMatchEulerDiscreteScheduler): the schedule (the
 * empirical mu of the image's token count, the exponential time shift), the Euler steps over the transformer (flux2_dit.h), the
 * decode (the VAE: zimage_vae.h's dev_vae2_decode). */
#ifndef FLUX2_PIPE_H
#define FLUX2_PIPE_H

#include "flux2_dit.h"
#include "zimage_dit.h"
#include "zimage_vae.h"

#include <memory>
#include <vector>

namespace flux2 {

/* an image edit's reference picture (rgb, h x w x 3 bytes), prepared as diffusers' Flux2KleinPipeline does: a picture over 1024 x 1024
 * pixels is resized to that area (LANCZOS, the sides int(side * sqrt(area / (w h)))), then its sides are floored to multiples of 16 and
 * the picture is centre-cropped to them (Flux2ImageProcessor's _resize_and_crop: a window, no resampling). out: [3][ph][pw] in [-1, 1]
 * (channel-major); ph, pw:
 * the sizes (the edit's default output size). Returns false on an error (a picture under 16 pixels a side). */
bool edit_reference_pixels(const unsigned char* rgb, int h, int w, std::vector<float>& out, int& ph, int& pw);
/* the same sizes alone (the default output size of an edit of a picture h x w) */
bool edit_size(int h, int w, int& ph, int& pw);
/* an edit's output with a pixel budget: the picture's shape at about pixels pixels (its sides scaled by sqrt(pixels / (h w)), then floored
 * to multiples of 16; the picture is scaled up as well as down). Returns false on an error (a side under 16 pixels). */
bool edit_size_within(int h, int w, long long pixels, int& ph, int& pw);

/* the pipeline's schedule for N image tokens and steps steps: sigmas = linspace(1, 1 / steps, steps), shifted by the exponential
 * time shift exp(mu) / (exp(mu) + (1 / sigma - 1)) with mu = compute_empirical_mu(N, steps); sigmas gets the terminal 0 appended
 * (steps + 1 values), timesteps = 1000 sigma (steps values) */
void klein_schedule(int N, int steps, std::vector<float>& sigmas, std::vector<float>& timesteps);

/* a sampling recipe on top of the pipeline's schedule: sigmas, when given, are the steps' sigmas (steps values; the terminal 0 is
 * appended), in place of klein_schedule's (FLUX.2 dev Turbo's 8-step list); lora, when set, is a LoRA on the transformer's layers for
 * every pass (flux2_lora.h; its tensors registered by the caller). Empty and null: the pipeline's own schedule and no LoRA. */
struct DevRecipe {
    std::vector<float> sigmas;
    const zimage::SafeTensors* lora = nullptr;
};

/* the start noise [128][h][w] (host, channel-major: the pipeline's packed latents) and the text conditioning [T][CTX] (host, CTX the
 * transformer's text input: 3 x the text encoder's width) -> latents_out [128][h][w] (after the last step, host) and image_out
 * [3][16h][16w] (the decoder's raw output, host). Returns false on an error. dit: the transformer's weights, vae: the VAE's. window:
 * the transformer's tensors are registered block by block (dev_dit's windowed residency; the caller registers nothing of the
 * transformer), else the whole transformer must be registered already (SafeTensors::register_device; refused otherwise). guidance:
 * FLUX.2 dev's guidance scale (the pipeline's guidance tensor, one pass with the guidance embedding; klein ignores it). refs: an
 * image edit's reference images' packed latents (flux2_dit.h's RefLatent; copied), none for a text to image. */
bool dev_generate(const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, const float* text, int T, const float* noise, int h,
                  int w, int steps, float* latents_out, float* image_out, bool window = false, float guidance = 0.0f,
                  const std::vector<RefLatent>* refs = nullptr, const DevRecipe* recipe = nullptr);


/* the same sampler by steps, for the server's progress: begin takes the text conditioning and the start noise, step runs the next Euler
 * step (one transformer pass), decode runs the VAE on the latents once every step has run. dev_generate is begin, the steps, decode.
 * The generator keeps references: dit, vae and the text [T][CTX] must outlive it (the caller keeps the text's buffer). */
class DevGen {
public:
    /* the arguments as dev_generate's (the noise and the references are copied: [128][h][w] each); null when the transformer is refused
     * (not windowed and not registered) or an argument is wrong */
    static std::unique_ptr<DevGen> begin(const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, const float* text, int T,
                                         const float* noise, int h, int w, int steps, bool window, float guidance,
                                         const std::vector<RefLatent>* refs = nullptr, const DevRecipe* recipe = nullptr);
    int steps() const { return steps_; }
    int done() const { return done_; }
    /* runs the next step (the sigma of step done()), or the rest of one begun by part; false on an error, and the generator is
     * then not used further */
    bool step();
    /* the next step in pieces, for a caller that shares the device: runs the transformer's blocks until ms milliseconds have gone
     * (at least one; each block ends with the device idle), never past the step's end, whose last piece also runs the output and the
     * Euler update. *stepped (when given): whether the step ended in this call. False on an error, as step's. The pieces of a step
     * give step's latents exactly (the same kernels in the same order). */
    bool part(double ms, bool* stepped = nullptr);
    /* the part of the current step run so far (its blocks done over all), 0 between steps */
    double partial() const { return pass_ ? (double)pass_->done() / pass_->blocks() : 0.0; }
    /* the VAE's output [3][16h][16w] (host): needs every step run; false on an error */
    bool decode(float* image_out);
    /* the decode in pieces (as part's steps): runs the VAE's stages until ms milliseconds have gone (at least one), the last piece
     * also its output into image_out; *decoded: whether it ended in this call. False on an error */
    bool decode_part(double ms, float* image_out, bool* decoded);
    /* the part of the decode run so far (its stages done over all), 0 before it begins */
    double decode_partial() const { return dec_ ? (double)dec_->done() / (dec_->stages() + 1) : 0.0; }
    /* the latents [128][h][w] (host), after the steps run so far */
    const std::vector<float>& latents() const { return x_; }

private:
    DevGen() = default;
    const zimage::SafeTensors* dit_ = nullptr;
    const zimage::SafeTensors* vae_ = nullptr;
    const float* text_ = nullptr;
    int T_ = 0, h_ = 0, w_ = 0, steps_ = 0, done_ = 0;
    bool window_ = false;
    float guidance_ = 0.0f;
    std::vector<float> sigmas_, timesteps_, x_, v_;
    const zimage::SafeTensors* lora_ = nullptr;
    std::vector<float> refs_data_;  /* the references' packed latents, copied (refs_ points into it) */
    std::vector<RefLatent> refs_;
    std::unique_ptr<DitPass> pass_;  /* the step begun by part, until its end */
    std::unique_ptr<zimage::VaeDecode> dec_;  /* the decode begun by decode_part, until its end */
};

}  // namespace flux2

#endif /* FLUX2_PIPE_H */
