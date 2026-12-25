/* FLUX.2 klein's text to image on the host side (flux2_api.h): the chat template and the tokenizer, then the device path. */
#include "flux2_api.h"

#include "flux2_pipe.h"
#include "tokenizer.h"
#include "torch_randn.h"
#include "zimage_text.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string g_error;

/* the Qwen3 chat template of one user turn with thinking disabled (diffusers' Flux2KleinPipeline, enable_thinking=False):
 * <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n  (the markers and the think tags are special ids) */
const int kImStart = 151644, kImEnd = 151645, kThinkOpen = 151667, kThinkClose = 151668;
const int kLayers[3] = {9, 18, 27};  /* the hidden states of the text stage (flux2_text: the three stacked) */

}  // namespace

struct f2_text {
    std::shared_ptr<zimage::SafeTensors> te;  /* shared with the pipelines that use it: it stays mapped while any of them is open */
};

struct f2_pipe {
    std::shared_ptr<zimage::SafeTensors> text;
    zimage::SafeTensors dit, vae;
    tokenizer_t* tok = nullptr;
    int text_dim = 0;  /* the text stage's width (its three layers) = the transformer's text input */
    bool window = false;
    f2_pipe(const std::string& d, const std::string& v) : dit(d), vae(v) {}
};

/* a run by stages (f2_job_begin and on): the text rows and the sampler's state; the sampler reads the text while it runs */
struct f2_job {
    f2_pipe_t* pipe = nullptr;
    int height = 0, width = 0, steps = 0;
    int L = 0;  /* the text's tokens */
    std::vector<float> text;
    std::unique_ptr<flux2::DevGen> gen;  /* (an edit's: null until its reference's latent is packed) */
    /* an edit (f2_job_begin_edit): the reference picture's encoder runs in pieces before the sampler, which starts from the noise
     * (copied here) and the packed reference latent [128][ref_rows][ref_cols] */
    bool edit = false;
    std::unique_ptr<zimage::VaeEncode> enc;
    std::vector<float> noise, ref_packed;
    int gh = 0, gw = 0, ref_rows = 0, ref_cols = 0;
    std::vector<flux2::RefLatent> refs;
    std::chrono::steady_clock::time_point t_sample;  /* the sampler's start */
    double sampled = 0.0;  /* the seconds of the sampler, once its last step has run */
    bool finished = false;
    /* the decode in pieces (f2_job_part): its output, its start, and whether it has ended */
    std::vector<float> pix;
    std::chrono::steady_clock::time_point t_dec;
    bool decoding = false, decoded = false;
};

extern "C" {

f2_text_t* f2_text_open(const char* te_path) {
    g_error.clear();
    if (!te_path) {
        g_error = "flux2: a text encoder path is needed";
        return nullptr;
    }
    auto te = std::make_shared<zimage::SafeTensors>(te_path);
    if (!te->ok()) {
        g_error = "flux2: " + te->error();
        return nullptr;
    }
    if (!te->register_device()) {
        g_error = "flux2: the text encoder's registration failed";
        return nullptr;
    }
    return new f2_text{te};
}

void f2_text_close(f2_text_t* text) { delete text; }

f2_pipe_t* f2_open(const char* dit_path, const char* vae_path, f2_text_t* text, const char** vocab, size_t nv, const char** merges,
                   size_t nm, int window) {
    g_error.clear();
    if (!dit_path || !vae_path || !text || !text->te) {
        g_error = "flux2: the transformer, the VAE and a text encoder are needed";
        return nullptr;
    }
    f2_pipe_t* p = new f2_pipe(dit_path, vae_path);
    p->text = text->te;
    p->window = window != 0;
    if (!p->dit.ok() || !p->vae.ok()) {
        g_error = "flux2: " + std::string(!p->dit.ok() ? p->dit.error() : p->vae.error());
        delete p;
        return nullptr;
    }
    /* the text width: the encoder's three layers (3 x its width, the model's embedding) must be the transformer's text input, read
     * from its tensor: txt_in (the BFL layout) or context_embedder (diffusers'); an NVFP4 input packs two values per byte */
    std::string dtype;
    std::vector<size_t> shape;
    if (!p->text->info("model.embed_tokens.weight", dtype, shape) || shape.size() != 2) {
        g_error = "flux2: the text encoder has no model.embed_tokens.weight (Qwen3 with HF names)";
        delete p;
        return nullptr;
    }
    const size_t width3 = 3 * shape[1];
    const char* input = p->dit.has("txt_in.weight") ? "txt_in.weight" : "context_embedder.weight";
    if (!p->dit.info(input, dtype, shape) || shape.size() != 2) {
        g_error = "flux2: the transformer has no text input (txt_in or context_embedder)";
        delete p;
        return nullptr;
    }
    const size_t ctx = shape[1] * (dtype == "U8" ? 2 : 1);
    if (ctx != width3) {
        g_error = "flux2: the transformer's text input " + std::to_string(ctx) + " is not 3 x the text encoder's width " +
                  std::to_string(width3);
        delete p;
        return nullptr;
    }
    p->text_dim = (int)ctx;
    /* registered whole, once: a block's window on each step costs about a fifth of it (klein 9B BF16, 2025 tokens: 16.6 s against
     * 13.6 s, the same bits: tests/flux2_step_time.cpp). window: when that is refused (no memory to lock it), the blocks are
     * registered as they run instead of failing the load */
    if (!p->dit.register_device()) {
        if (!p->window) {
            g_error = "flux2: the transformer's registration failed";
            delete p;
            return nullptr;
        }
        fprintf(stderr, "flux2: the transformer %s is not registered whole; its blocks are registered as they run\n", dit_path);
    } else {
        p->window = false;
    }
    if (!p->vae.register_device()) {
        g_error = "flux2: the VAE's registration failed";
        delete p;
        return nullptr;
    }
    p->tok = tokenizer_create(vocab, nv, merges, nm);
    if (!p->tok) {
        g_error = "flux2: the tokenizer does not load";
        delete p;
        return nullptr;
    }
    return p;
}

void f2_close(f2_pipe_t* pipe) {
    if (!pipe) return;
    if (pipe->tok) tokenizer_free(pipe->tok);
    delete pipe;
}

const char* f2_last_error(void) { return g_error.c_str(); }

}  // extern "C"

namespace {

/* the prompt's ids: the template's text pieces encoded, the markers and the think tags as their special ids */
std::vector<int> prompt_ids(f2_pipe_t* pipe, const std::string& prompt) {
    std::vector<int> ids;
    auto enc = [&](const std::string& text) {
        std::vector<int> buf(text.size() + 8);
        const int n = tokenizer_encode(pipe->tok, text.c_str(), buf.data(), (int)buf.size());
        if (n < 0) throw std::runtime_error("the prompt does not tokenize");
        ids.insert(ids.end(), buf.begin(), buf.begin() + n);
    };
    ids.push_back(kImStart);
    enc("user\n" + prompt);
    ids.push_back(kImEnd);
    enc("\n");
    ids.push_back(kImStart);
    enc("assistant\n");
    ids.push_back(kThinkOpen);
    enc("\n\n");
    ids.push_back(kThinkClose);
    enc("\n\n");
    return ids;
}

/* [-1, 1] floats (channel-major) to 8-bit HWC, rounded and clamped */
void to_rgb(const float* pix, int height, int width, unsigned char* rgb) {
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = (pix[((size_t)c * height + y) * width + x] + 1.0f) * 127.5f;
                const long q = std::lrint(v);
                rgb[((size_t)y * width + x) * 3 + c] = (unsigned char)(q < 0 ? 0 : q > 255 ? 255 : q);
            }
}

/* the pipeline with the noise given: the text stage, the sampler, the decode, the 8-bit pixels (rgb: height x width x 3) */
int run(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb) {
    try {
        if (!pipe || !prompt || !noise || !rgb) throw std::runtime_error("a pipeline, a prompt, a noise and an output are needed");
        if (height < 64 || width < 64 || height > 2048 || width > 2048 || height % 16 || width % 16 || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        const std::vector<int> ids = prompt_ids(pipe, prompt);
        const int L = (int)ids.size();
        std::vector<float> text((size_t)L * pipe->text_dim);
        const auto t_text = std::chrono::steady_clock::now();
        if (!zimage::dev_text_encode_stack(*pipe->text, ids.data(), L, kLayers, 3, text.data()))
            throw std::runtime_error("the text encoder failed");
        fprintf(stderr, "flux2: text stage, %d tokens, %.1f s\n", L,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text).count());
        const int gh = height / 16, gw = width / 16;
        std::vector<float> pix((size_t)3 * height * width);
        if (!flux2::dev_generate(pipe->dit, pipe->vae, text.data(), L, noise, gh, gw, steps, nullptr, pix.data(), pipe->window))
            throw std::runtime_error("the sampler or the decoder failed");
        to_rgb(pix.data(), height, width, rgb);
    } catch (const std::exception& e) {
        g_error = std::string("flux2: ") + e.what();
        return -1;
    }
    return 0;
}

/* an edit's sampler start: the reference's encoder stages run (about ms milliseconds of them, or all of them when whole), and once the
 * reference's latent is packed the sampler begins. False on an error (g_error) */
bool encode_reference(f2_job* job, double ms, bool whole) {
    if (!job->enc) return true;
    const auto t0 = std::chrono::steady_clock::now();
    while (job->enc->done() < job->enc->stages()) {
        if (!job->enc->run(1)) {
            g_error = "flux2: the reference's encoder failed";
            return false;
        }
        const double spent = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!whole && spent >= ms) break;
    }
    if (job->enc->done() < job->enc->stages()) return true;
    if (!job->enc->finish(job->ref_packed.data())) {
        g_error = "flux2: the reference's encoder failed";
        return false;
    }
    job->enc.reset();
    flux2::RefLatent ref;
    ref.h = job->ref_rows;
    ref.w = job->ref_cols;
    ref.packed = job->ref_packed.data();
    job->refs.assign(1, ref);
    job->gen = flux2::DevGen::begin(job->pipe->dit, job->pipe->vae, job->text.data(), job->L, job->noise.data(), job->gh, job->gw,
                                    job->steps, job->pipe->window, 0.0f, &job->refs);
    if (!job->gen) {
        g_error = "flux2: the sampler refuses the transformer";
        return false;
    }
    job->t_sample = std::chrono::steady_clock::now();
    return true;
}

}  // namespace

extern "C" {

int f2_prompt_ids(f2_pipe_t* pipe, const char* prompt, int* ids, int cap) {
    try {
        if (!pipe || !prompt) throw std::runtime_error("a pipeline and a prompt are needed");
        const std::vector<int> v = prompt_ids(pipe, prompt);
        if (ids)
            for (int i = 0; i < (int)v.size() && i < cap; ++i) ids[i] = v[(size_t)i];
        return (int)v.size();
    } catch (const std::exception& e) {
        g_error = std::string("flux2: ") + e.what();
        return -1;
    }
}

int f2_generate_steps(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, unsigned char* rgb) {
    if (height < 16 || width < 16 || height % 16 || width % 16) {
        g_error = "flux2: the size must be multiples of 16 from 64 to 2048";
        return -1;
    }
    const int gh = height / 16, gw = width / 16;
    std::vector<float> noise((size_t)128 * gh * gw);
    torch_randn(seed, noise.data(), noise.size());  /* torch.randn after manual_seed(seed): the CPU generator */
    return run(pipe, prompt, height, width, steps, noise.data(), rgb);
}

int f2_generate_noise_steps(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb) {
    if (!noise) {
        g_error = "flux2: a noise is needed";
        return -1;
    }
    return run(pipe, prompt, height, width, steps, noise, rgb);
}

int f2_edit_size(int ref_h, int ref_w, int* height, int* width) {
    int ph = 0, pw = 0;
    if (!height || !width || !flux2::edit_size(ref_h, ref_w, ph, pw)) {
        g_error = "flux2: the reference picture must be 16 pixels a side at least";
        return -1;
    }
    *height = ph;
    *width = pw;
    return 0;
}

int f2_edit_size_within(int ref_h, int ref_w, int budget_h, int budget_w, int* height, int* width) {
    int ph = 0, pw = 0;
    if (!height || !width || budget_h < 16 || budget_w < 16 || !flux2::edit_size_within(ref_h, ref_w, (long long)budget_h * budget_w, ph, pw)) {
        g_error = "flux2: the reference picture and the size must be 16 pixels a side at least";
        return -1;
    }
    *height = ph;
    *width = pw;
    return 0;
}

f2_job_t* f2_job_begin_edit(f2_pipe_t* pipe, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height, int width,
                            int steps, unsigned long long seed, const float* noise) {
    try {
        if (!pipe || !prompt || !ref_rgb) throw std::runtime_error("a pipeline, a prompt and a reference picture are needed");
        if (height < 64 || width < 64 || height > 2048 || width > 2048 || height % 16 || width % 16 || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        std::vector<float> pix;
        int ph = 0, pw = 0;
        if (!flux2::edit_reference_pixels(ref_rgb, ref_h, ref_w, pix, ph, pw))
            throw std::runtime_error("the reference picture must be 16 pixels a side at least");
        const std::vector<int> ids = prompt_ids(pipe, prompt);
        const int L = (int)ids.size();
        std::unique_ptr<f2_job> job(new f2_job());
        job->edit = true;
        job->pipe = pipe;
        job->height = height;
        job->width = width;
        job->steps = steps;
        job->L = L;
        job->text.resize((size_t)L * pipe->text_dim);
        const auto t_text = std::chrono::steady_clock::now();
        if (!zimage::dev_text_encode_stack(*pipe->text, ids.data(), L, kLayers, 3, job->text.data()))
            throw std::runtime_error("the text encoder failed");
        fprintf(stderr, "flux2: text stage, %d tokens, %.1f s\n", L,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text).count());
        job->gh = height / 16;
        job->gw = width / 16;
        job->noise.resize((size_t)128 * job->gh * job->gw);
        if (noise) std::memcpy(job->noise.data(), noise, sizeof(float) * job->noise.size());
        else torch_randn(seed, job->noise.data(), job->noise.size());  /* torch.randn after manual_seed(seed): the CPU generator */
        job->ref_rows = ph / 16;
        job->ref_cols = pw / 16;
        job->ref_packed.assign((size_t)128 * job->ref_rows * job->ref_cols, 0.0f);
        job->enc = zimage::VaeEncode::begin(pipe->vae, pix.data(), ph, pw);
        if (!job->enc) throw std::runtime_error("the reference's encoder refuses the picture");
        fprintf(stderr, "flux2: edit of a %dx%d picture (reference %dx%d), output %dx%d\n", ref_w, ref_h, pw, ph, width, height);
        return job.release();
    } catch (const std::exception& e) {
        g_error = std::string("flux2: ") + e.what();
        return nullptr;
    }
}

int f2_generate_edit_steps(f2_pipe_t* pipe, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height, int width,
                           int steps, unsigned long long seed, unsigned char* rgb) {
    f2_job_t* job = f2_job_begin_edit(pipe, prompt, ref_rgb, ref_h, ref_w, height, width, steps, seed, nullptr);
    if (!job) return -1;
    int rc = 0;
    for (int i = 0; i < steps && rc == 0; ++i) rc = f2_job_step(job);
    if (rc == 0) rc = f2_job_finish(job, rgb);
    f2_job_free(job);
    return rc;
}

f2_job_t* f2_job_begin(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, const float* noise) {
    try {
        if (!pipe || !prompt) throw std::runtime_error("a pipeline and a prompt are needed");
        if (height < 64 || width < 64 || height > 2048 || width > 2048 || height % 16 || width % 16 || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        const std::vector<int> ids = prompt_ids(pipe, prompt);
        const int L = (int)ids.size();
        std::unique_ptr<f2_job> job(new f2_job());
        job->pipe = pipe;
        job->height = height;
        job->width = width;
        job->steps = steps;
        job->text.resize((size_t)L * pipe->text_dim);
        const auto t_text = std::chrono::steady_clock::now();
        if (!zimage::dev_text_encode_stack(*pipe->text, ids.data(), L, kLayers, 3, job->text.data()))
            throw std::runtime_error("the text encoder failed");
        fprintf(stderr, "flux2: text stage, %d tokens, %.1f s\n", L,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text).count());
        const int gh = height / 16, gw = width / 16;
        std::vector<float> drawn;
        if (!noise) {
            drawn.resize((size_t)128 * gh * gw);
            torch_randn(seed, drawn.data(), drawn.size());  /* torch.randn after manual_seed(seed): the CPU generator */
            noise = drawn.data();
        }
        job->gen = flux2::DevGen::begin(pipe->dit, pipe->vae, job->text.data(), L, noise, gh, gw, steps, pipe->window, 0.0f);
        if (!job->gen) throw std::runtime_error("the sampler refuses the transformer");
        job->t_sample = std::chrono::steady_clock::now();
        return job.release();
    } catch (const std::exception& e) {
        g_error = std::string("flux2: ") + e.what();
        return nullptr;
    }
}

int f2_job_steps(const f2_job_t* job) { return job ? job->steps : 0; }

int f2_job_done(const f2_job_t* job) { return job && job->gen ? job->gen->done() : 0; }

int f2_job_step(f2_job_t* job) {
    if (!job) {
        g_error = "flux2: a job is needed";
        return -1;
    }
    if (!encode_reference(job, 0.0, true)) return -1;  /* (an edit: its reference is encoded first, then the sampler starts) */
    if (!job->gen) {
        g_error = "flux2: a job is needed";
        return -1;
    }
    if (job->gen->done() >= job->steps) {
        g_error = "flux2: every step has run";
        return -1;
    }
    if (!job->gen->step()) {
        g_error = "flux2: the sampler failed";
        return -1;
    }
    const int i = job->gen->done();
    const double at = std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_sample).count();
    /* the progress: one line a step on stderr (the server's log), with the time since the sampler started */
    fprintf(stderr, "flux2: step %d/%d, %.1f s\n", i, job->steps, at);
    if (i == job->steps) job->sampled = at;
    return 0;
}

int f2_job_finish(f2_job_t* job, unsigned char* rgb) {
    if (job && !encode_reference(job, 0.0, true)) return -1;
    try {
        if (!job || !job->gen || !rgb) throw std::runtime_error("a job and an output are needed");
        if (job->finished) throw std::runtime_error("the job is finished");
        if (job->gen->done() < job->steps) throw std::runtime_error("the steps have not all run");
        if (!job->decoded) {  /* (not decoded in pieces by f2_job_part: the whole decode, or the rest of it, now) */
            const auto t_dec = std::chrono::steady_clock::now();
            job->pix.resize((size_t)3 * job->height * job->width);
            if (!job->gen->decode(job->pix.data())) throw std::runtime_error("the decoder failed");
            fprintf(stderr, "flux2: %d steps sampled in %.1f s, decoded in %.1f s\n", job->steps, job->sampled,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
        }
        to_rgb(job->pix.data(), job->height, job->width, rgb);
        job->finished = true;
    } catch (const std::exception& e) {
        g_error = std::string("flux2: ") + e.what();
        return -1;
    }
    return 0;
}

int f2_job_part(f2_job_t* job, double ms) {
    if (!job) {
        g_error = "flux2: a job is needed";
        return -1;
    }
    if (job->finished) {
        g_error = "flux2: the job is finished";
        return -1;
    }
    if (job->enc) return encode_reference(job, ms, false) ? 0 : -1;  /* an edit: the reference's encoder, in pieces, then the sampler */
    if (!job->gen) {
        g_error = "flux2: a job is needed";
        return -1;
    }
    if (job->decoded) return 1;
    if (job->gen->done() < job->steps) {
        bool stepped = false;
        if (!job->gen->part(ms, &stepped)) {
            g_error = "flux2: the sampler failed";
            return -1;
        }
        if (stepped) {
            const int i = job->gen->done();
            const double at = std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_sample).count();
            fprintf(stderr, "flux2: step %d/%d, %.1f s\n", i, job->steps, at);
            if (i == job->steps) job->sampled = at;
        }
        return 0;
    }
    if (!job->decoding) {
        job->decoding = true;
        job->t_dec = std::chrono::steady_clock::now();
        job->pix.assign((size_t)3 * job->height * job->width, 0.0f);
    }
    bool decoded = false;
    if (!job->gen->decode_part(ms, job->pix.data(), &decoded)) {
        g_error = "flux2: the decoder failed";
        return -1;
    }
    if (!decoded) return 0;
    job->decoded = true;
    fprintf(stderr, "flux2: %d steps sampled in %.1f s, decoded in %.1f s (in pieces)\n", job->steps, job->sampled,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_dec).count());
    return 1;
}

double f2_job_progress(const f2_job_t* job) {
    if (!job || !job->gen) return 0.0;
    if (job->decoded || job->finished) return job->steps + 1.0;
    if (job->gen->done() < job->steps) return job->gen->done() + job->gen->partial();
    return job->steps + job->gen->decode_partial();
}

void f2_job_free(f2_job_t* job) { delete job; }

}  // extern "C"
