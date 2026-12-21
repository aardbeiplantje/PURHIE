/* FLUX.2 dev's text to image on the host side (flux2_dev_api.h): the chat template and the tokenizer, then the device path. */
#include "flux2_dev_api.h"

#include "flux2_pipe.h"
#include "flux2_prompt.h"
#include "flux2_text.h"
#include "tokenizer.h"
#include "torch_randn.h"
#include "zimage_dit.h"
#include "zimage_vae.h"

#include "sd_device.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;  /* per thread: an open on its own thread (f2dev_open_begin) has its own */

/* the sizes the sampler takes: multiples of 16 from 64 to 2048 */
bool size_ok(int height, int width) {
    return height >= 64 && width >= 64 && height <= 2048 && width <= 2048 && height % 16 == 0 && width % 16 == 0;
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

}  // namespace

struct f2dev {
    zimage::SafeTensors dit, vae, text;
    std::unique_ptr<zimage::SafeTensors> lora;  /* f2dev_lora_load: the Turbo LoRA, registered for the device (null: none loaded) */
    tokenizer_t* tok = nullptr;
    int text_dim = 0;  /* the text stage's row width (its three taps) = the transformer's text input */
    /* the text stage's rows of the last prompts (newest first): a prompt again (another seed, size or step count) skips the encoder.
     * 512 x text_dim floats each (31.5 MB at 15360) */
    struct TextRows { std::string prompt; int n_real; std::vector<float> rows; };
    std::deque<TextRows> text_cache;
    std::mutex text_mu;
    static constexpr size_t kTextCache = 4;
    f2dev(const std::string& d, const std::string& v, const std::string& t) : dit(d), vae(v), text(t) {}
    ~f2dev() {
        if (tok) tokenizer_free(tok);
    }
    f2dev(const f2dev&) = delete;
    f2dev& operator=(const f2dev&) = delete;
};

/* a run by stages (f2dev_job_begin and on): the text rows and the sampler's state; the sampler reads the text while it runs */
struct f2dev_job {
    f2dev* dev = nullptr;
    int height = 0, width = 0, steps = 0;
    float guidance = 0.0f;
    std::vector<float> text;
    std::unique_ptr<flux2::DevGen> gen;  /* (an edit's: null until its reference's latent is packed) */
    /* an edit (f2dev_job_begin_edit): the reference picture's encoder runs in pieces before the sampler, which starts from the noise
     * (copied here) and the packed reference latent [128][ref_rows][ref_cols] */
    std::unique_ptr<zimage::VaeEncode> enc;
    std::vector<float> noise, ref_packed;
    int gh = 0, gw = 0, ref_rows = 0, ref_cols = 0;
    std::vector<flux2::RefLatent> refs;
    std::chrono::steady_clock::time_point t_sample;  /* the sampler's start */
    double sampled = 0.0;  /* the seconds of the sampler, once its last step has run */
    bool finished = false;
    /* the decode in pieces (f2dev_job_part): its output, its start, and whether it has ended */
    std::vector<float> pix;
    std::chrono::steady_clock::time_point t_dec;
    bool decoding = false, decoded = false;
};

extern "C" {

f2dev_t* f2dev_open(const char* dit_path, const char* vae_path, const char* text_path, const char* tokenizer_path) {
    g_error.clear();
    if (!dit_path || !vae_path || !text_path || !tokenizer_path) {
        g_error = "flux2 dev: the transformer, the VAE, the text encoder and the tokenizer paths are needed";
        return nullptr;
    }
    std::unique_ptr<f2dev> d(new f2dev(dit_path, vae_path, text_path));
    if (!d->dit.ok() || !d->vae.ok() || !d->text.ok()) {
        const zimage::SafeTensors& bad = !d->dit.ok() ? d->dit : !d->vae.ok() ? d->vae : d->text;
        g_error = "flux2 dev: " + bad.error();
        return nullptr;
    }
    /* the text width: the encoder's three taps (3 x its width) must be the transformer's text input (the BFL txt_in) */
    std::string dtype;
    std::vector<size_t> shape;
    if (!d->text.info("model.embed_tokens.weight", dtype, shape) || shape.size() != 2) {
        g_error = "flux2 dev: the text encoder has no model.embed_tokens.weight (Mistral with HF names)";
        return nullptr;
    }
    const size_t width3 = 3 * shape[1];
    const char* input = d->dit.has("txt_in.weight") ? "txt_in.weight" : "context_embedder.weight";
    if (!d->dit.info(input, dtype, shape) || shape.size() != 2) {
        g_error = "flux2 dev: the transformer has no text input (txt_in or context_embedder)";
        return nullptr;
    }
    const size_t ctx = shape[1] * (dtype == "U8" ? 2 : 1);
    if (ctx != width3) {
        g_error = "flux2 dev: the transformer's text input " + std::to_string(ctx) + " is not 3 x the text encoder's width " +
                  std::to_string(width3);
        return nullptr;
    }
    if (!d->dit.has("guidance_in.in_layer.weight")) {
        g_error = "flux2 dev: the transformer has no guidance embedding (FLUX.2 dev's file has one)";
        return nullptr;
    }
    d->text_dim = (int)ctx;
    /* the whole files, registered once: the transformer and the text encoder are read in place by the device, as they run */
    if (!d->dit.register_device()) {
        g_error = "flux2 dev: the transformer's registration failed";
        return nullptr;
    }
    /* the text encoder registered whole too (read in first: register_device), so it stays in memory between prompts and the text
     * stage reads it in place: 35.6 GB, the stage 5 to 10 s from memory against 138 s when its layers were registered (and read
     * in) one window at a time per prompt. A registration that fails (the old per-process limit, amdgpu without
     * no_system_mem_limit=1) leaves the windows: the layers registered as the stack runs (flux2_text's Window) */
    if (!d->text.register_device())
        fprintf(stderr, "flux2 dev: the text encoder %s is not registered whole; its layers are registered per prompt\n", text_path);
    if (!d->vae.register_device()) {
        g_error = "flux2 dev: the VAE's registration failed";
        return nullptr;
    }
    d->tok = tokenizer_load_hf_json(tokenizer_path);
    if (!d->tok) {
        g_error = "flux2 dev: the tokenizer does not load";
        return nullptr;
    }
    return d.release();
}

void f2dev_close(f2dev_t* dev) { delete dev; }

const char* f2dev_last_error(void) { return g_error.c_str(); }

struct f2dev_open_task {
    std::thread th;
    std::atomic<int> state{0};  /* 0 loading, 1 loaded, -1 failed */
    f2dev_t* dev = nullptr;
    std::string error;
};

f2dev_open_task_t* f2dev_open_begin(const char* dit_path, const char* vae_path, const char* text_path, const char* tokenizer_path) {
    g_error.clear();
    if (!dit_path || !vae_path || !text_path || !tokenizer_path) {
        g_error = "flux2 dev: the transformer, the VAE, the text encoder and the tokenizer paths are needed";
        return nullptr;
    }
    /* the device is set up here, on the caller's thread (its first use is not raced by the load's) */
    sddev::enabled();
    std::unique_ptr<f2dev_open_task> t(new f2dev_open_task);
    const std::string dit(dit_path), vae(vae_path), text(text_path), tok(tokenizer_path);
    f2dev_open_task* raw = t.get();
    try {
        t->th = std::thread([raw, dit, vae, text, tok] {
            raw->dev = f2dev_open(dit.c_str(), vae.c_str(), text.c_str(), tok.c_str());
            if (!raw->dev) raw->error = f2dev_last_error();
            raw->state = raw->dev ? 1 : -1;
        });
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: cannot start the load: ") + e.what();
        return nullptr;
    }
    return t.release();
}

size_t f2dev_registered_bytes(void) { return sddev::registered_bytes(); }

int f2dev_open_poll(f2dev_open_task_t* task) {
    return task ? task->state.load() : -1;
}

f2dev_t* f2dev_open_take(f2dev_open_task_t* task) {
    if (!task) return nullptr;
    std::unique_ptr<f2dev_open_task> t(task);
    if (t->th.joinable()) t->th.join();
    if (!t->dev) g_error = t->error;
    return t->dev;
}

}  // extern "C"

namespace {

/* the text stage: the prompt's 512 tokens (padded) through the text encoder, its rows into out (T x text_dim); a prompt of the last few
 * is taken from the cache. Throws on an error */
void text_rows(f2dev* dev, const char* prompt, std::vector<float>& out) {
    const int T = flux2::kDevMaxTokens;
    const size_t n = (size_t)T * dev->text_dim;
    {
        std::lock_guard<std::mutex> lock(dev->text_mu);
        for (auto it = dev->text_cache.begin(); it != dev->text_cache.end(); ++it)
            if (it->prompt == prompt && it->rows.size() == n) {
                out = it->rows;
                fprintf(stderr, "flux2: text stage, %d tokens, from the cache (the prompt of a run before)\n", it->n_real);
                if (it != dev->text_cache.begin()) {
                    f2dev::TextRows hit = std::move(*it);
                    dev->text_cache.erase(it);
                    dev->text_cache.push_front(std::move(hit));
                }
                return;
            }
    }
    std::vector<int> ids(T);
    const int n_real = flux2::dev_prompt_ids(dev->tok, prompt, T, ids.data());
    if (n_real < 0) throw std::runtime_error("the prompt does not tokenize");
    out.resize(n);
    const auto t_text = std::chrono::steady_clock::now();
    const bool windowed = !dev->text.device_registered();
    if (!flux2::dev_mistral_stack(dev->text, ids.data(), T, n_real, out.data(), windowed))
        throw std::runtime_error("the text encoder failed");
    fprintf(stderr, "flux2: text stage, %d tokens, %.1f s%s\n", n_real,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text).count(),
            windowed ? " (its layers registered one at a time)" : "");
    std::lock_guard<std::mutex> lock(dev->text_mu);
    dev->text_cache.push_front({prompt, n_real, out});
    while (dev->text_cache.size() > f2dev::kTextCache) dev->text_cache.pop_back();
}

/* the pipeline with the noise given: the text stage (512 tokens, padded), the sampler, the decode, the 8-bit pixels (rgb: height x
 * width x 3) */
int run(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, const float* noise, unsigned char* rgb,
        const flux2::DevRecipe* recipe = nullptr) {
    try {
        if (!dev || !prompt || !noise || !rgb) throw std::runtime_error("a pipeline, a prompt, a noise and an output are needed");
        if (!size_ok(height, width) || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        if (!std::isfinite(guidance)) throw std::runtime_error("the guidance must be a finite number");
        const int T = flux2::kDevMaxTokens;
        std::vector<float> text;
        text_rows(dev, prompt, text);
        const int gh = height / 16, gw = width / 16;
        std::vector<float> pix((size_t)3 * height * width);
        if (!flux2::dev_generate(dev->dit, dev->vae, text.data(), T, noise, gh, gw, steps, nullptr, pix.data(), false, guidance, nullptr,
                                 recipe))
            throw std::runtime_error("the sampler or the decoder failed");
        to_rgb(pix.data(), height, width, rgb);
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: ") + e.what();
        return -1;
    }
    return 0;
}

/* a job's text stage: the prompt's 512 tokens (padded) through the text encoder, the rows into job->text */
void stage_text(f2dev_job* job, const char* prompt) {
    text_rows(job->dev, prompt, job->text);
}

/* an edit's reference: the encoder's stages run (about ms milliseconds of them, or all of them when whole), and once the reference's
 * latent is packed the sampler begins. False on an error (g_error) */
bool encode_reference(f2dev_job* job, double ms, bool whole) {
    if (!job->enc) return true;
    const auto t0 = std::chrono::steady_clock::now();
    while (job->enc->done() < job->enc->stages()) {
        if (!job->enc->run(1)) {
            g_error = "flux2 dev: the reference's encoder failed";
            return false;
        }
        const double spent = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!whole && spent >= ms) break;
    }
    if (job->enc->done() < job->enc->stages()) return true;
    if (!job->enc->finish(job->ref_packed.data())) {
        g_error = "flux2 dev: the reference's encoder failed";
        return false;
    }
    job->enc.reset();
    flux2::RefLatent ref;
    ref.h = job->ref_rows;
    ref.w = job->ref_cols;
    ref.packed = job->ref_packed.data();
    job->refs.assign(1, ref);
    job->gen = flux2::DevGen::begin(job->dev->dit, job->dev->vae, job->text.data(), flux2::kDevMaxTokens, job->noise.data(), job->gh,
                                    job->gw, job->steps, false, job->guidance, &job->refs);
    if (!job->gen) {
        g_error = "flux2 dev: the sampler refuses the transformer";
        return false;
    }
    job->t_sample = std::chrono::steady_clock::now();
    return true;
}

}  // namespace

extern "C" {

int f2dev_generate(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, unsigned long long seed,
                   unsigned char* rgb) {
    if (!size_ok(height, width)) {
        g_error = "flux2 dev: the size must be multiples of 16 from 64 to 2048";
        return -1;
    }
    const int gh = height / 16, gw = width / 16;
    std::vector<float> noise((size_t)128 * gh * gw);
    torch_randn(seed, noise.data(), noise.size());  /* torch.randn after manual_seed(seed): the CPU generator */
    return run(dev, prompt, height, width, steps, guidance, noise.data(), rgb);
}

int f2dev_generate_noise(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, const float* noise,
                         unsigned char* rgb) {
    if (!noise) {
        g_error = "flux2 dev: a noise is needed";
        return -1;
    }
    return run(dev, prompt, height, width, steps, guidance, noise, rgb);
}

/* FLUX.2 dev Turbo (fal's recipe, the model card): the LoRA loaded by f2dev_lora_load, 8 steps, guidance 2.5, and the sigmas
 * [1.0, 0.6509, 0.4374, 0.2932, 0.1893, 0.1108, 0.0495, 0.00031] (the pipeline's schedule is not used) */
namespace {
const std::vector<float> kTurboSigmas = {1.0f, 0.6509f, 0.4374f, 0.2932f, 0.1893f, 0.1108f, 0.0495f, 0.00031f};
}

int f2dev_lora_load(f2dev_t* dev, const char* path) {
    try {
        if (!dev || !path) throw std::runtime_error("a pipeline and a LoRA file are needed");
        std::unique_ptr<zimage::SafeTensors> l(new zimage::SafeTensors(path));
        if (!l->ok()) throw std::runtime_error("the LoRA file: " + l->error());
        /* registered whole, once (2.8 GB for the Turbo LoRA): the blocks then read it in place, with no registration per block. A
         * registration that fails leaves it unregistered: the blocks then register its tensors as they run (flux2_dit.cpp's lwin) */
        if (!l->register_device())
            fprintf(stderr, "flux2 dev: the LoRA %s is not registered whole; its tensors are registered per block\n", path);
        sddev::wait_device();  /* (the LoRA it replaces: no kernel may still read it when it goes) */
        dev->lora = std::move(l);
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: ") + e.what();
        return -1;
    }
    return 0;
}

int f2dev_generate_turbo_noise(f2dev_t* dev, const char* prompt, int height, int width, const float* noise, unsigned char* rgb) {
    if (!dev || !dev->lora) {
        g_error = "flux2 dev: the Turbo recipe needs its LoRA (f2dev_lora_load)";
        return -1;
    }
    flux2::DevRecipe recipe;
    recipe.sigmas = kTurboSigmas;
    recipe.lora = dev->lora.get();
    return run(dev, prompt, height, width, (int)kTurboSigmas.size(), 2.5f, noise, rgb, &recipe);
}

int f2dev_generate_edit(f2dev_t* dev, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height, int width,
                        int steps, float guidance, unsigned long long seed, unsigned char* rgb) {
    f2dev_job_t* job = f2dev_job_begin_edit(dev, prompt, ref_rgb, ref_h, ref_w, height, width, steps, guidance, seed, nullptr);
    if (!job) return -1;
    int rc = 0;
    for (int i = 0; i < steps && rc == 0; ++i) rc = f2dev_job_step(job);  /* (the first step encodes the reference whole) */
    if (rc == 0) rc = f2dev_job_finish(job, rgb);
    f2dev_job_free(job);
    return rc;
}

static f2dev_job_t* job_begin(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance,
                              unsigned long long seed, const float* noise, const flux2::DevRecipe* recipe) {
    try {
        if (!dev || !prompt) throw std::runtime_error("a pipeline and a prompt are needed");
        if (!size_ok(height, width) || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        if (!std::isfinite(guidance)) throw std::runtime_error("the guidance must be a finite number");
        const int T = flux2::kDevMaxTokens;
        std::unique_ptr<f2dev_job> job(new f2dev_job());
        job->dev = dev;
        job->height = height;
        job->width = width;
        job->steps = steps;
        stage_text(job.get(), prompt);
        const int gh = height / 16, gw = width / 16;
        std::vector<float> drawn;
        if (!noise) {
            drawn.resize((size_t)128 * gh * gw);
            torch_randn(seed, drawn.data(), drawn.size());  /* torch.randn after manual_seed(seed): the CPU generator */
            noise = drawn.data();
        }
        job->gen = flux2::DevGen::begin(dev->dit, dev->vae, job->text.data(), T, noise, gh, gw, steps, false, guidance, nullptr, recipe);
        if (!job->gen) throw std::runtime_error("the sampler refuses the transformer");
        job->t_sample = std::chrono::steady_clock::now();
        return job.release();
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: ") + e.what();
        return nullptr;
    }
}

f2dev_job_t* f2dev_job_begin(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance,
                             unsigned long long seed, const float* noise) {
    return job_begin(dev, prompt, height, width, steps, guidance, seed, noise, nullptr);
}

f2dev_job_t* f2dev_job_begin_turbo(f2dev_t* dev, const char* prompt, int height, int width, unsigned long long seed, const float* noise) {
    if (!dev || !dev->lora) {
        g_error = "flux2 dev: the Turbo recipe needs its LoRA (f2dev_lora_load)";
        return nullptr;
    }
    flux2::DevRecipe recipe;
    recipe.sigmas = kTurboSigmas;
    recipe.lora = dev->lora.get();
    return job_begin(dev, prompt, height, width, (int)kTurboSigmas.size(), 2.5f, seed, noise, &recipe);
}

f2dev_job_t* f2dev_job_begin_lora(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance,
                                  unsigned long long seed, const float* noise) {
    if (!dev || !dev->lora) {
        g_error = "flux2 dev: a LoRA run needs its LoRA (f2dev_lora_load)";
        return nullptr;
    }
    flux2::DevRecipe recipe;  /* no sigmas: the default schedule; the LoRA on every pass */
    recipe.lora = dev->lora.get();
    return job_begin(dev, prompt, height, width, steps, guidance, seed, noise, &recipe);
}

f2dev_job_t* f2dev_job_begin_edit(f2dev_t* dev, const char* prompt, const unsigned char* ref_rgb, int ref_h, int ref_w, int height,
                                  int width, int steps, float guidance, unsigned long long seed, const float* noise) {
    try {
        if (!dev || !prompt || !ref_rgb) throw std::runtime_error("a pipeline, a prompt and a reference picture are needed");
        if (!size_ok(height, width) || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        if (!std::isfinite(guidance)) throw std::runtime_error("the guidance must be a finite number");
        std::vector<float> pix;
        int ph = 0, pw = 0;
        if (!flux2::edit_reference_pixels(ref_rgb, ref_h, ref_w, pix, ph, pw))
            throw std::runtime_error("the reference picture must be 16 pixels a side at least");
        std::unique_ptr<f2dev_job> job(new f2dev_job());
        job->dev = dev;
        job->height = height;
        job->width = width;
        job->steps = steps;
        job->guidance = guidance;
        stage_text(job.get(), prompt);
        job->gh = height / 16;
        job->gw = width / 16;
        job->noise.resize((size_t)128 * job->gh * job->gw);
        if (noise) std::memcpy(job->noise.data(), noise, sizeof(float) * job->noise.size());
        else torch_randn(seed, job->noise.data(), job->noise.size());  /* torch.randn after manual_seed(seed): the CPU generator */
        job->ref_rows = ph / 16;
        job->ref_cols = pw / 16;
        job->ref_packed.assign((size_t)128 * job->ref_rows * job->ref_cols, 0.0f);
        job->enc = zimage::VaeEncode::begin(dev->vae, pix.data(), ph, pw);
        if (!job->enc) throw std::runtime_error("the reference's encoder refuses the picture");
        fprintf(stderr, "flux2: edit of a %dx%d picture (reference %dx%d), output %dx%d\n", ref_w, ref_h, pw, ph, width, height);
        return job.release();
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: ") + e.what();
        return nullptr;
    }
}

int f2dev_job_steps(const f2dev_job_t* job) { return job ? job->steps : 0; }

int f2dev_job_done(const f2dev_job_t* job) { return job && job->gen ? job->gen->done() : 0; }

int f2dev_job_step(f2dev_job_t* job) {
    if (!job) {
        g_error = "flux2 dev: a job is needed";
        return -1;
    }
    if (!encode_reference(job, 0.0, true)) return -1;  /* (an edit: its reference is encoded whole first, then the sampler starts) */
    if (!job->gen) {
        g_error = "flux2 dev: a job is needed";
        return -1;
    }
    if (job->gen->done() >= job->steps) {
        g_error = "flux2 dev: every step has run";
        return -1;
    }
    if (!job->gen->step()) {
        g_error = "flux2 dev: the sampler failed";
        return -1;
    }
    const int i = job->gen->done();
    const double at = std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_sample).count();
    /* the progress: one line a step on stderr (the server's log), with the time since the sampler started */
    fprintf(stderr, "flux2: step %d/%d, %.1f s\n", i, job->steps, at);
    if (i == job->steps) job->sampled = at;
    return 0;
}

int f2dev_job_finish(f2dev_job_t* job, unsigned char* rgb) {
    if (job && !encode_reference(job, 0.0, true)) return -1;  /* (an edit: the reference, if not yet encoded, now) */
    try {
        if (!job || !job->gen || !rgb) throw std::runtime_error("a job and an output are needed");
        if (job->finished) throw std::runtime_error("the job is finished");
        if (job->gen->done() < job->steps) throw std::runtime_error("the steps have not all run");
        if (!job->decoded) {  /* (not decoded in pieces by f2dev_job_part: the whole decode, or the rest of it, now) */
            const auto t_dec = std::chrono::steady_clock::now();
            job->pix.resize((size_t)3 * job->height * job->width);
            if (!job->gen->decode(job->pix.data())) throw std::runtime_error("the decoder failed");
            fprintf(stderr, "flux2: %d steps sampled in %.1f s, decoded in %.1f s\n", job->steps, job->sampled,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
        }
        to_rgb(job->pix.data(), job->height, job->width, rgb);
        job->finished = true;
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: ") + e.what();
        return -1;
    }
    return 0;
}

int f2dev_job_part(f2dev_job_t* job, double ms) {
    if (!job) {
        g_error = "flux2 dev: a job is needed";
        return -1;
    }
    if (job->finished) {
        g_error = "flux2 dev: the job is finished";
        return -1;
    }
    if (job->enc) return encode_reference(job, ms, false) ? 0 : -1;  /* an edit: the reference's encoder, in pieces, then the sampler */
    if (!job->gen) {
        g_error = "flux2 dev: a job is needed";
        return -1;
    }
    if (job->decoded) return 1;
    if (job->gen->done() < job->steps) {
        bool stepped = false;
        if (!job->gen->part(ms, &stepped)) {
            g_error = "flux2 dev: the sampler failed";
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
        g_error = "flux2 dev: the decoder failed";
        return -1;
    }
    if (!decoded) return 0;
    job->decoded = true;
    fprintf(stderr, "flux2: %d steps sampled in %.1f s, decoded in %.1f s (in pieces)\n", job->steps, job->sampled,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - job->t_dec).count());
    return 1;
}

double f2dev_job_progress(const f2dev_job_t* job) {
    if (!job || !job->gen) return 0.0;
    if (job->decoded || job->finished) return job->steps + 1.0;
    if (job->gen->done() < job->steps) return job->gen->done() + job->gen->partial();
    return job->steps + job->gen->decode_partial();
}

void f2dev_job_free(f2dev_job_t* job) { delete job; }

}  // extern "C"
