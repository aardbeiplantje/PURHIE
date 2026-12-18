/* Qwen-Image (version 1)'s text to image (qwenimage1_pipe.h): the sampler and the template in qwenimage_pipe (the engine's), the three
 * models on the device, one background job at a time for the server. */
#include "qwenimage1_pipe.h"

#include "image_job.h"
#include "qwenimage_pipe.h"
#include "tokenizer.h"
#include "zimage_dit.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

/* the options' check, shared by the two ways in */
bool check_options(qi1_pipe_t* pipe, const char* prompt, int height, int width, int steps, float cfg) {
    if (!pipe || !prompt) {
        g_error = "qwen-image 1: a pipeline and a prompt are needed";
        return false;
    }
    if (height < 256 || width < 256 || height > 2048 || width > 2048 || height % 16 || width % 16) {
        g_error = "qwen-image 1: height and width: multiples of 16 from 256 to 2048";
        return false;
    }
    if (steps < 1 || steps > 100) {
        g_error = "qwen-image 1: steps 1 to 100";
        return false;
    }
    if (!(cfg >= 1.0f && cfg <= 20.0f)) {
        g_error = "qwen-image 1: cfg 1 to 20";
        return false;
    }
    return true;
}

}  // namespace

struct qi1_pipe {
    zimage::SafeTensors dit, vae, te;
    tokenizer_t* tok = nullptr;
    /* the background job (qi1_start): its state, and its cancel request (qi1_cancel) */
    imagejob::State job;
    qi1_pipe(const std::string& d, const std::string& v, const std::string& t) : dit(d), vae(v), te(t) {}
};

namespace {

/* the job's sampler callback: a cancel request stops the sampling (a throw), else the progress is reported */
void sampler_hook(qi1_pipe_t* pipe, int steps, void (*progress)(int, int, void*), void* user, int i) {
    if (pipe->job.cancel) throw std::runtime_error("cancelled");
    if (progress) progress(i + 1, steps, user);
}

/* the image's options and the sampler: rgb (height * width * 3 bytes) */
void generate_rgb(qi1_pipe_t* pipe, const char* prompt, const char* negative, int height, int width, int steps, float cfg,
                  unsigned long long seed, unsigned char* rgb, void (*progress)(int, int, void*), void* user) {
    const std::string neg = negative ? negative : " ";
    const int gh = height / 16, gw = width / 16;
    std::vector<float> noise((size_t)gh * gw * 64);
    qwenimage::packed_noise(seed, gh, gw, noise.data());
    auto on_step = [&](int i) { sampler_hook(pipe, steps, progress, user, i); };
    std::string why;  /* the reason, when the pipeline says one (a prompt too long for the text encoder) */
    if (!qwenimage::generate(pipe->te, pipe->dit, pipe->vae, pipe->tok, prompt, neg, noise.data(), height, width, steps, cfg, rgb,
                             on_step, &why))
        throw std::runtime_error(why.empty() ? "the image failed" : why);
}

}  // namespace

extern "C" {

qi1_pipe_t* qi1_open(const char* dit_path, const char* vae_path, const char* te_path, const char** vocab, size_t nv,
                     const char** merges, size_t nm) {
    g_error.clear();
    qi1_pipe_t* p = new qi1_pipe(dit_path, vae_path, te_path);
    if (!p->dit.ok() || !p->vae.ok() || !p->te.ok()) {
        g_error = "qwen-image 1: " + std::string(!p->dit.ok() ? p->dit.error() : !p->vae.ok() ? p->vae.error() : p->te.error());
        delete p;
        return nullptr;
    }
    if (!p->dit.register_device() || !p->vae.register_device() || !p->te.register_device()) {
        g_error = "qwen-image 1: the weights' registration failed";
        delete p;
        return nullptr;
    }
    p->tok = tokenizer_create(vocab, nv, merges, nm);
    if (!p->tok) {
        g_error = "qwen-image 1: the tokenizer does not load";
        delete p;
        return nullptr;
    }
    return p;
}

void qi1_close(qi1_pipe_t* pipe) {
    if (!pipe) return;
    if (pipe->job.th.joinable()) pipe->job.th.join();
    if (pipe->tok) tokenizer_free(pipe->tok);
    delete pipe;
}

const char* qi1_last_error(void) { return g_error.c_str(); }

int qi1_generate(qi1_pipe_t* pipe, const char* prompt, const char* negative, int height, int width, int steps, float cfg,
                 unsigned long long seed, unsigned char* rgb, void (*progress)(int step, int steps, void* user), void* user) {
    g_error.clear();
    if (!check_options(pipe, prompt, height, width, steps, cfg)) return -1;
    if (!rgb) {
        g_error = "qwen-image 1: no output";
        return -1;
    }
    try {
        generate_rgb(pipe, prompt, negative, height, width, steps, cfg, seed, rgb, progress, user);
    } catch (const std::exception& e) {
        g_error = std::string("qwen-image 1: ") + e.what();
        return -1;
    }
    return 0;
}

int qi1_start(qi1_pipe_t* pipe, const char* prompt, const char* negative, int height, int width, int steps, float cfg,
              unsigned long long seed) {
    g_error.clear();
    if (!check_options(pipe, prompt, height, width, steps, cfg)) return -1;
    const std::string text(prompt), neg(negative ? negative : " ");
    return imagejob::start(pipe->job, steps, 3, "qwen-image 1: ",
                           [pipe, text, neg, height, width, steps, cfg, seed](std::vector<unsigned char>& rgb, int& w, int& h,
                                                                              void (*progress)(int, int, void*), void* user) {
        w = width;
        h = height;
        rgb.resize((size_t)height * width * 3);
        generate_rgb(pipe, text.c_str(), neg.c_str(), height, width, steps, cfg, seed, rgb.data(), progress, user);
        return std::string();
    });
}

int qi1_cancel(qi1_pipe_t* pipe) {
    if (!pipe) return 0;
    std::lock_guard<std::mutex> lk(pipe->job.mu);
    if (pipe->job.status != 0) return 0;
    pipe->job.cancel = true;
    return 1;
}

int qi1_poll(qi1_pipe_t* pipe, int* step, int* steps, double* seconds) {
    if (!pipe) return 2;
    std::lock_guard<std::mutex> lk(pipe->job.mu);
    if (step) *step = pipe->job.step;
    if (steps) *steps = pipe->job.steps;
    if (seconds) {
        const std::chrono::steady_clock::time_point end = pipe->job.status == 0 ? std::chrono::steady_clock::now() : pipe->job.t1;
        *seconds = pipe->job.status == 2 ? 0.0 : std::chrono::duration<double>(end - pipe->job.t0).count();
    }
    return pipe->job.status;
}

int qi1_take(qi1_pipe_t* pipe, unsigned char** png, size_t* n) {
    if (!pipe || !png || !n) {
        g_error = "qi1_take: no pipeline or output";
        return -1;
    }
    std::lock_guard<std::mutex> lk(pipe->job.mu);
    if (pipe->job.status == -1) {
        g_error = pipe->job.error;
        pipe->job.status = 2;
        return -1;
    }
    if (pipe->job.status != 1) {
        g_error = pipe->job.status == 0 ? "qwen-image 1: the image is not done" : "qwen-image 1: no image";
        return -1;
    }
    unsigned char* out = static_cast<unsigned char*>(std::malloc(pipe->job.png.size() ? pipe->job.png.size() : 1));
    if (!out) {
        g_error = "out of memory";
        return -1;
    }
    std::memcpy(out, pipe->job.png.data(), pipe->job.png.size());
    *png = out;
    *n = pipe->job.png.size();
    pipe->job.png.clear();
    pipe->job.png.shrink_to_fit();
    pipe->job.status = 2;
    return 0;
}

void qi1_free(void* ptr) { std::free(ptr); }

}  // extern "C"
