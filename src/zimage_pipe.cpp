/* Z-Image-Turbo's text to image (zimage_pipe.h): the chat template and the tokenizer on the host (the prompt's ids are the only
 * host work besides the noise), then the device path: the text encoder, the 8-step sampler, the VAE decoder. */
#include "zimage_pipe.h"

#include "torch_randn.h"

#include "tokenizer.h"
#include "zimage_dit.h"
#include "zimage_text.h"
#include "zimage_vae.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

/* the Qwen3 chat template for one user turn with thinking enabled (the pipeline's encode_prompt):
 * <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n  (the markers are special ids; the rest is encoded as text) */
constexpr int kImStart = 151644;
constexpr int kImEnd = 151645;
constexpr int kSteps = 8;
constexpr float kShift = 3.0f;

}  // namespace

struct zi_pipe {
    zimage::SafeTensors dit, vae, te;
    tokenizer_t* tok = nullptr;
    zi_pipe(const std::string& d, const std::string& v, const std::string& t) : dit(d), vae(v), te(t) {}
};

/* a generator (zi_gen_t): the sampler's state between its steps */
struct zi_gen {
    zi_pipe_t* pipe = nullptr;
    int height = 0, width = 0, steps = 0, L = 0, done = 0;
    std::vector<float> cap;  /* the prompt's text stack [L][2560] */
    std::vector<float> x;    /* the latent [16][height / 8][width / 8]: the sampler's state, then the decoder's input */
    std::vector<float> vel;  /* the DiT's output for the step */
    std::vector<double> sig; /* the sigmas: steps + 1 (the last is 0) */
    /* the pieces (zi_gen_part): the DiT pass of the step begun, the decode begun, its output once decoded */
    std::unique_ptr<zimage::DitPass> pass;
    std::unique_ptr<zimage::VaeDecode> dec;
    std::vector<float> pix;  /* [3][height][width] in [-1, 1] */
    bool decoded = false;
};

extern "C" {

zi_pipe_t* zi_open(const char* dit_path, const char* vae_path, const char* te_path, const char** vocab, size_t nv,
                   const char** merges, size_t nm) {
    g_error.clear();
    zi_pipe_t* p = new zi_pipe(dit_path, vae_path, te_path);
    if (!p->dit.ok() || !p->vae.ok() || !p->te.ok()) {
        g_error = "zimage: " + std::string(!p->dit.ok() ? p->dit.error() : !p->vae.ok() ? p->vae.error() : p->te.error());
        delete p;
        return nullptr;
    }
    if (!p->dit.register_device() || !p->vae.register_device() || !p->te.register_device()) {
        g_error = "zimage: the weights' registration failed";
        delete p;
        return nullptr;
    }
    p->tok = tokenizer_create(vocab, nv, merges, nm);
    if (!p->tok) {
        g_error = "zimage: the tokenizer does not load";
        delete p;
        return nullptr;
    }
    return p;
}

void zi_close(zi_pipe_t* pipe) {
    if (!pipe) return;
    if (pipe->tok) tokenizer_free(pipe->tok);
    delete pipe;
}

const char* zi_last_error(void) { return g_error.c_str(); }

}  // extern "C"

namespace {

/* the prompt's ids: <|im_start|> user\n + prompt + <|im_end|> \n <|im_start|> assistant\n (the markers as special ids); throws */
std::vector<int> prompt_ids(zi_pipe_t* pipe, const char* prompt) {
    std::vector<int> ids;
    auto enc = [&](const std::string& text) {
        std::vector<int> buf(text.size() + 8);
        int n = tokenizer_encode(pipe->tok, text.c_str(), buf.data(), (int)buf.size());
        if (n < 0) throw std::runtime_error("the prompt does not tokenize");
        ids.insert(ids.end(), buf.begin(), buf.begin() + n);
    };
    ids.push_back(kImStart);
    enc("user\n" + std::string(prompt));
    ids.push_back(kImEnd);
    enc("\n");
    ids.push_back(kImStart);
    enc("assistant\n");
    return ids;
}

/* the text stage and the sampler's state, from the start noise (the latent [16][height / 8][width / 8]); throws */
zi_gen* gen_begin(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise) {
    std::unique_ptr<zi_gen> g(new zi_gen);
    g->pipe = pipe;
    g->height = height;
    g->width = width;
    g->steps = steps;
    const std::vector<int> ids = prompt_ids(pipe, prompt);
    g->L = (int)ids.size();
    g->cap.resize((size_t)g->L * 2560);
    if (!zimage::dev_text_encode(pipe->te, ids.data(), g->L, g->cap.data())) throw std::runtime_error("the text encoder failed");
    /* the sigmas: linspace(1, 1/steps, steps), shifted (shift * s / (1 + (shift - 1) s)), then 0 (as zimage::dev_sample) */
    g->sig.assign((size_t)steps + 1, 0.0);
    for (int i = 0; i < steps; ++i) {
        const double s0 = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1);
        g->sig[i] = kShift * s0 / (1.0 + (kShift - 1.0) * s0);
    }
    const size_t nlat = (size_t)16 * (height / 8) * (width / 8);
    g->x.assign(noise, noise + nlat);
    g->vel.assign(nlat, 0.0f);
    return g.release();
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/* about ms milliseconds of the next sampler step (at least one block): the DiT at sigma (the model's timestep is 1 - sigma), begun or
 * resumed, then at its end the Euler update; true when the step ended; throws */
bool gen_part(zi_gen* g, double ms) {
    if (g->done >= g->steps) throw std::runtime_error("every step has run");
    const auto t0 = std::chrono::steady_clock::now();
    const int i = g->done;
    if (!g->pass) {
        g->pass = zimage::DitPass::begin(g->pipe->dit, g->x.data(), g->cap.data(), g->L, (float)(1.0 - g->sig[i]), g->height / 16,
                                         g->width / 16);
        if (!g->pass) throw std::runtime_error("the sampler failed");
    }
    do {
        if (!g->pass->run(1)) {
            g->pass.reset();
            throw std::runtime_error("the sampler failed");
        }
    } while (g->pass->done() < g->pass->blocks() && ms_since(t0) < ms);
    if (g->pass->done() < g->pass->blocks()) return false;
    const bool ok = g->pass->finish(g->vel.data());
    g->pass.reset();  /* (its buffers go) */
    if (!ok) throw std::runtime_error("the sampler failed");
    const float dt = (float)(g->sig[i + 1] - g->sig[i]);
    for (size_t k = 0; k < g->x.size(); ++k) g->x[k] += dt * (-g->vel[k]);  /* the pipeline negates the output */
    ++g->done;
    return true;
}

/* the next sampler step (or the rest of the one a piece began); throws */
void gen_step(zi_gen* g) { gen_part(g, HUGE_VAL); }

/* about ms milliseconds of the VAE decoder (at least one stage) once every step has run, into g->pix; true when decoded; throws */
bool gen_decode_part(zi_gen* g, double ms) {
    if (g->decoded) return true;
    if (g->done < g->steps) throw std::runtime_error("the steps have not all run");
    const auto t0 = std::chrono::steady_clock::now();
    if (!g->dec) {
        const int LH = 2 * (g->height / 16), LW = 2 * (g->width / 16);
        /* ZI_DUMP_LATENT=path: the sampler's latent [16][LH][LW] (float32, before the VAE) for a comparison with ComfyUI's */
        if (const char* dump = std::getenv("ZI_DUMP_LATENT")) {
            if (FILE* df = std::fopen(dump, "wb")) {
                std::fwrite(g->x.data(), sizeof(float), g->x.size(), df);
                std::fclose(df);
            }
        }
        g->dec = zimage::VaeDecode::begin(g->pipe->vae, g->x.data(), LH, LW);
        if (!g->dec) throw std::runtime_error("the decoder failed");
    }
    do {  /* (a call ends with the decode's output, so a stage is left here) */
        if (!g->dec->run(1)) {
            g->dec.reset();
            throw std::runtime_error("the decoder failed");
        }
    } while (g->dec->done() < g->dec->stages() && ms_since(t0) < ms);
    if (g->dec->done() < g->dec->stages()) return false;
    g->pix.assign((size_t)3 * g->height * g->width, 0.0f);
    const bool ok = g->dec->finish(g->pix.data());
    g->dec.reset();
    if (!ok) throw std::runtime_error("the decoder failed");
    g->decoded = true;
    return true;
}

/* the VAE decoder and the 8-bit RGB (height * width * 3, channel-last); throws */
void gen_finish(zi_gen* g, unsigned char* rgb) {
    if (g->done < g->steps) throw std::runtime_error("the steps have not all run");
    const int height = g->height, width = g->width;
    gen_decode_part(g, HUGE_VAL);  /* (the whole decode, or the rest of the one a piece began) */
    const std::vector<float>& pix = g->pix;
    /* [-1, 1] floats (channel-major) to 8-bit HWC, rounded and clamped */
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = (pix[((size_t)c * height + y) * width + x] + 1.0f) * 127.5f;
                int q = (int)std::lrint(v);
                rgb[((size_t)y * width + x) * 3 + c] = (unsigned char)(q < 0 ? 0 : q > 255 ? 255 : q);
            }
}

/* the whole pipeline from the start noise (the latent [16][H/8][W/8]: the reference's noise in the checks) */
int run(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise_in, unsigned char* rgb) {
    try {
        std::unique_ptr<zi_gen> g(gen_begin(pipe, prompt, height, width, steps, noise_in));
        while (g->done < g->steps) gen_step(g.get());
        gen_finish(g.get(), rgb);
    } catch (const std::exception& e) {
        g_error = std::string("zimage: ") + e.what();
        return -1;
    }
    return 0;
}

}  // namespace

extern "C" {

int zi_generate_steps(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed, unsigned char* rgb) {
    g_error.clear();
    if (!pipe || !prompt || !rgb) { g_error = "zimage: a pipeline, a prompt and an output are needed"; return -1; }
    if (height < 64 || width < 64 || height % 16 || width % 16) { g_error = "zimage: height and width: multiples of 16 from 64"; return -1; }
    if (steps < 1 || steps > 50) { g_error = "zimage: steps 1 to 50"; return -1; }
    std::vector<float> noise((size_t)16 * (height / 8) * (width / 8));
    torch_randn(seed, noise.data(), noise.size());  /* torch.randn after manual_seed(seed): ComfyUI's noise for the seed */
    return run(pipe, prompt, height, width, steps, noise.data(), rgb);
}

int zi_generate_noise_steps(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb) {
    g_error.clear();
    if (!pipe || !prompt || !noise || !rgb) { g_error = "zimage: a pipeline, a prompt, a noise and an output are needed"; return -1; }
    if (height < 64 || width < 64 || height % 16 || width % 16) { g_error = "zimage: height and width: multiples of 16 from 64"; return -1; }
    if (steps < 1 || steps > 50) { g_error = "zimage: steps 1 to 50"; return -1; }
    return run(pipe, prompt, height, width, steps, noise, rgb);
}

int zi_generate(zi_pipe_t* pipe, const char* prompt, int height, int width, unsigned long long seed, unsigned char* rgb) {
    return zi_generate_steps(pipe, prompt, height, width, kSteps, seed, rgb);
}

int zi_generate_with_noise(zi_pipe_t* pipe, const char* prompt, const float* noise, unsigned char* rgb) {
    g_error.clear();
    if (!pipe || !prompt || !noise || !rgb) { g_error = "zimage: a pipeline, a prompt, a noise and an output are needed"; return -1; }
    return run(pipe, prompt, 256, 256, kSteps, noise, rgb);
}

zi_gen_t* zi_gen_begin(zi_pipe_t* pipe, const char* prompt, int height, int width, int steps, unsigned long long seed) {
    g_error.clear();
    if (!pipe || !prompt) { g_error = "zimage: a pipeline and a prompt are needed"; return nullptr; }
    if (height < 64 || width < 64 || height % 16 || width % 16) { g_error = "zimage: height and width: multiples of 16 from 64"; return nullptr; }
    if (steps < 1 || steps > 50) { g_error = "zimage: steps 1 to 50"; return nullptr; }
    try {
        std::vector<float> noise((size_t)16 * (height / 8) * (width / 8));
        torch_randn(seed, noise.data(), noise.size());
        return gen_begin(pipe, prompt, height, width, steps, noise.data());
    } catch (const std::exception& e) {
        g_error = std::string("zimage: ") + e.what();
        return nullptr;
    }
}

int zi_gen_steps(const zi_gen_t* g) { return g->steps; }

int zi_gen_done(const zi_gen_t* g) { return g->done; }

int zi_gen_step(zi_gen_t* g) {
    try {
        gen_step(g);
    } catch (const std::exception& e) {
        g_error = std::string("zimage: ") + e.what();
        return -1;
    }
    return 0;
}

int zi_gen_finish(zi_gen_t* g, unsigned char* rgb) {
    try {
        gen_finish(g, rgb);
    } catch (const std::exception& e) {
        g_error = std::string("zimage: ") + e.what();
        return -1;
    }
    return 0;
}

int zi_gen_part(zi_gen_t* g, double ms) {
    if (!g) {
        g_error = "zimage: a generator is needed";
        return -1;
    }
    try {
        if (g->done < g->steps) {
            gen_part(g, ms);
            return 0;
        }
        return gen_decode_part(g, ms) ? 1 : 0;
    } catch (const std::exception& e) {
        g_error = std::string("zimage: ") + e.what();
        return -1;
    }
}

double zi_gen_progress(const zi_gen_t* g) {
    if (!g) return 0.0;
    if (g->decoded) return g->steps + 1.0;
    if (g->done < g->steps) return g->done + (g->pass ? (double)g->pass->done() / (g->pass->blocks() + 1) : 0.0);
    return g->steps + (g->dec ? (double)g->dec->done() / (g->dec->stages() + 1) : 0.0);
}

void zi_gen_free(zi_gen_t* g) { delete g; }

}  // extern "C"
