// MiniMax-H3-Image's text-to-image pipeline (minimax_pipe.h). The text encoder's conditioning is the layer-50 residual of the
// engine's Qwen3 path over the prompt's tokens (the M1 check: tests/mm_te_verify), the sampler is minimax_dit's, the decoder is
// minimax_vae's, and the output follows the pipeline's decode: image = decoded * std + mean (ImageNet's), clamped to [0, 1],
// truncated to 8 bits.
#include "minimax_pipe.h"

#include "inference.h"
#include "inference_internal.h"
#include "minimax_dit.h"
#include "minimax_vae.h"
#include "qwen_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <deque>
#include <mutex>
#include <thread>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int run_generate(mm_pipe_t* p, const char* prompt, int height, int width, unsigned long long seed, unsigned char* rgb,
                        int (*stop)(void* ctx), void* ctx, int fast);

// a job of mm_gen_start: the image on its own thread, its cancel flag, and the log lines its thread writes (mm_note)
struct mm_gen {
    mm_pipe_t* pipe = nullptr;
    std::string prompt;
    int height = 0, width = 0;
    unsigned long long seed = 0;
    int fast = 0;  // the linears of this image: the fast path or the exact one (mm_gen_start)
    std::vector<unsigned char> rgb;
    std::thread th;
    std::atomic<int> state{0};  // 0 running, 1 done, -1 failed, -2 cancelled
    std::atomic<bool> cancel{false};
    std::string error;
    std::mutex mu;
    std::deque<std::pair<std::string, std::string>> logs;
};
static thread_local mm_gen* t_gen = nullptr;

static mm_log_fn g_log_fn = nullptr;
static void* g_log_ctx = nullptr;

void mm_set_log(mm_log_fn fn, void* ctx) {
    g_log_fn = fn;
    g_log_ctx = ctx;
}

void mm_note(const char* event, const char* msg) {
    if (t_gen) {  // a job's thread: its lines are kept for the loop (mm_gen_next_log)
        std::lock_guard<std::mutex> lk(t_gen->mu);
        t_gen->logs.emplace_back(event, msg);
        return;
    }
    if (g_log_fn) {
        g_log_fn(g_log_ctx, event, msg);
        return;
    }
    if (std::getenv("MM_PIPE_DEBUG")) std::fprintf(stderr, "%s %s\n", event, msg);
}

namespace {

std::string g_error;

// phase timing (MM_PIPE_DEBUG set: printed to stderr)
static double phase_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void phase(const char* name, double& t) {
    const double now = phase_now();
    while (*name == ' ') ++name;
    char b[160];
    std::snprintf(b, sizeof b, "%s %.2f s", name, now - t);
    mm_note("phase", b);
    t = now;
}

struct Layer50 {
    std::vector<float>* out;
    int E;
};

// The text the encoder takes at most: the released API's limit (its prompt is truncated to 4096 tokens); the cache holds this many
static const int kMaxPromptTokens = 4096;

// The prompt's hidden state after decoder layer 50 (index 49), one row per token; the prompt verbatim, no special tokens
// (the tokenizer adds none for this model), as the M1 verifier checks against transformers.
std::vector<float> encode_prompt(const char* gguf, const std::string& prompt, int* T_out) {
    double tq = phase_now();
    inference_model* m = inference_load_model(gguf);
    phase("  te load", tq);
    if (!m) throw std::runtime_error(std::string("text encoder: ") + inference_get_last_error());
    struct Free {
        inference_model* m;
        ~Free() { inference_free_model(m); }
    } guard{m};
    if (inference_kv_cache_init(m, kMaxPromptTokens) != 0) throw std::runtime_error(std::string("text encoder kv: ") + inference_get_last_error());
    phase("  te kv init", tq);
    int n = 0;
    int32_t* ids = inference_tokenize(m, prompt.c_str(), &n);
    if (!ids || n <= 0) throw std::runtime_error("text encoder: the prompt does not tokenize");
    std::vector<int> tokens(ids, ids + n);
    delete[] ids;
    if ((int)tokens.size() > kMaxPromptTokens) {  // the released API's limit: the text is truncated to its first tokens
        char b[160];
        std::snprintf(b, sizeof b, "truncated: %d tokens, the first %d are used", (int)tokens.size(), kMaxPromptTokens);
        mm_note("prompt", b);
        tokens.resize(kMaxPromptTokens);
    }
    n = (int)tokens.size();
    phase("  te tokenize", tq);
    {
        char b[64];
        std::snprintf(b, sizeof b, "%d tokens", n);
        mm_note("prompt", b);
    }
    const int E = m->n_embd;
    if (E != 5120) throw std::runtime_error("text encoder: not the Qwen3-VL text width (5120)");
    qwen_model_t* qm = inference_get_qwen_model(m);
    std::vector<float> hid((size_t)n * E);
    Layer50 cap{&hid, E};
    qwen_model_set_layer_callback(qm, [](int l, int pos, const float* x, int width, void* u) {
        Layer50* c = static_cast<Layer50*>(u);
        if (l == 49) std::memcpy(c->out->data() + (size_t)pos * c->E, x, sizeof(float) * (size_t)width);
    }, &cap);
    std::vector<float> logits(m->vocab_size);
    const int rc = qwen_model_prefill(qm, tokens.data(), n, 0, logits.data());
    qwen_model_set_layer_callback(qm, nullptr, nullptr);
    phase("  te prefill", tq);
    if (rc != 0) throw std::runtime_error(std::string("text encoder prefill: ") + inference_get_last_error());
    *T_out = n;
    return hid;
}

// Standard normal values from a seed (a Mersenne twister and Box-Muller: not torch's sequence)
void seeded_normal(unsigned long long seed, size_t n, std::vector<float>& out) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    out.resize(n);
    for (size_t i = 0; i < n; i += 2) {
        const double r = std::sqrt(-2.0 * std::log(1.0 - u(rng))), t = 2.0 * M_PI * u(rng);
        out[i] = (float)(r * std::cos(t));
        if (i + 1 < n) out[i + 1] = (float)(r * std::sin(t));
    }
}

}  // namespace

// The prompts' conditioning (the text encoder's layer-50 rows), kept for the last few prompts: a repeated prompt skips the
// encoder's load (its 65 GB of weights, ~15 s from storage), which is the whole cost of the encoder's step for a prompt.
struct PromptEmbedding {
    std::vector<float> h;
    int T = 0;
};
constexpr size_t kPromptCacheSize = 32;

struct mm_pipe {
    std::string text, dit, pdd, vae;
    std::map<std::string, PromptEmbedding> cache;
    std::deque<std::string> cache_order;  // oldest first
    mmdit_t* dit_h = nullptr;             // the DiT, open between images (mm_release, or a new prompt's encoder, closes it)
};

mm_pipe_t* mm_open(const char* text_gguf, const char* dit_gguf, const char* pdd_gguf, const char* vae_gguf) {
    try {
        if (!text_gguf || !dit_gguf || !pdd_gguf || !vae_gguf) throw std::runtime_error("mm_open: a path is missing");
        std::unique_ptr<mm_pipe> p(new mm_pipe{text_gguf, dit_gguf, pdd_gguf, vae_gguf});
        return p.release();
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}

static void release_dit(mm_pipe_t* p) {
    if (!p->dit_h) return;
    mmdit_close(p->dit_h);
    p->dit_h = nullptr;
}

void mm_close(mm_pipe_t* pipe) {
    if (pipe) release_dit(pipe);
    delete pipe;
}

void mm_release(mm_pipe_t* pipe) {
    if (pipe) release_dit(pipe);
}

const char* mm_last_error(void) { return g_error.c_str(); }

// ---- the jobs: the image on its own thread (mm_gen_start); the thread's log lines wait for mm_gen_next_log
static int gen_stop(void* ctx) { return static_cast<mm_gen*>(ctx)->cancel.load() ? 1 : 0; }

static void gen_main(mm_gen* g) {
    t_gen = g;
    const int rc = run_generate(g->pipe, g->prompt.c_str(), g->height, g->width, g->seed, g->rgb.data(), gen_stop, g, g->fast);
    if (rc == 0) {
        g->state = 1;
    } else if (rc == -2) {
        g->state = -2;
    } else {
        g->error = g_error;
        g->state = -1;
    }
    t_gen = nullptr;
}

mm_gen_t* mm_gen_start(mm_pipe_t* pipe, const char* prompt, int height, int width, unsigned long long seed, int fast) {
    if (!pipe || !prompt || height <= 0 || width <= 0 || height % 32 || width % 32) {
        g_error = "mm_gen_start: bad arguments (height and width: multiples of 32)";
        return nullptr;
    }
    mm_gen* g = new mm_gen;
    g->pipe = pipe;
    g->prompt = prompt;
    g->height = height;
    g->width = width;
    g->seed = seed;
    g->fast = fast ? 1 : 0;
    g->rgb.resize((size_t)3 * height * width);
    g->th = std::thread(gen_main, g);
    return g;
}

int mm_gen_poll(mm_gen_t* g) { return g->state.load(); }

int mm_gen_take(mm_gen_t* g, unsigned char* rgb) {
    if (g->state.load() != 1) {
        g_error = "mm_gen_take: the image is not done";
        return -1;
    }
    std::memcpy(rgb, g->rgb.data(), g->rgb.size());
    return 0;
}

void mm_gen_cancel(mm_gen_t* g) { g->cancel = true; }

const char* mm_gen_error(mm_gen_t* g) { return g->error.c_str(); }

int mm_gen_next_log(mm_gen_t* g, char* event, size_t ecap, char* msg, size_t mcap) {
    std::lock_guard<std::mutex> lk(g->mu);
    if (g->logs.empty()) return 0;
    std::snprintf(event, ecap, "%s", g->logs.front().first.c_str());
    std::snprintf(msg, mcap, "%s", g->logs.front().second.c_str());
    g->logs.pop_front();
    return 1;
}

void mm_gen_free(mm_gen_t* g) {
    if (!g) return;
    g->cancel = true;
    if (g->th.joinable()) g->th.join();
    delete g;
}

// The canvas the released pipeline generates on (get_image_canvas_size): a request below 2048 x 2048 pixels is generated on a
// canvas scaled up to that area at the same aspect ratio, each side rounded to a multiple of 32; the result is then resized back (Lanczos, below).
void canvas_size(int height, int width, int* ch, int* cw) {
    const double scale = std::fmax(1.0, std::sqrt(2048.0 * 2048.0 / ((double)width * height)));
    *ch = std::fmax(32.0, std::nearbyint(height * scale / 32.0) * 32.0);
    *cw = std::fmax(32.0, std::nearbyint(width * scale / 32.0) * 32.0);
}

// Lanczos resize of 8-bit RGB, as the released pipeline does it: diffusers' VaeImageProcessor.resize, which is PIL's
// Image.resize with LANCZOS (the filter's support scales with the reduction; a horizontal pass, then a vertical pass, each
// rounded to 8 bits). Measured against the released 256 px fox: largest difference 1 level (area averaging: 26).
namespace {
double lanczos3(double x) {
    x = std::fabs(x);
    if (x >= 3.0) return 0.0;
    if (x < 1e-12) return 1.0;
    const double px = M_PI * x, px3 = px / 3.0;
    return std::sin(px) / px * std::sin(px3) / px3;
}

// The taps of one output position: the first source index, and normalized weights
struct Taps {
    int first;
    std::vector<double> w;
};

std::vector<Taps> lanczos_taps(int in, int out) {
    const double scale = (double)in / out, fscale = std::fmax(1.0, scale), support = 3.0 * fscale;
    std::vector<Taps> taps(out);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        const int lo = std::max(0, (int)(center - support + 0.5)), hi = std::min(in, (int)(center + support + 0.5));
        taps[o].first = lo;
        double sum = 0;
        for (int i = lo; i < hi; ++i) {
            const double wt = lanczos3((i - center + 0.5) / fscale);
            taps[o].w.push_back(wt);
            sum += wt;
        }
        for (double& wt : taps[o].w) wt /= sum;
    }
    return taps;
}

unsigned char clip8(double v) { return (unsigned char)std::fmin(255.0, std::fmax(0.0, std::nearbyint(v))); }
}  // namespace

void resize_lanczos(const unsigned char* src, int sh, int sw, unsigned char* dst, int dh, int dw) {
    const std::vector<Taps> tx = lanczos_taps(sw, dw), ty = lanczos_taps(sh, dh);
    // horizontal pass: sh rows of dw pixels (8 bits, as PIL keeps it)
    std::vector<unsigned char> mid((size_t)sh * dw * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c) {
                double acc = 0;
                for (size_t k = 0; k < tx[x].w.size(); ++k)
                    acc += tx[x].w[k] * src[((size_t)y * sw + tx[x].first + k) * 3 + c];
                mid[((size_t)y * dw + x) * 3 + c] = clip8(acc);
            }
    // vertical pass
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c) {
                double acc = 0;
                for (size_t k = 0; k < ty[y].w.size(); ++k)
                    acc += ty[y].w[k] * mid[((size_t)(ty[y].first + k) * dw + x) * 3 + c];
                dst[((size_t)y * dw + x) * 3 + c] = clip8(acc);
            }
}

int mm_generate(mm_pipe_t* p, const char* prompt, int height, int width, unsigned long long seed, unsigned char* rgb, int fast) {
    return run_generate(p, prompt, height, width, seed, rgb, nullptr, nullptr, fast);
}

// the body of mm_generate and of a job: stop(ctx) is asked before each step and before the decoder (nonzero: stopped, -2)
static int run_generate(mm_pipe_t* p, const char* prompt, int height, int width, unsigned long long seed, unsigned char* rgb,
                        int (*stop)(void* ctx), void* ctx, int fast) {
    if (!p || !prompt || !rgb || height <= 0 || width <= 0 || height % 32 || width % 32) {
        g_error = "mm_generate: bad arguments (height and width: multiples of 32)";
        return -1;
    }
    try {
        int canvas_h = 0, canvas_w = 0;
        canvas_size(height, width, &canvas_h, &canvas_w);
        const int h = canvas_h / 16, w = canvas_w / 16;  // the latent grid (16 px per cell)
        // 1. the prompt's conditioning, then the encoder is released (it and the DiT are not resident together)
        double tp = phase_now();
        int T = 0;
        std::vector<float> text;
        const auto hit = p->cache.find(prompt);
        if (hit != p->cache.end()) {
            text = hit->second.h;
            T = hit->second.T;
            phase("text (cached)", tp);
        } else {
            release_dit(p);  // the encoder and the DiT are not resident together (the memory)
            text = encode_prompt(p->text.c_str(), prompt, &T);
            phase("text encoder", tp);
            if (p->cache_order.size() >= kPromptCacheSize) {
                p->cache.erase(p->cache_order.front());
                p->cache_order.pop_front();
            }
            p->cache[prompt] = PromptEmbedding{text, T};
            p->cache_order.push_back(prompt);
        }
        // 2. the initial noise and the six-step sampler
        std::vector<float> noise, lat((size_t)24 * h * w);
        seeded_normal(seed, (size_t)24 * h * w, noise);
        {
            // the DiT stays open for the next image: opened here only when it is not (a prompt of the cache, the same DiT)
            if (!p->dit_h) {
                p->dit_h = mmdit_open(p->dit.c_str(), p->pdd.c_str());
                phase("dit open", tp);
            } else {
                phase("dit kept open", tp);
            }
            if (!p->dit_h) throw std::runtime_error(std::string("dit: ") + mmdit_last_error());
            const int rc = mmdit_sample_stop(p->dit_h, text.data(), T, noise.data(), h, w, lat.data(), stop, ctx, fast);
            const std::string err = rc != 0 ? mmdit_last_error() : "";
            phase("sampler", tp);
            if (rc == -2) return -2;  // stopped
            if (rc != 0) throw std::runtime_error("sampler: " + err);
        }
        if (stop && stop(ctx)) return -2;
        // 3. the VAE decoder (the latents' normalization is applied inside), then the pixels
        std::vector<float> planes((size_t)3 * canvas_h * canvas_w);
        {
            mmvae_t* vae = mmvae_open(p->vae.c_str());
            phase("vae open", tp);
            if (!vae) throw std::runtime_error(std::string("vae: ") + mmvae_last_error());
            const int rc = mmvae_decode(vae, lat.data(), h, w, planes.data());
            const std::string err = rc != 0 ? mmvae_last_error() : "";
            mmvae_close(vae);
            phase("vae decode", tp);
            if (rc != 0) throw std::runtime_error("vae: " + err);
        }
        // the pipeline's output: decoded * std + mean (ImageNet's), clamped to [0, 1], truncated to 8 bits on the canvas, then
        // resized back to the requested size
        static const float kMean[3] = {0.485f, 0.456f, 0.406f}, kStd[3] = {0.229f, 0.224f, 0.225f};
        std::vector<unsigned char> canvas((size_t)canvas_h * canvas_w * 3);
        for (int y = 0; y < canvas_h; ++y)
            for (int x = 0; x < canvas_w; ++x)
                for (int c = 0; c < 3; ++c) {
                    float v = planes[((size_t)c * canvas_h + y) * canvas_w + x] * kStd[c] + kMean[c];
                    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                    canvas[((size_t)y * canvas_w + x) * 3 + c] = (unsigned char)(v * 255.0f);
                }
        if (canvas_h == height && canvas_w == width) std::memcpy(rgb, canvas.data(), canvas.size());
        else resize_lanczos(canvas.data(), canvas_h, canvas_w, rgb, height, width);
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return -1;
    }
}
