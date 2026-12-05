/* FLUX.2 dev's text to image on the host side (flux2_dev_api.h): the chat template and the tokenizer, then the device path. */
#include "flux2_dev_api.h"

#include "flux2_pipe.h"
#include "flux2_prompt.h"
#include "flux2_text.h"
#include "tokenizer.h"
#include "torch_randn.h"
#include "zimage_dit.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string g_error;

/* the sizes the sampler takes: multiples of 16 from 64 to 2048 */
bool size_ok(int height, int width) {
    return height >= 64 && width >= 64 && height <= 2048 && width <= 2048 && height % 16 == 0 && width % 16 == 0;
}

}  // namespace

struct f2dev {
    zimage::SafeTensors dit, vae, text;
    tokenizer_t* tok = nullptr;
    int text_dim = 0;  /* the text stage's row width (its three taps) = the transformer's text input */
    f2dev(const std::string& d, const std::string& v, const std::string& t) : dit(d), vae(v), text(t) {}
    ~f2dev() {
        if (tok) tokenizer_free(tok);
    }
    f2dev(const f2dev&) = delete;
    f2dev& operator=(const f2dev&) = delete;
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
    if (!d->text.register_device()) {
        g_error = "flux2 dev: the text encoder's registration failed";
        return nullptr;
    }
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

}  // extern "C"

namespace {

/* the pipeline with the noise given: the text stage (512 tokens, padded), the sampler, the decode, the 8-bit pixels (rgb: height x
 * width x 3) */
int run(f2dev_t* dev, const char* prompt, int height, int width, int steps, float guidance, const float* noise, unsigned char* rgb) {
    try {
        if (!dev || !prompt || !noise || !rgb) throw std::runtime_error("a pipeline, a prompt, a noise and an output are needed");
        if (!size_ok(height, width) || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        if (!std::isfinite(guidance)) throw std::runtime_error("the guidance must be a finite number");
        const int T = flux2::kDevMaxTokens;
        std::vector<int> ids(T);
        const int n_real = flux2::dev_prompt_ids(dev->tok, prompt, T, ids.data());
        if (n_real < 0) throw std::runtime_error("the prompt does not tokenize");
        std::vector<float> text((size_t)T * dev->text_dim);
        const auto t_text = std::chrono::steady_clock::now();
        if (!flux2::dev_mistral_stack(dev->text, ids.data(), T, n_real, text.data(), false))
            throw std::runtime_error("the text encoder failed");
        fprintf(stderr, "flux2: text stage, %d tokens, %.1f s\n", n_real,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_text).count());
        const int gh = height / 16, gw = width / 16;
        std::vector<float> pix((size_t)3 * height * width);
        if (!flux2::dev_generate(dev->dit, dev->vae, text.data(), T, noise, gh, gw, steps, nullptr, pix.data(), false, guidance))
            throw std::runtime_error("the sampler or the decoder failed");
        /* [-1, 1] floats (channel-major) to 8-bit HWC, rounded and clamped */
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c) {
                    const float v = (pix[((size_t)c * height + y) * width + x] + 1.0f) * 127.5f;
                    const long q = std::lrint(v);
                    rgb[((size_t)y * width + x) * 3 + c] = (unsigned char)(q < 0 ? 0 : q > 255 ? 255 : q);
                }
    } catch (const std::exception& e) {
        g_error = std::string("flux2 dev: ") + e.what();
        return -1;
    }
    return 0;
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

}  // extern "C"
