/* FLUX.2 klein 4B's text to image on the host side (flux2_api.h): the chat template and the tokenizer, then the device path. */
#include "flux2_api.h"

#include "flux2_pipe.h"
#include "tokenizer.h"
#include "torch_randn.h"
#include "zimage_text.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string g_error;

/* the Qwen3 chat template of one user turn with thinking disabled (diffusers' Flux2KleinPipeline, enable_thinking=False):
 * <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n  (the markers and the think tags are special ids) */
const int kImStart = 151644, kImEnd = 151645, kThinkOpen = 151667, kThinkClose = 151668;
const int kLayers[3] = {9, 18, 27};  /* the hidden states of the text stage (flux2_text: the three stacked) */
const int kTextDim = 7680;           /* 3 x 2560 */

}  // namespace

struct f2_pipe {
    zimage::SafeTensors dit, vae, te;
    tokenizer_t* tok = nullptr;
    f2_pipe(const std::string& d, const std::string& v, const std::string& t) : dit(d), vae(v), te(t) {}
};

extern "C" {

f2_pipe_t* f2_open(const char* dit_path, const char* vae_path, const char* te_path, const char** vocab, size_t nv, const char** merges,
                   size_t nm) {
    g_error.clear();
    f2_pipe_t* p = new f2_pipe(dit_path, vae_path, te_path);
    if (!p->dit.ok() || !p->vae.ok() || !p->te.ok()) {
        g_error = "flux2: " + std::string(!p->dit.ok() ? p->dit.error() : !p->vae.ok() ? p->vae.error() : p->te.error());
        delete p;
        return nullptr;
    }
    if (!p->dit.register_device() || !p->vae.register_device() || !p->te.register_device()) {
        g_error = "flux2: the weights' registration failed";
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

/* the pipeline with the noise given: the text stage, the sampler, the decode, the 8-bit pixels (rgb: height x width x 3) */
int run(f2_pipe_t* pipe, const char* prompt, int height, int width, int steps, const float* noise, unsigned char* rgb) {
    try {
        if (!pipe || !prompt || !noise || !rgb) throw std::runtime_error("a pipeline, a prompt, a noise and an output are needed");
        if (height < 64 || width < 64 || height > 2048 || width > 2048 || height % 16 || width % 16 || steps < 1)
            throw std::runtime_error("the size must be multiples of 16 from 64 to 2048, and the steps at least 1");
        const std::vector<int> ids = prompt_ids(pipe, prompt);
        const int L = (int)ids.size();
        std::vector<float> text((size_t)L * kTextDim);
        if (!zimage::dev_text_encode_stack(pipe->te, ids.data(), L, kLayers, 3, text.data()))
            throw std::runtime_error("the text encoder failed");
        const int gh = height / 16, gw = width / 16;
        std::vector<float> pix((size_t)3 * height * width);
        if (!flux2::dev_generate(pipe->dit, pipe->vae, text.data(), L, noise, gh, gw, steps, nullptr, pix.data()))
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
        g_error = std::string("flux2: ") + e.what();
        return -1;
    }
    return 0;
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

}  // extern "C"
