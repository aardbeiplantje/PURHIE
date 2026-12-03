// FLUX.2 klein's C API (flux2_api.h) on the engine against the oracle files: the prompt's token ids (exact, against the oracle's ids for
// the same prompt), the seeded noise (torch_randn after manual_seed(0) against the oracle's noise), and the four-step 8-bit image against
// the oracle's image (quantised the same way; the criterion is the sampler's measured floor: RMS 10 levels for four steps).
// Usage: flux2_api_verify [REF] [TOKENIZER] [DIT] [VAE] [TE]
//   REF        the 256 x 256 sampler reference (noise.f32, image.f32, meta.txt; default /data/flux2-klein-ref/gen-256)
//   TOKENIZER  the klein tokenizer's vocab.txt and merges.txt (default /data/flux2-klein-4b/tokenizer)
// The prompt is the text stage's (text-b: "a red lego minifigure holding a sign that says HELLO"); its ids are /data/flux2-klein-ref/text-b.
// Run from build/co (the kernels).
#include "flux2_api.h"
#include "torch_randn.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

template <typename T>
static bool read_all(const std::string& path, std::vector<T>& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const size_t bytes = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    v.resize(bytes / sizeof(T));
    return (bool)f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
}

static std::vector<std::string> lines(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<std::string> v;
    std::string s;
    while (std::getline(f, s)) {
        if (!s.empty() && s.back() == '\r') s.pop_back();
        v.push_back(s);
    }
    return v;
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-klein-ref/gen-256";
    const std::string tok = argc > 2 ? argv[2] : "/data/flux2-klein-4b/tokenizer";
    const std::string dit = argc > 3 ? argv[3] : "/data/flux2-klein-4b/transformer.safetensors";
    const std::string vae = argc > 4 ? argv[4] : "/comfyui/vae/flux2-vae.safetensors";
    const std::string te = argc > 5 ? argv[5] : "/comfyui/text_encoders/qwen_3_4b.safetensors";
    const char* prompt = "a red lego minifigure holding a sign that says HELLO";
    int fails = 0;

    std::vector<std::string> vocab_s = lines(tok + "/vocab.txt"), merges_s = lines(tok + "/merges.txt");
    std::vector<const char*> vocab, merges;
    for (const auto& s : vocab_s) vocab.push_back(s.c_str());
    for (const auto& s : merges_s) merges.push_back(s.c_str());
    f2_text_t* text = f2_text_open(te.c_str());
    if (!text) {
        printf("[FAIL] f2_text_open: %s\n", f2_last_error());
        return 1;
    }
    f2_pipe_t* p = f2_open(dit.c_str(), vae.c_str(), text, vocab.data(), vocab.size(), merges.data(), merges.size(), 0);
    if (!p) {
        printf("[FAIL] f2_open: %s\n", f2_last_error());
        f2_text_close(text);
        return 1;
    }

    /* 1. the prompt's ids against the oracle's (the Qwen3 chat template, thinking disabled) */
    std::vector<int32_t> want_ids;
    read_all("/data/flux2-klein-ref/text-b/ids.i32", want_ids);
    std::vector<int> ids(256);
    const int n = f2_prompt_ids(p, prompt, ids.data(), (int)ids.size());
    bool same = n == (int)want_ids.size();
    for (int i = 0; same && i < n; ++i) same = ids[(size_t)i] == want_ids[(size_t)i];
    printf("[%s] the prompt's ids: %d tokens, %s the oracle's\n", same ? "PASS" : "FAIL", n, same ? "identical to" : "differ from");
    fails += !same;

    /* 2. the seeded noise against the oracle's noise (torch.randn after manual_seed(0), [128][16][16]) */
    std::vector<float> noise_want;
    read_all(ref + "/noise.f32", noise_want);
    std::vector<float> noise(noise_want.size());
    torch_randn(0, noise.data(), noise.size());
    double worst = 0;
    for (size_t i = 0; i < noise.size(); ++i) worst = std::max(worst, (double)std::fabs(noise[i] - noise_want[i]));
    const bool noise_ok = !noise_want.empty() && worst < 1e-5;
    printf("[%s] the seed's noise: max difference %.3g from the oracle's torch.randn\n", noise_ok ? "PASS" : "FAIL", worst);
    fails += !noise_ok;

    /* 3. the four-step image against the oracle's (8-bit, the same quantisation) */
    std::vector<float> image_want;
    read_all(ref + "/image.f32", image_want);
    const int H = 256, W = 256;
    std::vector<unsigned char> rgb((size_t)H * W * 3);
    if (image_want.size() != (size_t)3 * H * W || f2_generate_noise_steps(p, prompt, H, W, 4, noise_want.data(), rgb.data()) != 0) {
        printf("[FAIL] the generation: %s\n", f2_last_error());
        f2_close(p);
        return 1;
    }
    double sq = 0;
    int worst_level = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = image_want[((size_t)c * H + y) * W + x];
                const int want = (int)std::lrint(std::fmin(255.0f, std::fmax(0.0f, (v + 1.0f) * 127.5f)));
                const int got = rgb[((size_t)y * W + x) * 3 + c];
                const int d = std::abs(got - want);
                worst_level = std::max(worst_level, d);
                sq += (double)d * d;
            }
    const double rms_levels = std::sqrt(sq / (3.0 * H * W));
    const bool image_ok = rms_levels < 10.0;
    printf("[%s] the four-step image: RMS %.1f levels from the oracle's (worst %d; the sampler's floor, see flux2_generate_verify)\n",
           image_ok ? "PASS" : "FAIL", rms_levels, worst_level);
    fails += !image_ok;

    /* 4. the seeded path is the same generation as the noise path with that noise */
    std::vector<unsigned char> rgb_seed((size_t)H * W * 3);
    /* the engine's own seed-0 noise (the bytes torch_randn draws) through the noise path, against the seeded path */
    std::vector<unsigned char> rgb_noise((size_t)H * W * 3);
    const bool seeded_ok = f2_generate_steps(p, prompt, H, W, 4, 0, rgb_seed.data()) == 0 &&
                           f2_generate_noise_steps(p, prompt, H, W, 4, noise.data(), rgb_noise.data()) == 0 && rgb_seed == rgb_noise;
    printf("[%s] f2_generate_steps(seed 0) equals f2_generate_noise_steps with that noise\n", seeded_ok ? "PASS" : "FAIL");
    fails += !seeded_ok;

    f2_close(p);
    f2_text_close(text);
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
