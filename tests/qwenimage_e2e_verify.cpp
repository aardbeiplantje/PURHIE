/* Qwen-Image (version 1) end to end: the prompt to a 256 x 256 image on the device (qwenimage::generate: the template and the
 * text encoder, the sampler with true CFG 4 and the negative prompt " ", the VAE decoder), against diffusers' QwenImagePipeline in
 * float32 (ref_e2e.py: out/e2e_ref.f32, channel-major [3][256][256] in [0, 1]). Stage checks first: the prompt's ids against
 * out/te_ids.i32 (the same template, 34 dropped), and the seeded noise against out/dit_lat.f32 (seed 0).
 * Writes DIR/engine.png (the engine's image) when DIR is given, so the picture can be looked at. Run from build/co (the kernels). */
#include "qwenimage_pipe.h"

#include "tokenizer.h"
#include "trellis_bake.h"
#include "zimage_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const char* kDit = "/comfyui/diffusion_models/qwen_image_fp8_e4m3fn.safetensors";
static const char* kTe = "/comfyui/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors";
static const char* kVae = "/comfyui/vae/qwen_image_vae.safetensors";
static const std::string kRef = "/data/zimage-ref/qwenimage/out/";
static const char* kPrompt = "a red square on a blue background";
static const char* kNegative = " ";
static const int kSize = 256, kSteps = 8, kGh = kSize / 16, kGw = kSize / 16;
static const float kCfg = 4.0f;
static const unsigned long long kSeed = 0;
/* the pass mark: the PSNR of the engine's 8-bit image against the float32 reference (dB, on [0, 1]) */
static const double kMinPsnr = 30.0;

static std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const std::streamsize n = f.tellg();
    std::vector<unsigned char> b((size_t)n);
    f.seekg(0);
    f.read((char*)b.data(), n);
    return f ? b : std::vector<unsigned char>();
}

static std::vector<std::string> lines(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream f(path);
    for (std::string s; std::getline(f, s);) {
        if (!s.empty() && s.back() == '\r') s.pop_back();
        out.push_back(s);
    }
    return out;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "";
    int fails = 0;

    auto vocab = lines("/data/zimage-ref/te/vocab.txt");
    auto merges = lines("/data/zimage-ref/te/merges.txt");
    std::vector<const char*> vp, mp;
    for (auto& s : vocab) vp.push_back(s.c_str());
    for (auto& s : merges) mp.push_back(s.c_str());
    tokenizer_t* tok = tokenizer_create(vp.data(), vp.size(), mp.data(), mp.size());
    if (!tok) {
        fprintf(stderr, "the tokenizer does not load\n");
        return 2;
    }

    /* 1. the prompt's ids against the diffusers template's (te_ids.i32, int32) */
    std::vector<int> ids;
    int drop = 0;
    if (!qwenimage::prompt_ids(tok, kPrompt, ids, drop)) {
        fprintf(stderr, "prompt_ids failed\n");
        return 2;
    }
    const std::vector<unsigned char> ref_ids_bytes = read_bytes(kRef + "te_ids.i32");
    const bool ids_ok = ref_ids_bytes.size() == ids.size() * 4 && std::memcmp(ref_ids_bytes.data(), ids.data(), ids.size() * 4) == 0;
    printf("tokens: %zu ids, drop %d (the pipeline's 34): %s\n", ids.size(), drop, ids_ok && drop == 34 ? "match" : "MISMATCH");
    if (!ids_ok || drop != 34) fails++;

    /* 2. the seeded noise against the reference's packed latent [256][64] */
    std::vector<float> noise((size_t)kGh * kGw * 64);
    qwenimage::packed_noise(kSeed, kGh, kGw, noise.data());
    const std::vector<unsigned char> ref_noise_bytes = read_bytes(kRef + "dit_lat.f32");
    double noise_max = -1.0;
    if (ref_noise_bytes.size() == noise.size() * 4) {
        const float* r = (const float*)ref_noise_bytes.data();
        noise_max = 0.0;
        for (size_t i = 0; i < noise.size(); ++i) noise_max = std::max(noise_max, (double)std::fabs(noise[i] - r[i]));
    }
    printf("noise (seed %llu): max |engine - reference| %.3g\n", kSeed, noise_max);
    if (!(noise_max >= 0.0 && noise_max < 1e-6)) fails++;

    /* 3. the image: the engine's, twice (the same bytes), against the float32 reference */
    /* the mapped files are read in place by the GPU: each is registered with the device (as the pipelines' open does) */
    zimage::SafeTensors te(kTe), dit(kDit), vae(kVae);
    if (!te.ok() || !dit.ok() || !vae.ok() || !te.register_device() || !dit.register_device() || !vae.register_device()) {
        fprintf(stderr, "the model files do not open or do not register on the device\n");
        return 2;
    }
    std::vector<unsigned char> rgb((size_t)kSize * kSize * 3), again(rgb.size());
    auto t0 = std::chrono::steady_clock::now();
    if (!qwenimage::generate(te, dit, vae, tok, kPrompt, kNegative, noise.data(), kSize, kSize, kSteps, kCfg, rgb.data())) {
        fprintf(stderr, "generate failed\n");
        return 2;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!qwenimage::generate(te, dit, vae, tok, kPrompt, kNegative, noise.data(), kSize, kSize, kSteps, kCfg, again.data())) {
        fprintf(stderr, "generate (second run) failed\n");
        return 2;
    }
    const bool same = std::memcmp(rgb.data(), again.data(), rgb.size()) == 0;
    printf("generate: %.1f s (%d steps, cfg %.1f, %dx%d); a second run is the same bytes: %s\n", secs, kSteps, kCfg, kSize, kSize,
           same ? "yes" : "NO");
    if (!same) fails++;

    const std::vector<unsigned char> ref_bytes = read_bytes(kRef + "e2e_ref.f32");
    if (ref_bytes.size() != (size_t)3 * kSize * kSize * 4) {
        fprintf(stderr, "reference: %s (3 x %d x %d floats) is missing or the wrong size\n", (kRef + "e2e_ref.f32").c_str(), kSize, kSize);
        return 2;
    }
    const float* ref = (const float*)ref_bytes.data();
    double se = 0.0, sad = 0.0;
    int max_level = 0;
    for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x)
            for (int c = 0; c < 3; ++c) {
                const double e = rgb[((size_t)y * kSize + x) * 3 + c] / 255.0;
                const double r = ref[((size_t)c * kSize + y) * kSize + x];
                se += (e - r) * (e - r);
                const int el = rgb[((size_t)y * kSize + x) * 3 + c];
                const int rl = (int)std::lrint(std::fmin(1.0, std::fmax(0.0, r)) * 255.0);
                sad += std::abs(el - rl);
                max_level = std::max(max_level, std::abs(el - rl));
            }
    const double n = (double)kSize * kSize * 3;
    const double mse = se / n, psnr = mse > 0 ? 10.0 * std::log10(1.0 / mse) : 999.0;
    printf("image vs the float32 pipeline: PSNR %.2f dB (pass at %.1f), mean |diff| %.2f levels, max %d levels\n", psnr, kMinPsnr,
           sad / n, max_level);
    if (psnr < kMinPsnr) fails++;

    /* the image's range: a picture with one colour would be a broken decoder, whatever the PSNR */
    int lo = 255, hi = 0;
    for (unsigned char v : rgb) {
        lo = std::min(lo, (int)v);
        hi = std::max(hi, (int)v);
    }
    printf("range of the image: %d to %d\n", lo, hi);
    if (hi - lo < 64) fails++;

    if (!dir.empty()) {
        const std::vector<uint8_t> png = trellis::encode_png(std::vector<uint8_t>(rgb.begin(), rgb.end()), kSize, kSize, 3);
        const std::string path = dir + "/engine.png";
        std::ofstream f(path, std::ios::binary);
        f.write((const char*)png.data(), (std::streamsize)png.size());
        printf("wrote %s\n", path.c_str());
    }

    tokenizer_free(tok);
    printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
