/* Qwen-Image (version 1) end to end: the prompt to a 256 x 256 image on the device (qwenimage::generate: the template and the
 * text encoder, the sampler with true CFG 4 and the negative prompt " ", the VAE decoder), against diffusers' QwenImagePipeline in
 * float32 (ref_e2e.py: out/e2e_ref.f32, channel-major [3][256][256] in [0, 1]). Stage checks first: the prompt's ids against
 * out/te_ids.i32 (the same template, 34 dropped), and the seeded noise against out/dit_lat.f32 (seed 0).
 * Writes DIR/engine.png (the engine's image) when DIR is given, so the picture can be looked at. Run from build/co (the kernels). */
#include "qwenimage_pipe.h"
#include "qwenimage_text.h"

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
/* QWEN_SIZE (default 256) picks the image's side; the reference files of another size carry its suffix (_1024). */
static int kSize = 256;
static const int kSteps = 8;
static int kGh = 16, kGw = 16;
static std::string kSuf;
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
    if (const char* s = std::getenv("QWEN_SIZE")) kSize = std::atoi(s);
    if (kSize < 64 || kSize % 16) { fprintf(stderr, "QWEN_SIZE: a multiple of 16 from 64, not %d\n", kSize); return 2; }
    kGh = kGw = kSize / 16;
    kSuf = kSize == 256 ? "" : "_" + std::to_string(kSize);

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
    const std::vector<unsigned char> ref_noise_bytes = read_bytes(kRef + "dit_lat" + kSuf + ".f32");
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

    const std::vector<unsigned char> ref_bytes = read_bytes(kRef + "e2e_ref" + kSuf + ".f32");
    if (ref_bytes.size() != (size_t)3 * kSize * kSize * 4) {
        fprintf(stderr, "reference: %s (3 x %d x %d floats) is missing or the wrong size\n", (kRef + "e2e_ref" + kSuf + ".f32").c_str(), kSize, kSize);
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

    /* 4. a prompt longer than the old 64-token text limit: the text encoder takes it and the picture is not flat; a prompt over the
     * limit is refused with its reason (the job's error) */
    static const char* kLong = "a red square on a blue background, with soft even light and sharp straight edges, shot straight on from above "
                               "against a plain studio backdrop that fades from a deep blue at the top to a paler blue at the bottom, the square "
                               "sitting exactly in the middle of the frame and filling about a third of its width, no text, no border, no shadow, "
                               "no reflections, a clean minimal composition with nothing else in the picture, rendered as a flat digital "
                               "illustration with crisp colours and no grain or texture";
    std::vector<int> long_ids;
    int long_drop = 0;
    if (!qwenimage::prompt_ids(tok, kLong, long_ids, long_drop) || long_ids.size() <= 64 ||
        long_ids.size() > (size_t)qwenimage::kTextMaxTokens) {
        printf("long prompt: %zu tokens (expected more than 64 and at most %d)\n", long_ids.size(), qwenimage::kTextMaxTokens);
        fails++;
    }
    std::vector<unsigned char> long_rgb((size_t)kSize * kSize * 3);
    std::string why;
    if (!qwenimage::generate(te, dit, vae, tok, kLong, kNegative, noise.data(), kSize, kSize, kSteps, kCfg, long_rgb.data(), nullptr, &why)) {
        printf("long prompt: generate failed: %s\n", why.c_str());
        fails++;
    } else {
        int llo = 255, lhi = 0;
        for (unsigned char v : long_rgb) {
            llo = std::min(llo, (int)v);
            lhi = std::max(lhi, (int)v);
        }
        printf("long prompt (%zu tokens): generate ok, range %d to %d\n", long_ids.size(), llo, lhi);
        if (lhi - llo < 64) fails++;
    }
    std::string huge;
    for (int i = 0; i < 1000; ++i) huge += "red square ";
    std::string why_huge;
    if (qwenimage::generate(te, dit, vae, tok, huge, kNegative, noise.data(), kSize, kSize, kSteps, kCfg, long_rgb.data(), nullptr,
                            &why_huge) ||
        why_huge.find("at most") == std::string::npos) {
        printf("too long prompt: not refused with its reason (%s)\n", why_huge.c_str());
        fails++;
    } else {
        printf("too long prompt: refused: %s\n", why_huge.c_str());
    }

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
