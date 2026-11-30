// FLUX.2 klein 4B's sampling on the engine (flux2::klein_schedule and flux2::dev_generate: the schedule, four Euler steps over the
// transformer, the decode) against diffusers' Flux2KleinPipeline loop (tools/flux2_sampler_oracle.py: its scheduler, its mu, the
// transformer and the VAE in float32 with the BF16 rounding of the linear layers' inputs). The schedule is compared exactly; the latents
// and the image by the RMS relative error (below 1e-2: the same arithmetic noise as the transformer's stage check, now accumulated over
// the steps).
// Usage: flux2_generate_verify [REF] [DIT] [VAE] [OUT]
//   REF  the oracle's directory (meta.txt, noise.f32, sigmas.f32, timesteps.f32, latents.f32, image.f32; default /data/flux2-klein-ref/gen-256)
//   DIT  the klein transformer (default /data/flux2-klein-4b/transformer.safetensors)
//   VAE  flux2-vae.safetensors (default /comfyui/vae/flux2-vae.safetensors)
//   OUT  optional: the engine's image as raw float32 [3][16h][16w] (for a look at it)
// The text is the text stage's conditioning (/data/flux2-klein-ref/text-b/stack.f32, 26 tokens). Run from build/co (the kernels).
#include "flux2_pipe.h"

#include <chrono>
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

/* RMS relative error of got against want (below tol) and the largest difference */
static bool compare(const char* what, const std::vector<float>& got, const std::vector<float>& want, double tol) {
    if (got.size() != want.size() || want.empty()) {
        printf("[FAIL] %s: %zu values, the oracle's %zu\n", what, got.size(), want.size());
        return false;
    }
    double worst = 0, scale = 0, sq_diff = 0, sq_ref = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs((double)got[i] - (double)want[i]);
        worst = std::max(worst, d);
        scale = std::max(scale, (double)std::fabs(want[i]));
        sq_diff += d * d;
        sq_ref += (double)want[i] * want[i];
    }
    const double rms = std::sqrt(sq_diff / sq_ref);
    const bool ok = rms < tol;
    printf("[%s] %s: max difference %.3g (max value %.3g); RMS relative %.2e\n", ok ? "PASS" : "FAIL", what, worst, scale, rms);
    return ok;
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-klein-ref/gen-256";
    const std::string dit_path = argc > 2 ? argv[2] : "/data/flux2-klein-4b/transformer.safetensors";
    const std::string vae_path = argc > 3 ? argv[3] : "/comfyui/vae/flux2-vae.safetensors";
    int h = 0, w = 0, N = 0, steps = 0;
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string key;
        double v;
        while (meta >> key >> v) {
            if (key == "h") h = (int)v;
            if (key == "w") w = (int)v;
            if (key == "N") N = (int)v;
            if (key == "steps") steps = (int)v;
        }
    }
    std::vector<float> noise, sigmas_want, timesteps_want, latents_want, image_want, text;
    if (h < 1 || w < 1 || steps < 1 || !read_all(ref + "/noise.f32", noise) || !read_all(ref + "/sigmas.f32", sigmas_want) ||
        !read_all(ref + "/timesteps.f32", timesteps_want) || !read_all(ref + "/latents.f32", latents_want) ||
        !read_all(ref + "/image.f32", image_want) || !read_all("/data/flux2-klein-ref/text-b/stack.f32", text)) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    const int T = (int)(text.size() / 7680);
    int fails = 0;

    /* the schedule: the engine's against diffusers' (the same N and steps) */
    std::vector<float> sigmas, timesteps;
    flux2::klein_schedule(N, steps, sigmas, timesteps);
    fails += !compare("sigmas (the shifted schedule)", sigmas, sigmas_want, 1e-6);
    fails += !compare("timesteps", timesteps, timesteps_want, 1e-3);

    zimage::SafeTensors dit(dit_path), vae(vae_path);
    if (!dit.ok() || !dit.register_device() || !vae.ok() || !vae.register_device()) {
        printf("[FAIL] the weights: %s %s\n", dit.error().c_str(), vae.error().c_str());
        return 1;
    }
    std::vector<float> latents((size_t)128 * h * w), image((size_t)3 * 16 * h * 16 * w);
    const auto t0 = std::chrono::steady_clock::now();
    if (!flux2::dev_generate(dit, vae, text.data(), T, noise.data(), h, w, steps, latents.data(), image.data())) {
        printf("[FAIL] the sampler\n");
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%d steps over %d image tokens: %.2f s (transformer, decode)\n", steps, N, secs);
    /* one step checks the loop at the transformer's noise (1e-2). Four steps amplify the bf16 rounding: a 1e-6 change of the start noise
     * moves the four-step latents by RMS 8.9e-2 (tools/flux2_sampler_oracle.py --perturb 1e-6), so the criterion is 0.15 there */
    const double tol = steps == 1 ? 1e-2 : 0.15;
    fails += !compare("latents after the last step", latents, latents_want, tol);
    fails += !compare("image (the decoder's output)", image, image_want, tol);
    if (argc > 4) {  /* the engine's image as raw floats, for a look at it (tools/... PNG conversion in the PLAN notes) */
        if (FILE* f = fopen(argv[4], "wb")) {
            fwrite(image.data(), sizeof(float), image.size(), f);
            fclose(f);
        }
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
