// FLUX.2's VAE decoder on the engine (zimage::dev_vae2_decode: the batch-norm, the unpatchify, post_quant_conv and the decoder, all in
// F32) against diffusers' AutoencoderKLFlux2 (tools/flux2_vae_oracle.py, the same file, on the CPU in float32).
// Usage: flux2_vae_verify [REF] [WEIGHTS]
//   REF      the oracle's directory (packed.f32, image.f32, meta.txt; default /data/flux2-klein-ref/vae-a)
//   WEIGHTS  flux2-vae.safetensors (default /comfyui/vae/flux2-vae.safetensors)
// Run from build/co (the kernels), as the other device checks.
#include "zimage_vae.h"

#include <algorithm>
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

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-klein-ref/vae-a";
    const std::string weights = argc > 2 ? argv[2] : "/comfyui/vae/flux2-vae.safetensors";
    int h = 0, w = 0;
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string line;
        while (std::getline(meta, line))
            if (sscanf(line.c_str(), "packed 128 %d %d", &h, &w) == 2) break;
    }
    std::vector<float> packed, want;
    if (h < 1 || w < 1 || !read_all(ref + "/packed.f32", packed) || !read_all(ref + "/image.f32", want) ||
        packed.size() != (size_t)128 * h * w || want.size() != (size_t)3 * 16 * h * 16 * w) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    zimage::SafeTensors st(weights);
    if (!st.ok() || !st.register_device()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }
    std::vector<float> got(want.size());
    const auto t0 = std::chrono::steady_clock::now();
    if (!zimage::dev_vae2_decode(st, packed.data(), h, w, got.data())) {
        printf("[FAIL] the decoder\n");
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("packed [128][%d][%d] -> image [3][%d][%d], decoder %.2f s\n", h, w, 16 * h, 16 * w, secs);

    /* the image against the oracle's, relative to the largest value of the oracle's, and per colour channel */
    double scale = 0;
    for (float v : want) scale = std::max(scale, (double)std::fabs(v));
    int fails = 0;
    for (int c = 0; c < 3; ++c) {
        double worst = 0, sq_diff = 0, sq_ref = 0;
        const size_t n = (size_t)16 * h * 16 * w;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t)c * n + i;
            const double d = std::fabs((double)got[k] - (double)want[k]);
            worst = std::max(worst, d);
            sq_diff += d * d;
            sq_ref += (double)want[k] * want[k];
        }
        const double rel = worst / scale;
        const bool ok = rel < 1e-3;
        printf("[%s] channel %d: max difference %.3g (max value %.3g, relative %.2e); RMS relative %.2e\n", ok ? "PASS" : "FAIL",
               c, worst, scale, rel, std::sqrt(sq_diff / sq_ref));
        fails += !ok;
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
