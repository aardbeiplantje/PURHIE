// The time of one pass of FLUX.2 klein 9B's transformer (flux2::dev_dit) at a latent size, with no reference: the first pass warms the
// kernels and is not timed; the others are, and the best and the median are printed. The BF16 linears and attention are the engine's
// (the two-part BF16 products for an all-BF16 model by default; FLUX2_BF16_SPLIT=0 in the environment gives the one-part products).
// The klein 9B BF16 file is an all-BF16 model, so this times the split by default.
// Then the same passes with the tensors registered block by block (Options::window), and the velocities compared bit for bit: what
// the windows cost a step, and that they change nothing.
// Usage: flux2_step_time [H W REPS [whole [4b]]]   (whole: the block-by-block passes left out; 4b: the klein 4B; the latent's rows and columns: 1024 px is 64 64; default 64 64, 3 timed passes)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_dit.h"
#include "zimage_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    const int h = argc > 1 ? std::atoi(argv[1]) : 64;
    const int w = argc > 2 ? std::atoi(argv[2]) : 64;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
    const bool four = argc > 5 && std::strcmp(argv[5], "4b") == 0;
    const char* weights = four ? "/models/flux2-klein-4b/transformer.safetensors" : "/models/FLUX.2-klein-9b/flux-2-klein-9b.safetensors";
    /* the text stack: 26 tokens of 3 x 4096 (the 4B: 3 x 2560) */
    const char* text_path = four ? "/data/flux2-klein-ref/text-b/stack.f32" : "/data/flux2-klein9b-ref/text-a/stack.f32";
    const int tokens = 26;
    const bool whole_only = argc > 4 && std::strcmp(argv[4], "whole") == 0;
    if (h <= 0 || w <= 0 || reps < 1) {
        std::printf("[FAIL] the size %d x %d, %d passes\n", h, w, reps);
        return 2;
    }

    std::ifstream tf(text_path, std::ios::binary);
    if (!tf) {
        std::printf("[FAIL] the text stack %s\n", text_path);
        return 1;
    }
    tf.seekg(0, std::ios::end);
    std::vector<float> text((size_t)tf.tellg() / sizeof(float));
    tf.seekg(0, std::ios::beg);
    tf.read(reinterpret_cast<char*>(text.data()), (std::streamsize)(text.size() * sizeof(float)));

    zimage::SafeTensors dit(weights);
    if (!dit.ok()) {
        std::printf("[FAIL] the transformer %s\n", weights);
        return 1;
    }

    /* a fixed noise (the timing does not depend on its values; a fixed one keeps the runs comparable) */
    std::vector<float> noise((size_t)128 * h * w), vel((size_t)128 * h * w);
    unsigned seed = 12345u;
    for (float& v : noise) {
        seed = seed * 1664525u + 1013904223u;
        v = (float)(seed >> 8) / (float)(1u << 24) * 2.0f - 1.0f;
    }

    std::vector<float> first;
    for (const bool window : {true, false}) {
        if (window && whole_only) continue;
        if (!window && !dit.register_device()) {
            std::printf("[FAIL] the registration of %s\n", weights);
            return 1;
        }
        std::vector<double> ms;
        for (int r = 0; r < reps + 1; ++r) {
            flux2::Options opt;
            opt.window = window;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = flux2::dev_dit(dit, text.data(), tokens, noise.data(), h, w, 0.5f, vel.data(), nullptr, opt);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                std::printf("[FAIL] the pass %d\n", r);
                return 1;
            }
            const double d = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (r > 0) ms.push_back(d);
            std::printf("%s, %s: %.0f ms\n", window ? "block by block" : "whole file", r == 0 ? "warm-up" : "pass", d);
        }
        double sum = 0.0;
        for (float v : vel) sum += (double)v * v;
        std::sort(ms.begin(), ms.end());
        std::printf("%s, size %dx%d (%d latent tokens): best %.0f ms, median %.0f ms; velocity RMS %.4f (finite: %d)\n",
                    window ? "block by block" : "whole file", h, w, h * w, ms.front(), ms[ms.size() / 2],
                    std::sqrt(sum / (double)vel.size()), (int)std::isfinite(sum));
        if (window) first = vel;
    }
    if (whole_only) return 0;
    const bool same = std::memcmp(first.data(), vel.data(), vel.size() * sizeof(float)) == 0;
    std::printf("[%s] the two velocities are %s\n", same ? "PASS" : "FAIL", same ? "equal bit for bit" : "different");
    return same ? 0 : 1;
}
