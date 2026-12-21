// FLUX.2 dev's text conditioning on the engine (flux2::dev_mistral_stack: the Mistral-Small-3.1 stack of the 30 text layers, the taps after
// layers 10 and 20 and after layer 30, all raw (no final norm), per token) against diffusers' Flux2Pipeline in transformers
// (tools/flux2_dev_text_oracle.py, the same weights). The reference is the oracle with --bf16-linear-inputs (the engine's products take
// BF16 activations); the ids are the oracle's (the chat template and the tokenizer are checked there, not here).
// The tolerance is the reference's own floating-point noise, measured: the same oracle in float64 (REF64, --float64) differs from the
// float32 one by RMS (1.4e-3, 6.4e-3 and 2.9e-2 after layers 10, 20 and 30; PLAN.md item 18). The engine passes a tap when its RMS
// difference from REF is at most twice that floor for the tap.
// Usage: flux2_mistral_verify [REF] [WEIGHTS] [REF64]
//   REF      the oracle's directory (ids.i32, stack.f32, meta.txt; default /data/flux2-dev-ref/text-b)
//   WEIGHTS  the Mistral text file (default /comfyui/text_encoders/mistral_3_small_flux2_bf16.safetensors)
//   REF64    the float64 oracle of the same prompt (default /data/flux2-dev-ref/text-b64)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_text.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-dev-ref/text-b";
    const std::string weights = argc > 2 ? argv[2] : "/comfyui/text_encoders/mistral_3_small_flux2_bf16.safetensors";
    const std::string ref64 = argc > 3 ? argv[3] : "/data/flux2-dev-ref/text-b64";
    const int NL = 3, D = 5120;
    std::vector<int32_t> ids;
    std::vector<float> want, want64;
    int n_real = 0;
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string key;
        double v;
        while (meta >> key) {
            if (key == "real") { meta >> v; n_real = (int)v; }
            else { meta >> v; }
        }
    }
    if (!read_all(ref + "/ids.i32", ids) || !read_all(ref + "/stack.f32", want) || ids.empty() || n_real < 1 ||
        !read_all(ref64 + "/stack.f32", want64)) {
        printf("[FAIL] the oracle's files in %s (and %s)\n", ref.c_str(), ref64.c_str());
        return 1;
    }
    const int T = (int)ids.size();
    if (want.size() != (size_t)T * NL * D || want64.size() != want.size()) {
        printf("[FAIL] the oracle's stack: %zu values for %d tokens\n", want.size(), T);
        return 1;
    }
    zimage::SafeTensors st(weights);
    if (!st.ok()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }
    std::vector<float> got((size_t)T * NL * D);
    const auto t0 = std::chrono::steady_clock::now();
    if (!flux2::dev_mistral_stack(st, ids.data(), T, n_real, got.data())) {
        printf("[FAIL] the encoder\n");
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("prompt: %d tokens (%d real), encoder %.2f s\n", T, n_real, secs);

    /* each tap against the oracle's: the largest difference relative to the oracle's largest value, and the RMS relative error; the real
     * rows and the pad rows apart, for a diagnosis */
    int fails = 0;
    const char* names[NL] = {"after layer 10", "after layer 20", "after layer 30 (normed)"};
    for (int j = 0; j < NL; ++j) {
        double worst = 0, scale = 0, sq_diff = 0, sq_ref = 0;
        double sq_real = 0, ref_real = 0, sq_pad = 0, ref_pad = 0;
        size_t worst_t = 0, worst_c = 0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < D; ++c) {
                const size_t i = ((size_t)t * NL + j) * D + c;
                const double d = std::fabs((double)got[i] - (double)want[i]);
                if (d > worst) worst = d, worst_t = (size_t)t, worst_c = (size_t)c;
                scale = std::max(scale, (double)std::fabs(want[i]));
                sq_diff += d * d;
                sq_ref += (double)want[i] * want[i];
                if (t < n_real) sq_real += d * d, ref_real += (double)want[i] * want[i];
                else sq_pad += d * d, ref_pad += (double)want[i] * want[i];
            }
        const double rel = scale > 0 ? worst / scale : worst;
        const double rms = std::sqrt(sq_diff / sq_ref);
        /* the reference's own noise for this tap: the float64 oracle against the float32 one (the same roundings, other sums) */
        double floor_diff = 0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < D; ++c) {
                const size_t i = ((size_t)t * NL + j) * D + c;
                const double d = (double)want64[i] - (double)want[i];
                floor_diff += d * d;
            }
        const double floor_rms = std::sqrt(floor_diff / sq_ref);
        const bool ok = rms <= 2 * floor_rms;
        printf("[%s] %s: max difference %.3g at token %zu, dim %zu (max value %.3g, relative %.2e); RMS relative %.2e "
               "(the float64 reference's noise %.2e; real rows %.2e, pad rows %.2e)\n",
               ok ? "PASS" : "FAIL", names[j], worst, worst_t, worst_c, scale, rel, rms, floor_rms,
               std::sqrt(sq_real / ref_real), ref_pad > 0 ? std::sqrt(sq_pad / ref_pad) : 0.0);
        fails += !ok;
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
