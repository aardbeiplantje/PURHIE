// FLUX.2 klein's text conditioning on the engine (zimage::dev_text_encode_stack: the Qwen3 stack, the hidden states after layers 9,
// 18 and 27, per token) against diffusers' Flux2KleinPipeline in transformers (tools/flux2_klein_text_oracle.py, the same weights).
// The reference is the oracle with --bf16-linear-inputs (default REF below): the engine's products take BF16 activations
// (linear_bf16's tensor-core tile), so the fp32 oracle differs by that rounding alone (RMS relative 3.7e-3 at each layer, measured:
// /data/flux2-klein-ref/text-a); with the rounding in the oracle the difference is 1e-5 to 2e-4.
// The width is the oracle's (meta.txt's hidden): 2560 for klein 4B's Qwen3-4B, 4096 for klein 9B's Qwen3-8B.
// Usage: flux2_text_verify [REF] [WEIGHTS]
//   REF      the oracle's directory (ids.i32, stack.f32, meta.txt; default /data/flux2-klein-ref/text-b)
//   WEIGHTS  the Qwen3 safetensors: one file, or an index (model.safetensors.index.json) of shards (default
//            /comfyui/text_encoders/qwen_3_4b.safetensors; klein 9B: /models/Qwen3-8B/model.safetensors.index.json)
// Run from build/co (the kernels), as the other device checks.
#include "zimage_text.h"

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
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-klein-ref/text-b";
    const std::string weights = argc > 2 ? argv[2] : "/comfyui/text_encoders/qwen_3_4b.safetensors";
    const int NL = 3;
    const int layers[NL] = {9, 18, 27};
    int D = 2560;  /* the oracle's hidden width (its meta.txt) */
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string line;
        while (std::getline(meta, line))
            if (line.rfind("hidden ", 0) == 0) D = std::stoi(line.substr(7));
    }
    std::vector<int32_t> ids;
    std::vector<float> want;
    if (!read_all(ref + "/ids.i32", ids) || !read_all(ref + "/stack.f32", want) || ids.empty()) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    const int T = (int)ids.size();
    if (want.size() != (size_t)T * NL * D) {
        printf("[FAIL] the oracle's stack: %zu values for %d tokens\n", want.size(), T);
        return 1;
    }
    zimage::SafeTensors st(weights);
    if (!st.ok() || !st.register_device()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }
    std::vector<float> got((size_t)T * NL * D);
    const auto t0 = std::chrono::steady_clock::now();
    if (!zimage::dev_text_encode_stack(st, ids.data(), T, layers, NL, got.data())) {
        printf("[FAIL] the encoder\n");
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("prompt: %d tokens, encoder %.2f s\n", T, secs);

    /* the streams of each layer against the oracle's, relative to the largest value of the oracle's */
    int fails = 0;
    for (int j = 0; j < NL; ++j) {
        double worst = 0, scale = 0, sq_diff = 0, sq_ref = 0;
        size_t worst_t = 0, worst_c = 0, over = 0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < D; ++c) {
                const size_t i = ((size_t)t * NL + j) * D + c;
                const double d = std::fabs((double)got[i] - (double)want[i]);
                if (d > worst) worst = d, worst_t = (size_t)t, worst_c = (size_t)c;
                scale = std::max(scale, (double)std::fabs(want[i]));
                sq_diff += d * d;
                sq_ref += (double)want[i] * want[i];
                over += d > 1e-3 * std::fabs((double)want[i]) + 1e-6;
            }
        const double rel = scale > 0 ? worst / scale : worst;
        const bool ok = rel < 1e-3;
        printf("[%s] layer %d: max difference %.3g at token %zu, dim %zu (max value %.3g, relative %.2e); RMS relative %.2e; "
               "%zu of %zu values differ by more than 0.1%% of themselves\n",
               ok ? "PASS" : "FAIL", layers[j], worst, worst_t, worst_c, scale, rel, std::sqrt(sq_diff / sq_ref), over,
               (size_t)T * D);
        fails += !ok;
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
