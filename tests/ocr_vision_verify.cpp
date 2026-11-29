/* Nanonets-OCR2-3B's vision tower on the device (src/qwen25vl_vision.h) against transformers' (tools/ocr_qwen25vl_oracle.py): the
 * first stage of the OCR path. The tower runs on the oracle's own pixel rows, and its merged tokens are compared with the oracle's
 * vis_merged.f32 (the language model's image tokens, in the processor's order).
 * Usage: ocr_vision_verify [SHARD] [REF]  (SHARD: the checkpoint's first safetensors file, which holds the visual.* tensors;
 * REF: the oracle's output directory, default /data/ocr-ref/nanonets-doc). Run from build/co (the kernels). */
#include "qwen25vl_vision.h"

#include "zimage_dit.h"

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
    const std::string shard = argc > 1 ? argv[1] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00001-of-00002.safetensors";
    const std::string ref = argc > 2 ? argv[2] : "/data/ocr-ref/nanonets-doc";
    std::vector<int32_t> grid;
    std::vector<float> px, want;
    if (!read_all(ref + "/grid.i32", grid) || grid.size() < 3 || !read_all(ref + "/pixel_values.f32", px) ||
        !read_all(ref + "/vis_merged.f32", want)) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    const int gh = grid[1], gw = grid[2], T = gh * gw, M = T / 4, VO = qwen25vl::VISION_OUT;
    if (px.size() != (size_t)T * 1176 || want.size() != (size_t)M * VO) {
        printf("[FAIL] the oracle's sizes: %zu pixels for %d patches, %zu tokens for %d\n", px.size(), T, want.size(), M);
        return 1;
    }
    zimage::SafeTensors st(shard);
    if (!st.ok() || !st.register_device()) {
        printf("[FAIL] the checkpoint %s: %s\n", shard.c_str(), st.error().c_str());
        return 1;
    }
    std::vector<float> got((size_t)M * VO);
    const auto t0 = std::chrono::steady_clock::now();
    if (!qwen25vl::dev_vision_encode(st, px.data(), gh, gw, got.data())) {
        printf("[FAIL] the vision tower\n");
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    double se = 0, sr = 0, worst = 0, mincos = 1;
    for (int m = 0; m < M; ++m) {
        double dot = 0, ng = 0, nw = 0;
        for (int c = 0; c < VO; ++c) {
            const double g = got[(size_t)m * VO + c], w = want[(size_t)m * VO + c];
            se += (g - w) * (g - w);
            sr += w * w;
            worst = std::max(worst, std::fabs(g - w));
            dot += g * w;
            ng += g * g;
            nw += w * w;
        }
        mincos = std::min(mincos, dot / (std::sqrt(ng) * std::sqrt(nw) + 1e-30));
    }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("       the tower: %d x %d patches in %.2f s\n", gh, gw, secs);
    const bool ok = rel < 2e-3 && mincos > 0.9999;
    printf("[%s] the merged tokens: relative %.3g, largest difference %.3g, min row cosine %.6f\n", ok ? "PASS" : "FAIL", rel, worst,
           mincos);
    printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
