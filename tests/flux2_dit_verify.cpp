// FLUX.2 klein 4B's transformer on the engine (flux2::dev_dit) against diffusers' Flux2Transformer2DModel (tools/flux2_transformer_oracle.py,
// the same weights, float32 on the CPU with the BF16 rounding of the linear layers' inputs). Every stream the oracle taps is compared
// (embeddings, the timestep embedding, the first and last double block, the first and last single block) and the output.
// Usage: flux2_dit_verify [REF] [WEIGHTS]
//   REF      the oracle's directory (meta.txt, packed.f32, text.f32, the taps, out; default /data/flux2-klein-ref/dit-a)
//   WEIGHTS  the klein transformer (default /data/flux2-klein-4b/transformer.safetensors)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_dit.h"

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

/* One stream against the oracle's. The criterion is the RMS relative error (below 1e-2). The floor is measured, not assumed: the same
 * oracle in float64 (tools/flux2_transformer_oracle.py --float64, the same bf16 input rounding) differs from the float32 oracle by
 * RMS 1.3e-3 to 1.4e-3 on the blocks and 5.0e-3 to 5.3e-3 on the output AdaLN and the output, the engine by 1.2e-3 to 1.5e-3 and
 * 5.4e-3 to 5.7e-3: the arithmetic noise of the rounded products (one bf16 rounding flips in about 1 in 4000 values), not a bias. */
static bool compare(const char* what, const std::vector<float>& got, const std::vector<float>& want) {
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
    const double rel = worst / scale, rms = std::sqrt(sq_diff / sq_ref);
    const bool ok = rms < 1e-2;
    printf("[%s] %s: max difference %.3g (max value %.3g, relative %.2e); RMS relative %.2e\n", ok ? "PASS" : "FAIL", what, worst,
           scale, rel, rms);
    return ok;
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-klein-ref/dit-a";
    const std::string weights = argc > 2 ? argv[2] : "/data/flux2-klein-4b/transformer.safetensors";
    int h = 0, w = 0, T = 0;
    float t = 0;
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string key;
        double v;
        while (meta >> key >> v) {
            if (key == "h") h = (int)v;
            if (key == "w") w = (int)v;
            if (key == "T") T = (int)v;
            if (key == "t") t = (float)v;
        }
    }
    if (h < 1 || w < 1 || T < 1) {
        printf("[FAIL] the oracle's meta.txt in %s\n", ref.c_str());
        return 1;
    }
    const int N = h * w, S = T + N, D = 3072, IN = 128, CTX = 7680;
    std::vector<float> packed, text, out_want, img_embed, txt_embed, temb, dbl0_img, dbl0_txt, dblN_img, dblN_txt, sgl0, sglN, norm_out;
    if (!read_all(ref + "/packed.f32", packed) || !read_all(ref + "/text.f32", text) || !read_all(ref + "/out", out_want) ||
        !read_all(ref + "/img_embed", img_embed) || !read_all(ref + "/txt_embed", txt_embed) || !read_all(ref + "/temb", temb) ||
        !read_all(ref + "/dbl0_img", dbl0_img) || !read_all(ref + "/dbl0_txt", dbl0_txt) || !read_all(ref + "/dblN_img", dblN_img) ||
        !read_all(ref + "/dblN_txt", dblN_txt) || !read_all(ref + "/sgl0", sgl0) || !read_all(ref + "/sglN", sglN) || !read_all(ref + "/norm_out", norm_out)) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    if (packed.size() != (size_t)IN * N || text.size() != (size_t)T * CTX || out_want.size() != (size_t)IN * N) {
        printf("[FAIL] the oracle's shapes (N %d, T %d)\n", N, T);
        return 1;
    }
    zimage::SafeTensors st(weights);
    if (!st.ok() || !st.register_device()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }
    std::vector<float> got((size_t)IN * N);
    flux2::Taps taps;
    const auto t0 = std::chrono::steady_clock::now();
    if (!flux2::dev_dit(st, text.data(), T, packed.data(), h, w, t, got.data(), &taps)) {
        printf("[FAIL] the transformer\n");
        return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%d image tokens, %d text tokens, the transformer %.2f s\n", N, T, secs);

    int fails = 0;
    fails += !compare("x_embedder (image)", taps.img_embed, img_embed);
    fails += !compare("context_embedder (text)", taps.txt_embed, txt_embed);
    fails += !compare("timestep embedding", taps.temb, temb);
    std::vector<float> dbl0_attn, dbl0_ff;
    read_all(ref + "/dbl0_attn", dbl0_attn);
    read_all(ref + "/dbl0_ff", dbl0_ff);
    fails += !compare("double block 0 attention (image)", taps.dbl0_attn, dbl0_attn);
    fails += !compare("double block 0 feed-forward (image)", taps.dbl0_ff, dbl0_ff);
    fails += !compare("double block 0 (image)", taps.dbl0_img, dbl0_img);
    fails += !compare("double block 0 (text)", taps.dbl0_txt, dbl0_txt);
    fails += !compare("last double block (image)", taps.dblN_img, dblN_img);
    fails += !compare("last double block (text)", taps.dblN_txt, dblN_txt);
    fails += !compare("single block 0 (joint)", taps.sgl0, sgl0);
    fails += !compare("last single block (joint)", taps.sglN, sglN);
    fails += !compare("output AdaLN (projection input)", taps.norm_out, norm_out);
    fails += !compare("output (velocity)", got, out_want);
    (void)D;
    (void)S;
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
