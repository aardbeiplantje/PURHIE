// FLUX.2 klein's image edit on the engine against diffusers' Flux2KleinPipeline with a reference picture (tools/flux2_edit_oracle.py,
// float32 on the CPU). Stages: the VAE encoder (zimage::dev_vae2_encode, its stages run in pieces as the server runs them) against
// the reference latent; and further stages as they are added (the reference's preprocessing, the transformer pass with the reference
// tokens, the sampler's image).
// Usage: flux2_edit_verify [REF] [WEIGHTS]
//   REF      the oracle's directory (ref_pix.f32, ref_packed.f32, meta.txt; default /data/flux2-edit-ref/a)
//   WEIGHTS  flux2-vae.safetensors (default /comfyui/vae/flux2-vae.safetensors)
// Run from build/co (the kernels), as the other device checks.
#include "zimage_vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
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

/* the worst absolute difference of two arrays, and its index */
static double max_diff(const std::vector<float>& a, const std::vector<float>& b, size_t* at) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m) { m = d; if (at) *at = i; }
    }
    return m;
}

static int failures = 0;
static void check(const char* what, double diff, double bar, double ms) {
    const bool ok = diff <= bar;
    printf("[%s] %s: max |diff| %.3g (bar %.3g), %.0f ms\n", ok ? "PASS" : "FAIL", what, diff, bar, ms);
    if (!ok) ++failures;
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-edit-ref/a";
    const std::string weights = argc > 2 ? argv[2] : "/comfyui/vae/flux2-vae.safetensors";
    int ph = 0, pw = 0, rh = 0, rw = 0;
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string line;
        while (std::getline(meta, line)) {
            int v = 0;
            char key[32] = {0};
            if (sscanf(line.c_str(), "%31s %d", key, &v) == 2) {
                if (!strcmp(key, "ph")) ph = v;
                if (!strcmp(key, "pw")) pw = v;
                if (!strcmp(key, "rh")) rh = v;
                if (!strcmp(key, "rw")) rw = v;
            }
        }
    }
    std::vector<float> pix, want_packed;
    if (ph < 16 || pw < 16 || !read_all(ref + "/ref_pix.f32", pix) || !read_all(ref + "/ref_packed.f32", want_packed) ||
        pix.size() != (size_t)3 * ph * pw || want_packed.size() != (size_t)128 * rh * rw || rh * 16 != ph || rw * 16 != pw) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    zimage::SafeTensors st(weights);
    if (!st.ok() || !st.register_device()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }

    /* the encoder in pieces, as the server's job runs it: a stage or two a turn, then the finish */
    std::vector<float> packed((size_t)128 * rh * rw);
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<zimage::VaeEncode> e = zimage::VaeEncode::begin(st, pix.data(), ph, pw);
        if (!e) {
            printf("[FAIL] the encoder refuses the picture\n");
            return 1;
        }
        int turns = 0;
        while (e->done() < e->stages()) {
            if (!e->run(2)) {
                printf("[FAIL] an encoder stage failed\n");
                return 1;
            }
            ++turns;
        }
        if (!e->finish(packed.data())) {
            printf("[FAIL] the encoder's finish failed\n");
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("encoder: %d stages in %d turns\n", e->stages(), turns);
        size_t at = 0;
        const double d = max_diff(packed, want_packed, &at);
        check("the VAE encoder (the reference latent, packed and normalised)", d, 1e-3, ms);
    }

    /* the encoder's activations, stage by stage, against the oracle's taps (enc/tapNN.f32, written by the oracle's encoder hooks): the
     * first stage that differs is the one to look at */
    {
        std::unique_ptr<zimage::VaeEncode> e = zimage::VaeEncode::begin(st, pix.data(), ph, pw);
        int k = 0;
        for (; e && e->done() < e->stages(); ++k) {
            if (!e->run(1)) break;
            std::vector<float> want_tap;
            char name[64];
            snprintf(name, sizeof name, "/enc/tap%02d.f32", k);
            if (!read_all(ref + name, want_tap)) break;
            std::vector<float> got;
            int C = 0, H = 0, W = 0;
            if (!e->activation(got, &C, &H, &W) || got.size() != want_tap.size()) {
                printf("[FAIL] stage %d: the activation's size %zu, the oracle's %zu\n", k, got.size(), want_tap.size());
                ++failures;
                break;
            }
            size_t at = 0;
            const double d = max_diff(got, want_tap, &at);
            printf("  stage %2d: [%d][%d][%d], max |diff| %.3g%s\n", k, C, H, W, d, d > 1e-3 ? "  <-" : "");
        }
    }

    printf("%s: %d failed\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
