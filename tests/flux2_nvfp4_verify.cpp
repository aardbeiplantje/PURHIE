// FLUX.2 klein 9B's NVFP4 linears on the engine (sddev::linear_fp4: sd_gpu.hip qi_linear_fp4, the packed E2M1 codes read in place with
// their blocked E4M3 block scales and the F32 per-tensor scale) against the checkpoint's dequantisation (tools/flux2_nvfp4_linear_oracle.py:
// W = flux2_nvfp4_decode.dequantize of the checkpoint, y = x W^T in float64 for the same float32 inputs). Both sides multiply the same values, so
// the only difference is float32 accumulation; the criterion is the RMS relative error below 1e-4 per layer.
// Then each layer at 4608 tokens (the 1024 x 1024 image's tokens with its text), device only, best of 3: the scalar and the matrix-unit
// linears, and the matrix units against the scalar path on those tokens (the same criterion).
// Usage: flux2_nvfp4_verify [REF] [WEIGHTS] [NAME...]
//   REF      the oracle's directory (NAME/x.f32, NAME/y.f32, NAME/meta.txt; default /data/flux2-nvfp4-ref-blocked)
//   WEIGHTS  the NVFP4 checkpoint (default /models/FLUX.2-klein-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors)
//   NAME     the layers (default single_blocks.0.linear1 single_blocks.0.linear2)
// Run from build/co (the kernels), as the other device checks.
#include "sd_device.h"
#include "zimage_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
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

static bool compare(const std::string& what, const std::vector<float>& got, const std::vector<float>& want) {
    double sq_diff = 0.0, sq_ref = 0.0, worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - (double)want[i];
        sq_diff += d * d;
        sq_ref += (double)want[i] * (double)want[i];
        worst = std::max(worst, std::fabs(d));
        scale = std::max(scale, std::fabs((double)want[i]));
    }
    const double rms = sq_ref > 0.0 ? std::sqrt(sq_diff / sq_ref) : INFINITY;
    const bool ok = std::isfinite(rms) && rms < 1e-4;
    printf("[%s] %s: max difference %.3g (max value %.3g); RMS relative %.2e\n", ok ? "PASS" : "FAIL", what.c_str(), worst, scale, rms);
    return ok;
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-nvfp4-ref-blocked";
    const std::string weights = argc > 2 ? argv[2] : "/models/FLUX.2-klein-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors";
    std::vector<std::string> names;
    for (int i = 3; i < argc; ++i) names.push_back(argv[i]);
    if (names.empty()) names = {"single_blocks.0.linear1", "single_blocks.0.linear2"};

    zimage::SafeTensors st(weights);
    if (!st.ok()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }
    std::vector<std::string> tensors;
    for (const std::string& name : names) {
        tensors.push_back(name + ".weight");
        tensors.push_back(name + ".weight_scale");
        tensors.push_back(name + ".weight_scale_2");
    }
    if (!st.register_tensors(tensors)) {
        printf("[FAIL] the layers are not registered for the device: %s\n", st.error().c_str());
        return 1;
    }

    int fails = 0;
    for (const std::string& name : names) {
        const std::string d = ref + "/" + name;
        std::map<std::string, double> meta;
        {
            std::ifstream mf(d + "/meta.txt");
            std::string key;
            double v;
            while (mf >> key >> v) meta[key] = v;
        }
        std::vector<float> x, want;
        if (!meta.count("in") || !meta.count("out") || !read_all(d + "/x.f32", x) || !read_all(d + "/y.f32", want)) {
            printf("[FAIL] the oracle's files for %s in %s\n", name.c_str(), d.c_str());
            ++fails;
            continue;
        }
        const int in = (int)meta["in"], out = (int)meta["out"];
        if (in < 1 || out < 1 || in % 16 != 0) {
            printf("[FAIL] %s: the oracle's shape (in %d, out %d)\n", name.c_str(), in, out);
            ++fails;
            continue;
        }
        const int T = (int)(x.size() / (size_t)in);
        if (x.size() != (size_t)T * in || want.size() != (size_t)T * out) {
            printf("[FAIL] %s: the oracle's vectors (%zu inputs, %zu outputs)\n", name.c_str(), x.size(), want.size());
            ++fails;
            continue;
        }

        const uint8_t* W = nullptr;
        const uint8_t* S = nullptr;
        const float* s2p = nullptr;
        std::vector<size_t> shape_w, shape_s, shape_2;
        if (!st.u8_in_place(name + ".weight", W, shape_w) || !st.fp8_in_place(name + ".weight_scale", S, shape_s) ||
            !st.f32_in_place(name + ".weight_scale_2", s2p, shape_2)) {
            printf("[FAIL] %s: the checkpoint's tensors: %s\n", name.c_str(), st.error().c_str());
            ++fails;
            continue;
        }
        const std::vector<size_t> want_w{(size_t)out, (size_t)(in / 2)}, want_s{(size_t)out, (size_t)(in / 16)};
        size_t n2 = 1;  // the F32 per-tensor scale is a scalar (shape []): one element
        for (size_t d : shape_2) n2 *= d;
        if (shape_w != want_w || shape_s != want_s || n2 != 1) {
            printf("[FAIL] %s: the checkpoint's shapes (weight %zu, scale %zu, scale_2 %zu)\n", name.c_str(), shape_w.size(), shape_s.size(), n2);
            ++fails;
            continue;
        }
        const float s2 = s2p[0];

        sddev::Floats X((size_t)T * in);
        std::memcpy(X.data(), x.data(), x.size() * sizeof(float));
        sddev::Floats Y((size_t)T * out);
        sddev::linear_fp4(X.data(), T, W, S, s2, in, out, nullptr, 0, Y.data());
        sddev::wait_device();
        const std::vector<float> got(Y.data(), Y.data() + (size_t)T * out);
        fails += !compare(name + " (" + std::to_string(T) + " tokens, in " + std::to_string(in) + ", out " + std::to_string(out) + ")",
                          got, want);

        // the same layer on the matrix units (linear_fp4_mx): the same criterion against the same oracle
        sddev::Floats Ym((size_t)T * out);
        sddev::linear_fp4_mx(X.data(), T, W, S, s2, in, out, nullptr, 0, Ym.data());
        sddev::wait_device();
        const std::vector<float> got_mx(Ym.data(), Ym.data() + (size_t)T * out);
        fails += !compare(name + " matrix units (" + std::to_string(T) + " tokens)", got_mx, want);

        {
            // the time at the image's sequence length, device only (the same inputs for every run: the oracle's inputs repeated), and the
            // matrix units against the scalar path on every token of it (the same criterion as above)
            const int TT = 4608;
            sddev::Floats XT((size_t)TT * in);
            float* xt = XT.data();
            for (size_t i = 0; i < (size_t)TT * in; ++i) xt[i] = x[i % x.size()];
            sddev::Floats YT((size_t)TT * out), YS((size_t)TT * out);
            double best = 1e30;
            for (int run = 0; run < 3; ++run) {
                const auto t0 = std::chrono::steady_clock::now();
                sddev::linear_fp4(XT.data(), TT, W, S, s2, in, out, nullptr, 0, YS.data());
                sddev::wait_device();
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            printf("time %s at %d tokens: %.1f ms (best of 3; %d launches of up to 256 rows)\n", name.c_str(), TT, best * 1e3,
                   (TT + 255) / 256);
            double best_mx = 1e30;
            for (int run = 0; run < 3; ++run) {
                const auto t0 = std::chrono::steady_clock::now();
                sddev::linear_fp4_mx(XT.data(), TT, W, S, s2, in, out, nullptr, 0, YT.data());
                sddev::wait_device();
                best_mx = std::min(best_mx, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            printf("time %s matrix units at %d tokens: %.1f ms (best of 3)\n", name.c_str(), TT, best_mx * 1e3);
            double sq_diff = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < (size_t)TT * out; ++i) {
                const double d = (double)YT.data()[i] - (double)YS.data()[i];
                sq_diff += d * d;
                sq_ref += (double)YS.data()[i] * (double)YS.data()[i];
            }
            const double rms = sq_ref > 0.0 ? std::sqrt(sq_diff / sq_ref) : INFINITY;
            const bool ok = std::isfinite(rms) && rms < 1e-4;
            printf("[%s] %s matrix units against the scalar path at %d tokens: RMS relative %.2e\n", ok ? "PASS" : "FAIL", name.c_str(), TT,
                   rms);
            fails += !ok;
        }
    }

    if (fails) {
        printf("%d FAILED\n", fails);
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
