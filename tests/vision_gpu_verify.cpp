// vision_gpu_verify: the vision tower on the device (src/vision_gpu.cpp, vision_encode_device) against the host reference
// (src/vision.cpp, vision_encode) for the same pixels: the stages patch_embed, block0 and merged, and the output, each as the
// largest absolute difference relative to the largest magnitude of the reference. Random pixels in [-1, 1] (seeded), so no
// image file is needed; the mmproj's F32 weights are the real ones.
//
//   vision_gpu_verify <mmproj.gguf> <h> <w> [seed]
//
// h and w are the grid in patches (divisible by the merge). Prints the timings of both paths. Exit 0 when every stage and the
// output are within the threshold of the reference's magnitude (1e-3 with SD_ATTN_WMMA=0, else 2e-3: see main). Run from build/co
// (the device kernels are loaded from there).
#include "vision.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Stage {
    std::string name;
    int64_t rows = 0, cols = 0;
    std::vector<float> data;
};

struct Capture {
    std::vector<Stage> stages;
};

void capture(const char* name, const float* data, int64_t n_rows, int64_t n_cols, void* ud) {
    Capture* c = static_cast<Capture*>(ud);
    Stage s;
    s.name = name;
    s.rows = n_rows;
    s.cols = n_cols;
    s.data.assign(data, data + n_rows * n_cols);
    c->stages.push_back(std::move(s));
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// the largest |a - b| over the values, and the largest |a| (the scale the difference is judged against)
void diff(const std::vector<float>& a, const std::vector<float>& b, double& max_abs, double& scale) {
    max_abs = 0.0;
    scale = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > max_abs) max_abs = d;
        const double s = std::fabs((double)a[i]);
        if (s > scale) scale = s;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <mmproj.gguf> <h> <w> [seed]\n", argv[0]);
        return 2;
    }
    vision_model_t* vm = vision_open(argv[1]);
    if (!vm) {
        std::fprintf(stderr, "vision_open: %s\n", vision_last_error());
        return 1;
    }
    const int h = std::atoi(argv[2]), w = std::atoi(argv[3]);
    const unsigned seed = argc > 4 ? (unsigned)std::atoi(argv[4]) : 1u;
    const int m = vision_merge(vm), P = vision_patch(vm), T = vision_temporal(vm), n_out = vision_n_out(vm);
    if (h <= 0 || w <= 0 || m <= 0 || h % m || w % m) {
        std::fprintf(stderr, "the grid %d x %d must be a positive multiple of the merge %d\n", h, w, m);
        return 2;
    }
    const size_t in_dim = (size_t)3 * T * P * P;
    std::vector<float> px((size_t)h * w * in_dim);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    for (float& v : px) v = uni(rng);

    const size_t rows = (size_t)(h / m) * (w / m);
    std::vector<float> out_cpu(rows * n_out), out_dev(rows * n_out);
    Capture cpu, dev;

    auto t0 = std::chrono::steady_clock::now();
    if (vision_encode(vm, px.data(), h, w, out_cpu.data(), capture, &cpu) != 0) {
        std::fprintf(stderr, "vision_encode (host reference): %s\n", vision_last_error());
        return 1;
    }
    const double cpu_ms = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    if (vision_encode_device(vm, px.data(), h, w, out_dev.data(), capture, &dev) != 0) {
        std::fprintf(stderr, "vision_encode_device: %s\n", vision_last_error());
        return 1;
    }
    const double dev_ms = ms_since(t0);

    /* the second call: the mapping is registered and the kernels are loaded, so this is the serving cost per image */
    t0 = std::chrono::steady_clock::now();
    if (vision_encode_device(vm, px.data(), h, w, out_dev.data(), nullptr, nullptr) != 0) {
        std::fprintf(stderr, "vision_encode_device (warm): %s\n", vision_last_error());
        return 1;
    }
    const double warm_ms = ms_since(t0);

    // the pass threshold: 1e-3 with the FP32 attention (SD_ATTN_WMMA=0); the default attention has FP16 operands (Q and K, V split into
    // FP16 parts, the weights FP16 at a scale), measured at about 1e-3 on these grids, so 2e-3 there
    const char* wmma_env = std::getenv("SD_ATTN_WMMA");
    const double tol = wmma_env && std::strcmp(wmma_env, "0") == 0 ? 1e-3 : 2e-3;
    bool ok = cpu.stages.size() == dev.stages.size();
    if (!ok) std::fprintf(stderr, "stage count: host %zu, device %zu\n", cpu.stages.size(), dev.stages.size());
    for (size_t i = 0; ok && i < cpu.stages.size(); ++i) {
        const Stage& a = cpu.stages[i];
        const Stage& b = dev.stages[i];
        if (a.name != b.name || a.rows != b.rows || a.cols != b.cols) {
            std::fprintf(stderr, "stage %zu: host %s %lld x %lld, device %s %lld x %lld\n", i, a.name.c_str(),
                         (long long)a.rows, (long long)a.cols, b.name.c_str(), (long long)b.rows, (long long)b.cols);
            ok = false;
            break;
        }
        double max_abs = 0.0, scale = 0.0;
        diff(a.data, b.data, max_abs, scale);
        const double rel = scale > 0.0 ? max_abs / scale : max_abs;
        const bool pass = rel < tol;
        std::printf("%-12s %6lld x %-5lld max |diff| %.3e  scale %.3e  relative %.3e  %s\n", a.name.c_str(), (long long)a.rows,
                    (long long)a.cols, max_abs, scale, rel, pass ? "ok" : "FAIL");
        ok = ok && pass;
    }
    {
        double max_abs = 0.0, scale = 0.0;
        diff(out_cpu, out_dev, max_abs, scale);
        const double rel = scale > 0.0 ? max_abs / scale : max_abs;
        const bool pass = rel < tol;
        std::printf("%-12s %6zu x %-5d max |diff| %.3e  scale %.3e  relative %.3e  %s\n", "output", rows, n_out, max_abs, scale,
                    rel, pass ? "ok" : "FAIL");
        ok = ok && pass;
    }
    std::printf("grid %d x %d patches, host %.1f ms, device %.1f ms (first call), %.1f ms (warm) (%s)\n", h, w, cpu_ms, dev_ms,
                warm_ms, ok ? "pass" : "FAIL");
    vision_close(vm);
    return ok ? 0 : 1;
}
